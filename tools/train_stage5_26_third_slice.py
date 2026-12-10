"""Train one arm of the Stage 5 round 26 LR96 comparison on ModelArts."""

import argparse
import fcntl
from functools import lru_cache
import json
import math
from pathlib import Path
import random
import statistics
import time

from tools.cloud_guard import require_cloud_workspace

require_cloud_workspace()

from tools.experiment import OFFICIAL, batch_hash, environment, load_model, read_json, source_hashes, write_json
from tools.pack_lsdir_stage5_26 import file_digest
from tools.stage5_26_lsdir_data import MARGIN, PATCH, div2k_pair, train_pairs, work_path
from tools.stage5_26_lsdir_probe import PARAMETER_TENSORS, STATE_TENSORS, crop_pair, lsdir_pair

ARMS = ("A", "B")
SEGMENTS = (256, 512)
PAIR_SHA256 = "c3666239109fa7209aa2de5514b64ff1151a13dd2ef063697517163e187ca6cf"
CONFIG = {"mode": "pynative", "seed": 0, "lr_patch_size": PATCH, "batch_size": 4,
          "learning_rate": 3e-6, "min_learning_rate": 6e-7, "cosine_decay_steps": 511,
          "betas": [0.9, 0.99], "eps": 1e-8, "weight_decay": 0.0, "ema_decay": 0.99, "pixel_loss": "mse"}
SAMPLER = "v1 shuffled DIV2K epochs; same 1-in-5 anchor slots; LSDIR images uniform, retained patches weighted"


def training_inputs(run, dataset, arm):
    pair_path = run / "pairs-1200.json"
    summary = read_json(run / "slice2-summary.json")
    if (file_digest(pair_path) != PAIR_SHA256 or summary["pair_manifest_sha256"] != PAIR_SHA256
            or summary["status"] != "completed"):
        raise ValueError("Expected the audited 1,200-pair manifest")
    lsd = read_json(pair_path)
    div, manifest_sha = train_pairs(dataset)
    if lsd["count"] != 1200 or lsd["identity"]["div2k_manifest_sha256"] != manifest_sha:
        raise ValueError("Unexpected LSDIR count or DIV2K dataset identity")
    source = Path(__file__)
    dependencies = (source, source.with_name("stage5_26_lsdir_data.py"), source.with_name("stage5_26_lsdir_probe.py"))
    identity = {"arm": arm, "training": CONFIG, "sampler": SAMPLER, "drop_path_rate": 0.0,
                "official_ema_sha256": file_digest(OFFICIAL), "dataset_manifest_sha256": manifest_sha,
                "lsdir_manifest_sha256": PAIR_SHA256,
                "source_sha256": {**source_hashes(), **{f"tools/{p.name}": file_digest(p) for p in dependencies}}}
    return div, lsd["pairs"], identity


def make_batch(run, dataset, div, lsd, arm):
    import numpy as np
    from drct_ms.evaluation import input_from_bgr

    @lru_cache(maxsize=3)
    def div_order(epoch):
        indices = list(range(len(div)))
        random.Random(f"stage5-26-formal-v1/div2k-order/{epoch}").shuffle(indices)
        return indices

    @lru_cache(maxsize=6)
    def images(group, position):
        if group == "DIV2K":
            lr, hr = div2k_pair(dataset, div[position])
            return lr, hr, ()
        row = lsd[position]
        lr, hr = lsdir_pair(run, row)
        index = run / row["index"]
        if file_digest(index) != row["index_sha256"]:
            raise ValueError(f"Patch index failed SHA-256 validation: {row['id']}")
        patches = read_json(index)["patches"]
        if len(patches) != row["retained"] or not patches:
            raise ValueError(f"Patch count mismatch: {row['id']}")
        return lr, hr, patches

    def batch(step):
        low, high, samples = [], [], []
        for index in range(step * CONFIG["batch_size"], (step + 1) * CONFIG["batch_size"]):
            rng = random.Random(f"stage5-26-formal-v1/crop/{index}")
            if arm == "A" or index % 5 == 4:
                group = "DIV2K"
                epoch, offset = divmod(index, len(div))
                position = div_order(epoch)[offset]
                image_id = div[position]["id"]
                lr, hr, _ = images(group, position)
                y = rng.randrange(lr.shape[0] - PATCH + 1)
                x = rng.randrange(lr.shape[1] - PATCH + 1)
            else:
                group = "LSDIR"
                position = rng.randrange(len(lsd))
                image_id = lsd[position]["id"]
                lr, hr, patches = images(group, position)
                selected = rng.choices(patches, weights=[patch["weight"] for patch in patches])[0]
                y, x = selected["y"], selected["x"]
            lr, hr = crop_pair(lr, hr, y, x)
            low.append(input_from_bgr(lr)[0])
            high.append(input_from_bgr(hr)[0])
            samples.append({"global_sample": index, "dataset": group, "id": image_id, "lr_y": y, "lr_x": x,
                            "crop_sha256": batch_hash((low[-1], high[-1]))})
        lr, hr = np.stack(low), np.stack(high)
        return lr, hr, {"sha256": batch_hash((lr, hr)), "samples": samples}

    return batch


def state_file(root, step):
    return root / f"step_{step:06d}.ckpt"


def record_path(root, step):
    return root / f"step_{step:06d}.report.json"


def checked_state(root, step, identity):
    path = state_file(root, step)
    report = read_json(record_path(root, step))
    checkpoint = read_json(path.with_suffix(".json"))
    if (report["checkpoint"] != checkpoint or checkpoint["identity"] != identity
            or checkpoint["checkpoint_sha256"] != file_digest(path) or checkpoint["completed_steps"] != step
            or checkpoint["state_tensors"] != STATE_TENSORS):
        raise ValueError(f"Checkpoint provenance or SHA-256 mismatch: {path}")
    return report


def log_rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.endswith("\n")]


def appendable_log(root, start, before):
    path = root / f"train-{start + 1:03d}.jsonl"
    if path.exists():
        saved = [row for row in log_rows(path) if row["step"] <= before]
        if [row["step"] for row in saved] != list(range(start + 1, before + 1)):
            raise ValueError("The retained training log is missing completed updates")
        temporary = path.with_suffix(".part")
        temporary.write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in saved), encoding="utf-8")
        temporary.replace(path)
    elif before != start:
        raise ValueError("Checkpoint has no matching training log")
    return path


def train(args):
    from mindspore.nn import CosineDecayLR
    from drct_ms.models.drct import DropPath
    from drct_ms.training import Trainer

    end = args.until
    start = end - 256
    root = args.run / "slice3" / args.arm
    root.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    div, lsd, identity = training_inputs(args.run, args.dataset, args.arm)
    if record_path(root, end).is_file():
        checked_state(root, end, identity)
        return
    milestones = (start + 128, end)
    half = milestones[0]
    boundary = checked_state(root, start, identity) if start else None
    restart = half if record_path(root, half).is_file() else start
    recovery = checked_state(root, restart, identity) if restart else None
    for step in milestones:
        if step > restart and not record_path(root, step).exists():
            for path in (state_file(root, step), state_file(root, step).with_suffix(".json")):
                if path.exists():
                    path.rename(path.with_name(f"{path.name}.incomplete-{time.time_ns()}"))
    log_path = appendable_log(root, start, restart)
    if restart > start and file_digest(log_path) != recovery["training_log_sha256"]:
        raise ValueError("Restart log prefix does not match its committed checkpoint")
    ms, model, official = load_model(OFFICIAL, CONFIG["mode"], CONFIG["seed"])
    if official["kind"] != "official_conversion" or official["checkpoint_sha256"] != identity["official_ema_sha256"]:
        raise ValueError("Expected the pinned official EMA initialization")
    for _, cell in model.cells_and_names():
        if isinstance(cell, DropPath):
            cell.drop_prob = 0.0
    parameters = model.trainable_params()
    if (len(parameters), sum(p.size for p in parameters)) != (PARAMETER_TENSORS, 27_580_719):
        raise ValueError("The full DRCT-L network must remain trainable")
    schedule = CosineDecayLR(CONFIG["min_learning_rate"], CONFIG["learning_rate"], CONFIG["cosine_decay_steps"])
    trainer = Trainer(model, CONFIG, schedule=schedule)

    def objective(lr, hr):
        center = model(lr)[:, :, MARGIN:-MARGIN, MARGIN:-MARGIN]
        return ms.ops.mean(ms.ops.square(center - hr))

    trainer.grad_fn = ms.value_and_grad(objective, grad_position=None, weights=trainer.optimizer.parameters)
    make = make_batch(args.run, args.dataset, div, lsd, args.arm)
    resumed = None
    segment_resume = recovery["segment_resume"] if restart > start else None
    if recovery:
        resumed = trainer.restore(state_file(root, restart), identity)
        if resumed["state_tensors_exactly_restored"] != STATE_TENSORS or trainer.step != restart:
            raise ValueError("Full-state training recovery was incomplete")
    warm_rows = []
    ms.runtime.synchronize()
    ms.runtime.reset_peak_memory_stats()
    with log_path.open("a", encoding="utf-8") as stream:
        for step in range(trainer.step, end):
            began = time.perf_counter()
            lr, hr, description = make(step)
            if step == restart and recovery and description != recovery["next_batch"]:
                raise ValueError(f"Restored input differs on step {step + 1}")
            if step == start and boundary:
                segment_resume = {"state": resumed, "first_batch": description}
            update = trainer.update(lr, hr)
            rate = CONFIG["min_learning_rate"] + (CONFIG["learning_rate"] - CONFIG["min_learning_rate"]) * (
                1 + math.cos(math.pi * step / CONFIG["cosine_decay_steps"])) / 2
            if not math.isclose(update["learning_rate"], rate, rel_tol=1e-6):
                raise ValueError(f"Cosine schedule differs at step {step + 1}")
            row = {**update, "batch": description, "wall_seconds": time.perf_counter() - began}
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            stream.flush()
            if step > restart:
                warm_rows.append(row["wall_seconds"])
            completed = step + 1
            if step == restart or completed % 16 == 0:
                print(f"{args.arm} {completed}/{end} loss={row['loss_mse']:.8g} {row['wall_seconds']:.3f}s", flush=True)
            if completed in milestones:
                checkpoint = trainer.save(state_file(root, completed), identity)
                _, _, next_batch = make(completed)
                write_json(record_path(root, completed), {"checkpoint": checkpoint, "segment_start": start + 1,
                           "segment_resume": segment_resume, "next_batch": next_batch, "invocation_resume": resumed,
                           "training_log": log_path.name, "training_log_sha256": file_digest(log_path),
                           "environment": environment(ms, CONFIG["mode"]),
                           "wall_seconds": time.perf_counter() - started,
                           "steady_step_seconds": statistics.median(warm_rows) if warm_rows else None,
                           "peak_allocated_bytes": ms.runtime.max_memory_allocated(),
                           "peak_reserved_bytes": ms.runtime.max_memory_reserved()})
                print(f"{args.arm} saved and hashed step {completed}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--until", type=int, choices=SEGMENTS, required=True)
    args = parser.parse_args()
    args.run, args.dataset = work_path(args.run), work_path(args.dataset)
    with (args.run / "slice3-device.lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        train(args)


if __name__ == "__main__":
    main()
