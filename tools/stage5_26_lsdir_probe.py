"""Run the Stage 5 round 26 frozen-EMA diagnosis or one LR96 capacity segment."""

import argparse
from functools import lru_cache
import json
import math
from pathlib import Path
import random
import statistics
import time

from tools.cloud_guard import require_cloud_workspace

require_cloud_workspace()

from tools.experiment import (OFFICIAL, batch_hash, environment, load_model, read_json, source_hashes,
                              write_json)
from tools.pack_lsdir_stage5_26 import file_digest
from tools.stage5_26_lsdir_data import (FIRST_COUNT, GRID, MARGIN, PATCH, SCALE, div2k_pair, modcrop,
                                        read_lsdir_hr, stratified_div2k, train_pairs, work_path)
from tools.study_full_image_distillation import ROTATIONS

CONV = "matmul"
STATE_TENSORS = 3667
PARAMETER_TENSORS = 916


def load_inputs(args):
    pairs_path = args.run / "pairs-200.json"
    cache = read_json(pairs_path)
    bicubic = read_json(args.run / "bicubic-16.json")
    train, div2k_manifest = train_pairs(args.div2k)
    pairs = cache["pairs"]
    if (not bicubic["bit_exact"] or len(bicubic["images"]) != 16 or bicubic["identity"] != cache["identity"]
            or div2k_manifest != cache["identity"]["div2k_manifest_sha256"]
            or len(pairs) != FIRST_COUNT or len({row["id"] for row in pairs}) != FIRST_COUNT):
        raise ValueError("Expected the verified 200-pair cache and bit-exact DIV2K preflight")
    identity = {"div2k_manifest_sha256": div2k_manifest, "lsdir_pairs_sha256": file_digest(pairs_path),
                "source_sha256": {**source_hashes(), **cache["identity"]["source_sha256"],
                                  Path(__file__).name: file_digest(Path(__file__)),
                                  "study_full_image_distillation.py":
                                  file_digest(Path(__file__).with_name("study_full_image_distillation.py"))},
                "official_ema_sha256": file_digest(OFFICIAL), "conv_backend": CONV}
    return train, pairs, identity


def lsdir_pair(directory, row):
    from drct_ms.evaluation import read_bgr

    hr_path, lr_path = (directory / row[key] for key in ("hr", "lr"))
    if file_digest(hr_path) != row["hr_sha256"] or file_digest(lr_path) != row["lr_sha256"]:
        raise ValueError(f"LSDIR paired PNG hash differs: {row['id']}")
    hr, lr = modcrop(read_lsdir_hr(hr_path)), read_bgr(lr_path)
    if list(hr.shape) != row["modcrop_hr_shape"] or list(lr.shape) != row["lr_shape"]:
        raise ValueError(f"LSDIR paired PNG shapes differ: {row['id']}")
    return lr, hr


def center_position(lr):
    return (lr.shape[0] - PATCH) // 2, (lr.shape[1] - PATCH) // 2


def crop_pair(lr, hr, y, x):
    if not (0 <= y <= lr.shape[0] - PATCH and 0 <= x <= lr.shape[1] - PATCH):
        raise ValueError("LR96 crop is outside the paired images")
    low = lr[y:y + PATCH, x:x + PATCH]
    high = hr[SCALE*y + MARGIN:SCALE*(y + PATCH) - MARGIN,
              SCALE*x + MARGIN:SCALE*(x + PATCH) - MARGIN]
    return low, high


def diagnosis(args, train, pairs, identity):
    import numpy as np
    from drct_ms.evaluation import input_from_bgr, to_bgr_uint8, to_y_channel
    from drct_ms.self_ensemble import oriented_forward

    directory = args.run / "diagnosis-images"
    directory.mkdir(exist_ok=True)
    div2k = stratified_div2k(args.div2k, train, 64)
    selections = [("DIV2K_train", row) for row in div2k] + [("LSDIR", row) for row in pairs[:64]]
    identity = {**identity, "selection": [[group, row["id"]] for group, row in selections],
                "lr_patch": PATCH, "window_lr": GRID, "hr_center": SCALE * PATCH - 2 * MARGIN,
                "hr_boundary_half_width": 4, "hr_metric_shave": 4, "rotation_angles": [0, 90, 180, 270]}
    ms, model, info = load_model(OFFICIAL, "pynative", 0, CONV)
    if info["kind"] != "official_conversion" or info["checkpoint_sha256"] != identity["official_ema_sha256"]:
        raise ValueError("Diagnosis must use the fixed official EMA")
    coordinates = np.arange(MARGIN + 4, SCALE * PATCH - MARGIN - 4)
    remainder = coordinates % (GRID * SCALE)
    boundary_axis = (remainder < 4) | (remainder >= GRID * SCALE - 4)
    boundary = boundary_axis[:, None] | boundary_axis[None, :]
    results = {}
    started = time.perf_counter()
    for ordinal, (group, row) in enumerate(selections, 1):
        target = directory / f"{group}-{row['id']}.json"
        if target.is_file():
            previous = read_json(target)
            if previous["identity"] != identity:
                raise ValueError(f"Existing diagnosis has different provenance: {target}")
            results.setdefault(group, []).append(previous["result"])
            continue
        low, high = div2k_pair(args.div2k, row) if group == "DIV2K_train" else lsdir_pair(args.run, row)
        y, x = center_position(low)
        lr, hr = crop_pair(low, high, y, x)
        value = ms.Tensor(input_from_bgr(lr), ms.float32)
        started_image = time.perf_counter()
        views = []
        for rotation in ROTATIONS:
            output = oriented_forward(model, value, rotation)
            views.append(output[:, :, MARGIN:-MARGIN, MARGIN:-MARGIN].asnumpy())
            ms.runtime.synchronize()
        target_y = to_y_channel(hr)[4:-4, 4:-4, 0].astype(np.float64)

        def squared_error(output):
            predicted = to_y_channel(to_bgr_uint8(output))[4:-4, 4:-4, 0]
            return (predicted - target_y) ** 2

        error = squared_error(views[0])
        mse = float(error.mean())
        ensemble_mse = float(squared_error(sum(views) / len(views)).mean())
        boundary_mse, inner_mse = float(error[boundary].mean()), float(error[~boundary].mean())
        result = {"id": row["id"], "lr_y": y, "lr_x": x, "y_mse": mse, "boundary_y_mse": boundary_mse,
                  "inner_y_mse": inner_mse, "boundary_over_inner": boundary_mse / inner_mse if inner_mse else None,
                  "four_rotation_y_mse": ensemble_mse, "four_rotation_gain_db":
                  10.0 * math.log10(mse / ensemble_mse) if mse and ensemble_mse else None,
                  "seconds": time.perf_counter() - started_image}
        results.setdefault(group, []).append(result)
        write_json(target, {"identity": identity, "result": result})
        if ordinal % 8 == 0:
            print(f"Diagnosed {ordinal}/128 images", flush=True)

    summary = {}
    for group, group_rows in results.items():
        if len(group_rows) != 64:
            raise ValueError(f"Expected 64 completed diagnoses: {group}")
        measures = {}
        for metric in ("y_mse", "boundary_y_mse", "inner_y_mse", "boundary_over_inner", "four_rotation_gain_db"):
            values = [row[metric] for row in group_rows if row[metric] is not None]
            measures[metric] = {"count": len(values), "mean": statistics.mean(values) if values else None,
                                "median": statistics.median(values) if values else None}
        summary[group] = measures
    div2k_mean = summary["DIV2K_train"]["y_mse"]["mean"]
    lsdir_mean = summary["LSDIR"]["y_mse"]["mean"]
    write_json(args.run / "residual-64-vs-64.json", {"identity": identity, "summary": summary,
               "lsdir_minus_div2k_mean_y_mse": lsdir_mean - div2k_mean, "lsdir_mean_y_mse_higher": lsdir_mean > div2k_mean,
               "per_image": results, "environment": environment(ms, "pynative", CONV),
               "elapsed_seconds": time.perf_counter() - started})


def batch_builder(args, train, pairs):
    import numpy as np
    from drct_ms.evaluation import input_from_bgr

    @lru_cache(maxsize=6)
    def read_pair(group, index):
        if group == "DIV2K":
            lr, hr = div2k_pair(args.div2k, train[index])
            return lr, hr, ()
        row = pairs[index]
        lr, hr = lsdir_pair(args.run, row)
        path = args.run / row["index"]
        if file_digest(path) != row["index_sha256"]:
            raise ValueError(f"LSDIR patch index hash differs: {row['id']}")
        patches = read_json(path)["patches"]
        if len(patches) != row["retained"] or not patches:
            raise ValueError(f"LSDIR patch index count differs: {row['id']}")
        return lr, hr, patches

    def batch(step):
        samples, low, high = [], [], []
        for index in range(step * args.batch, (step + 1) * args.batch):
            rng = random.Random(f"stage5-26-v1/capacity/{index}")
            if index % 5 == 4:
                group = "DIV2K"
                position = rng.randrange(len(train))
                row = train[position]
                lr, hr, _ = read_pair(group, position)
                y, x = rng.randrange(lr.shape[0] - PATCH + 1), rng.randrange(lr.shape[1] - PATCH + 1)
            else:
                group = "LSDIR"
                position = rng.randrange(len(pairs))
                row = pairs[position]
                lr, hr, patches = read_pair(group, position)
                selected = rng.choices(patches, weights=[patch["weight"] for patch in patches])[0]
                y, x = selected["y"], selected["x"]
            lr, hr = crop_pair(lr, hr, y, x)
            low.append(input_from_bgr(lr)[0])
            high.append(input_from_bgr(hr)[0])
            samples.append({"global_sample": index, "dataset": group, "id": row["id"], "lr_y": y, "lr_x": x})
        return np.stack(low), np.stack(high), samples

    return batch


def capacity(args, train, pairs, identity):
    from drct_ms.models.drct import DropPath
    from drct_ms.training import Trainer

    directory = args.run / f"batch{args.batch}"
    output = directory / f"step{args.until:03d}"
    checkpoint = output / f"step_{args.until:06d}.ckpt"
    report_path = output / "report.json"
    config = {"mode": "pynative", "seed": 0, "lr_patch_size": PATCH, "batch_size": args.batch,
              "learning_rate": 3e-6, "milestones": [], "gamma": 0.5, "betas": [0.9, 0.99], "eps": 1e-8,
              "weight_decay": 0.0, "ema_decay": 0.99, "pixel_loss": "mse"}
    identity = {**identity, "train_config": config, "hr_supervision": "center HR256 RGB MSE",
                "sampler": "four weighted LSDIR crops followed by one DIV2K anchor", "drop_path": 0.0}
    if report_path.is_file():
        report = read_json(report_path)
        if report["identity"] != identity or report["checkpoint"]["checkpoint_sha256"] != file_digest(checkpoint):
            raise ValueError(f"Existing capacity segment has different provenance: {output}")
        return
    if output.exists():
        output.rename(output.with_name(f"{output.name}.partial-{time.time_ns()}"))
    output.mkdir(parents=True)
    started = time.perf_counter()
    ms, model, info = load_model(OFFICIAL, config["mode"], config["seed"], CONV)
    if info["kind"] != "official_conversion" or info["checkpoint_sha256"] != identity["official_ema_sha256"]:
        raise ValueError("Capacity probe must start from the official EMA")
    for _, cell in model.cells_and_names():
        if isinstance(cell, DropPath):
            cell.drop_prob = 0.0
    parameters = model.trainable_params()
    if (len(parameters), sum(p.size for p in parameters)) != (PARAMETER_TENSORS, 27_580_719):
        raise ValueError("Expected all DRCT-L parameters to be trainable")
    trainer = Trainer(model, config)

    def loss(lr, hr):
        center = model(lr)[:, :, MARGIN:-MARGIN, MARGIN:-MARGIN]
        return ms.ops.mean(ms.ops.square(center - hr))

    trainer.grad_fn = ms.value_and_grad(loss, grad_position=None, weights=trainer.optimizer.parameters)
    restore = None
    batch = batch_builder(args, train, pairs)
    if args.until == 8:
        previous = directory / "step004"
        restore = trainer.restore(previous / "step_000004.ckpt", identity)
        if restore["state_tensors_exactly_restored"] != STATE_TENSORS or trainer.step != 4:
            raise ValueError("Full step-4 capacity state was not restored")
        expected = read_json(previous / "report.json")["next_batch"]
    rows = []
    ms.runtime.synchronize()
    ms.runtime.reset_peak_memory_stats()
    with (output / "train.jsonl").open("w", encoding="utf-8") as log:
        for step in range(trainer.step, args.until):
            before = time.perf_counter()
            lr, hr, samples = batch(step)
            digest = batch_hash((lr, hr))
            if restore and not rows and expected != {"sha256": digest, "samples": samples}:
                raise ValueError("First resumed LR96/HR256 batch differs from the step-4 fingerprint")
            update = trainer.update(lr, hr)
            row = {**update, "batch_sha256": digest, "samples": samples, "wall_seconds": time.perf_counter() - before}
            log.write(json.dumps(row, allow_nan=False) + "\n")
            log.flush()
            rows.append(row)
            print(f'LR96 batch {args.batch} step {row["step"]}: {row["wall_seconds"]:.3f}s', flush=True)
    saved = trainer.save(checkpoint, identity)
    if saved["state_tensors"] != STATE_TENSORS:
        raise ValueError("Incomplete capacity checkpoint")
    lr, hr, samples = batch(args.until)
    write_json(report_path, {"identity": identity, "resume": restore, "checkpoint": saved,
               "next_batch": {"sha256": batch_hash((lr, hr)), "samples": samples}, "rows": rows,
               "steady_step_seconds": statistics.median(row["wall_seconds"] for row in rows[1:]),
               "peak_allocated_bytes": max(row["peak_allocated_bytes"] for row in rows),
               "peak_reserved_bytes": max(row["peak_reserved_bytes"] for row in rows),
               "elapsed_seconds": time.perf_counter() - started, "environment": environment(ms, config["mode"], CONV)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("diagnosis", "capacity"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--div2k", type=Path, required=True)
    parser.add_argument("--batch", type=int, choices=(2, 4), default=2)
    parser.add_argument("--until", type=int, choices=(4, 8), default=4)
    args = parser.parse_args()
    args.run, args.div2k = work_path(args.run), work_path(args.div2k)
    train, pairs, identity = load_inputs(args)
    if args.phase == "diagnosis":
        diagnosis(args, train, pairs, identity)
    else:
        capacity(args, train, pairs, identity)


if __name__ == "__main__":
    main()
