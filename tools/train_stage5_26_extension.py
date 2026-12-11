"""Extend the audited round 26 arm A state with the original DIV2K sampler."""

import argparse
import json
import math
from pathlib import Path
from statistics import median
import time

from tools.cloud_guard import require_cloud_workspace

require_cloud_workspace()

from tools.experiment import OFFICIAL, environment, load_model, read_json, source_hashes, write_json
from tools.final_benchmark_shards import digest, exclusive_lock
from tools.stage5_26_lsdir_data import MARGIN, train_pairs, work_path
from tools.stage5_26_lsdir_probe import PARAMETER_TENSORS, STATE_TENSORS
from tools.train_stage5_26_third_slice import (CONFIG, appendable_log, checked_state, log_rows, make_batch,
                                              record_path, state_file)


ORIGIN = 512
BASE_SHA = "9d91da655a95c8041891f691775da3c4853188fdbdf1f0194f1d74c9fe6533ab"
ENDS = (1024, 1536)
SCHEDULE = {"first_update": 513, "last_update": 1536, "max_lr": 1.5e-6, "min_lr": 3e-7, "decay_steps": 1023}


def training_identity(dataset, incoming):
    original = read_json(state_file(incoming, ORIGIN).with_suffix(".json"))
    base = checked_state(incoming, ORIGIN, original["identity"])
    div, manifest = train_pairs(dataset)
    pinned = original["identity"]
    source = source_hashes()
    for name in ("train_stage5_26_third_slice.py", "stage5_26_lsdir_data.py", "stage5_26_lsdir_probe.py"):
        source["tools/" + name] = digest(Path(__file__).with_name(name))
    if (original["checkpoint_sha256"] != BASE_SHA or original["next_sample"] != 2048 or original["config"] != CONFIG
            or pinned["arm"] != "A" or pinned["drop_path_rate"] != 0.0 or pinned["source_sha256"] != source
            or pinned["dataset_manifest_sha256"] != manifest or pinned["official_ema_sha256"] != digest(OFFICIAL)):
        raise ValueError("Round 26 arm A history, sampler sources, or data differ")
    identity = {**pinned, "base_checkpoint_sha256": BASE_SHA, "extension": SCHEDULE,
                "extension_source_sha256": digest(Path(__file__))}
    return div, base, identity


def audit_updates(root, end, report):
    log = root / report["training_log"]
    rows = log_rows(log)
    start = end - 511
    if (report["segment_start"] != start or digest(log) != report["training_log_sha256"]
            or [row["step"] for row in rows] != list(range(start, end + 1))):
        raise ValueError(f"Training log incomplete for {end}")
    for row in rows:
        offset = CONFIG["batch_size"] * (row["step"] - 1)
        samples = row["batch"]["samples"]
        if (not row["all_gradients_finite"] or row["gradient_tensors"] != PARAMETER_TENSORS
                or not math.isfinite(row["loss_mse"]) or row["changed_parameter_tensors"] <= 0
                or [item["global_sample"] for item in samples] != list(range(offset, offset + 4))
                or any(item["dataset"] != "DIV2K" for item in samples)):
            raise ValueError(f"Invalid update or sampler evidence: {row['step']}")
    resumed = report["segment_resume"]
    if (resumed["state"]["completed_steps"] != start - 1
            or resumed["state"]["state_tensors_exactly_restored"] != STATE_TENSORS
            or resumed["first_batch"] != rows[0]["batch"]):
        raise ValueError("Missing exact cross-process recovery evidence")
    return rows


def train(args):
    from mindspore.nn import CosineDecayLR
    from mindspore.nn.learning_rate_schedule import LearningRateSchedule
    from drct_ms.models.drct import DropPath
    from drct_ms.training import Trainer

    started = time.perf_counter()
    end, root = args.until, args.output
    start = end - 512
    div, base, identity = training_identity(args.dataset, args.incoming)
    if args.check_resume and end != ENDS[0]:
        raise ValueError("The restore-only preflight must start from step 512")
    if record_path(root, end).exists():
        audit_updates(root, end, checked_state(root, end, identity))
        return
    boundary = base if start == ORIGIN else checked_state(root, start, identity)
    milestones = (start + 256, end)
    restart = milestones[0] if record_path(root, milestones[0]).exists() else start
    recovery = checked_state(root, restart, identity) if restart > start else boundary
    for step in milestones:
        if step > restart:
            for path in (state_file(root, step), state_file(root, step).with_suffix(".json")):
                if path.exists():
                    path.rename(path.with_name(f"{path.name}.incomplete-{time.time_ns()}"))
    log_path = appendable_log(root, start, restart)
    if restart > start and digest(log_path) != recovery["training_log_sha256"]:
        raise ValueError("Training log prefix differs from rolling checkpoint")

    ms, model, _ = load_model(OFFICIAL, CONFIG["mode"], CONFIG["seed"])
    for _, cell in model.cells_and_names():
        if isinstance(cell, DropPath):
            cell.drop_prob = 0.0
    parameters = model.trainable_params()
    if (len(parameters), sum(p.size for p in parameters)) != (PARAMETER_TENSORS, 27_580_719):
        raise ValueError("Expected full DRCT-L training")

    class ExtensionCosine(LearningRateSchedule):
        def __init__(self):
            super().__init__()
            self.cosine = CosineDecayLR(SCHEDULE["min_lr"], SCHEDULE["max_lr"], SCHEDULE["decay_steps"])

        def construct(self, global_step):
            return self.cosine(ms.ops.maximum(global_step - ORIGIN, 0))

    trainer = Trainer(model, CONFIG, schedule=ExtensionCosine())

    def objective(lr, hr):
        center = model(lr)[:, :, MARGIN:-MARGIN, MARGIN:-MARGIN]
        return ms.ops.mean(ms.ops.square(center - hr))

    trainer.grad_fn = ms.value_and_grad(objective, grad_position=None, weights=trainer.optimizer.parameters)
    source = args.incoming if restart == ORIGIN else root
    restored = trainer.restore(state_file(source, restart), recovery["checkpoint"]["identity"])
    if (restored["state_tensors_exactly_restored"], restored["next_sample"]) != (STATE_TENSORS, restart * 4):
        raise ValueError("Incomplete recovery")
    make = make_batch(root, args.dataset, div, (), "A")
    if args.check_resume:
        _, _, first = make(restart)
        rates = {str(step + 1): float(trainer.schedule(ms.Tensor(step, ms.int32)).asnumpy().reshape(-1)[0])
                 for step in (ORIGIN, ENDS[-1] - 1)}
        if (restart != ORIGIN or first != base["next_batch"]
                or not math.isclose(rates["513"], SCHEDULE["max_lr"], rel_tol=1e-6)
                or not math.isclose(rates["1536"], SCHEDULE["min_lr"], rel_tol=1e-6)):
            raise ValueError("Restored first batch or extension learning-rate endpoints differ")
        write_json(root / "restore-preflight.json", {"restore": restored, "first_batch": first,
                   "learning_rates": rates, "updates_executed": 0, "environment": environment(ms, CONFIG["mode"])})
        return
    segment_resume = recovery["segment_resume"] if restart > start else None
    timing = []
    ms.runtime.synchronize()
    ms.runtime.reset_peak_memory_stats()

    with log_path.open("a", encoding="utf-8") as stream:
        for step in range(restart, end):
            began = time.perf_counter()
            lr, hr, description = make(step)
            if step == restart and description != recovery["next_batch"]:
                raise ValueError(f"Resumed sample bytes differ for update {step + 1}")
            if step == start:
                segment_resume = {"state": restored, "first_batch": description}
            update = trainer.update(lr, hr)
            rate = SCHEDULE["min_lr"] + (SCHEDULE["max_lr"] - SCHEDULE["min_lr"]) * (
                1 + math.cos(math.pi * (step - ORIGIN) / SCHEDULE["decay_steps"])) / 2
            if not math.isclose(update["learning_rate"], rate, rel_tol=1e-6):
                raise ValueError(f"Learning rate mismatch at {step + 1}")
            row = {**update, "batch": description, "wall_seconds": time.perf_counter() - began}
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            stream.flush()
            if step > restart:
                timing.append(row["wall_seconds"])
            completed = step + 1
            if step == restart or completed % 16 == 0:
                print(f"A {completed}/{end} lr={rate:.8g} loss={row['loss_mse']:.8g} {row['wall_seconds']:.3f}s", flush=True)
            if completed in milestones:
                checkpoint = trainer.save(state_file(root, completed), identity)
                _, _, next_batch = make(completed)
                report = {"checkpoint": checkpoint, "segment_start": start + 1, "segment_resume": segment_resume,
                          "invocation_resume": restored, "next_batch": next_batch, "training_log": log_path.name,
                          "training_log_sha256": digest(log_path), "environment": environment(ms, CONFIG["mode"]),
                          "steady_step_seconds": median(timing) if timing else None,
                          "wall_seconds": time.perf_counter() - started,
                          "peak_allocated_bytes": ms.runtime.max_memory_allocated(),
                          "peak_reserved_bytes": ms.runtime.max_memory_reserved()}
                if completed == end:
                    audit_updates(root, end, report)
                write_json(record_path(root, completed), report)
                print(f"A saved and audited {completed}: {checkpoint['checkpoint_sha256']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "incoming", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--until", type=int, choices=ENDS, required=True)
    parser.add_argument("--check-resume", action="store_true", help="Verify the first restore and schedule without an update")
    args = parser.parse_args()
    args.dataset, args.incoming, args.output = map(work_path, (args.dataset, args.incoming, args.output))
    with exclusive_lock(args.output / ".training.lock"):
        train(args)


if __name__ == "__main__":
    main()
