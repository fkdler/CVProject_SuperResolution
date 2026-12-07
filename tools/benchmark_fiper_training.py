"""Isolated performance measurement of the Stage A paired training step."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import subprocess
import threading
import time

from tools.cloud_guard import require_cloud_workspace
from tools.continue_fiper_direct import check_ema_update, ema_snapshot, read_run
from tools.experiment import OFFICIAL, batch_hash, create_output, environment, parameter_digest, read_json, write_json
from tools.study_fiper_direct import BACKEND, PLAN, checked_data, HOLDOUT_MANIFEST, load_backbones, paired_heads, require_parity, source_identity


def device_sample():
    raw = subprocess.check_output(["npu-smi", "info"], text=True, timeout=10)
    rows = re.findall(r"\|\s*\d+\s+\|\s+\S+:\S+\s+\|\s+(\d+)\s+\d+\s*/\s*\d+\s+(\d+)\s*/\s*(\d+)", raw)
    if len(rows) != 1:
        raise ValueError("Expected one visible NPU with AICore and HBM counters")
    core, hbm, total = map(int, rows[0])
    return {"time": time.monotonic(), "aicore_pct": core, "hbm_mb": hbm, "total_mb": total}


def observe(stop, path):
    with path.open("w", encoding="utf-8") as stream:
        while not stop.is_set():
            try:
                sample = device_sample()
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                sample = {"time": time.monotonic(), "error": str(exc)}
            print(json.dumps(sample), file=stream, flush=True)
            stop.wait(1.0)


def build(args, *, diagnostic=False):
    from drct_ms.evaluation import file_sha256
    from drct_ms.training import Trainer

    plan = read_json(PLAN)
    config = plan["training"]
    parity = require_parity(args, plan)
    if diagnostic:
        dataset = None
        dataset_hash = file_sha256(args.dataset / "manifest.json")
        holdout = file_sha256(args.holdout_manifest)
        if holdout != HOLDOUT_MANIFEST:
            raise ValueError("Frozen holdout manifest differs")
    else:
        dataset, holdout = checked_data(args, plan)
        dataset_hash = dataset.manifest_sha256
    prior = read_run(args.resume)
    ms, teacher, unused, transfer = load_backbones(OFFICIAL, config["seed"])
    del unused
    heads = paired_heads(ms, plan, plan["capacity"]["train_chunk_rows"])
    identity = {
        "phase": "teacher_pilot", "plan_sha256": file_sha256(PLAN), "source_sha256": source_identity(),
        "base_sha256": transfer["base_sha256"], "dataset_manifest_sha256": dataset_hash,
        "holdout_manifest_sha256": holdout, "fixed_batch": False,
        "initial_sha256": {name: parameter_digest(head) for name, head in heads.items()},
    }
    if (prior["completed_steps"] != 1500 or prior["identity"] != identity or prior["training"] != config
            or transfer != parity["transfer"] or transfer != prior["transfer"]):
        raise ValueError("Stage A provenance differs")
    trainers = {name: Trainer(head, config) for name, head in heads.items()}
    restored = {name: t.restore(args.resume / f"{name}_state.ckpt", {**identity, "variant": name})
                for name, t in trainers.items()}
    for name, state in restored.items():
        if (state["completed_steps"] != 1500 or state["next_sample"] != 6000
                or state["checkpoint_sha256"] != prior["artifacts"][name]["state"]["checkpoint_sha256"]):
            raise ValueError("Stage A checkpoint boundary differs")
        for kind in ("live", "ema"):
            if file_sha256(args.resume / f"{name}_{kind}.ckpt") != prior["artifacts"][name][f"{kind}_sha256"]:
                raise ValueError(f"Archived {name}/{kind} differs")
    if parameter_digest(teacher) != prior["frozen_teacher_sha256"]:
        raise ValueError("Frozen teacher differs")
    return ms, teacher, trainers, dataset, {**config, "batch_size": args.batch}, restored


def batch_summary(times):
    ordered = sorted(times)
    return {"mean": statistics.mean(times), "p50": statistics.median(times),
            "p90": ordered[math.ceil(0.9 * len(ordered)) - 1], "min": ordered[0], "max": ordered[-1]}


def run(args, output, *, capture_state=False, setup=None, probe=None):
    ms, teacher, trainers, dataset, config, restored = build(args)
    teacher_call = teacher.forward_with_features
    if setup is not None:
        teacher_call = setup(ms, teacher, trainers)
    options = {"batch": args.batch, "warmup": args.warmup, "measured": args.steps, "prefetch": args.prefetch, "device_resident": args.device_resident}
    write_json(output / "restore.json", {"environment": environment(ms, "pynative", BACKEND),
                                        "restored": restored, **options})
    # Align all batch sizes to the same crop-stream boundary after the archive.
    first_sample = 6016
    ms.runtime.synchronize()
    ms.runtime.reset_peak_memory_stats()
    records = []
    begin = None
    count = args.warmup + args.steps
    first_batch = first_sample // args.batch
    with ThreadPoolExecutor(max_workers=1) as pool, (output / "steps.jsonl").open("w", encoding="utf-8") as log:
        upcoming = pool.submit(dataset.batch, first_batch, config) if args.prefetch else None
        for offset in range(count):
            if offset == args.warmup:
                ms.runtime.synchronize()
                ms.runtime.reset_peak_memory_stats()
                begin = time.monotonic()
            started = time.perf_counter()
            if upcoming is None:
                lr, hr, samples = dataset.batch(first_batch + offset, config)
            else:
                lr, hr, samples = upcoming.result()
                if offset + 1 < count:
                    upcoming = pool.submit(dataset.batch, first_batch + offset + 1, config)
            loaded = time.perf_counter()
            start_index = first_sample + offset * args.batch
            if [s["global_sample"] for s in samples] != list(range(start_index, start_index + args.batch)):
                raise AssertionError("Benchmark samples are discontinuous")
            target, features = teacher_call(ms.Tensor(lr, ms.float32))
            if args.device_resident:
                ms.runtime.synchronize()
            else:
                features, target = features.asnumpy(), target.asnumpy()
            if offset == 0 and probe is not None:
                probe(ms, trainers, features, target, output)
            teacher_done = time.perf_counter()
            updates = {}
            for name, trainer in trainers.items():
                previous = ema_snapshot(trainer) if offset == 0 else None
                head_start = time.perf_counter()
                result = trainer.update(features, target)
                result["wall_seconds"] = time.perf_counter() - head_start
                if result["step"] != 1501 + offset:
                    raise AssertionError("Unexpected optimizer step")
                if previous is not None:
                    result["ema_check"] = check_ema_update(trainer, previous)
                updates[name] = result
            batch_sha = batch_hash((lr, hr))
            row = {"offset": offset, "sample_start": start_index, "batch_sha256": batch_sha,
                   "seconds": time.perf_counter() - started, "data_seconds": loaded - started,
                   "teacher_plus_d2h_seconds": teacher_done - loaded, "heads": updates}
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
            if offset < args.warmup:
                peak = ms.runtime.max_memory_reserved()
                if peak > args.reserve_limit_gib * 1024**3:
                    raise MemoryError(f"MindSpore reserve safety threshold exceeded: {peak} bytes")
            else:
                records.append(row)
    end = time.monotonic()
    allocated = ms.runtime.max_memory_allocated()
    reserved = ms.runtime.max_memory_reserved()
    metrics = {key: batch_summary([row[key] for row in records])
               for key in ("seconds", "data_seconds", "teacher_plus_d2h_seconds")}
    times = metrics["seconds"]
    result = {"environment": environment(ms, "pynative", BACKEND), **options, "restored": restored,
              "steady_start": begin, "steady_end": end, "phase_seconds": metrics,
              "patches_per_second": args.batch / times["mean"],
              "head_seconds": {name: {key: batch_summary([r["heads"][name][key] for r in records])
                                       for key in ("wall_seconds", "audited_update_seconds")}
                               for name in trainers},
              "peak_allocated_bytes": allocated, "peak_reserved_bytes": reserved,
              "sample_stream": "DIV2K deterministic, starting at index 6016 before warm-up"}
    states = {}
    result["final_state_sha256"] = {}
    for name, trainer in trainers.items():
        digest = hashlib.sha256()
        arrays = {key: tensor.asnumpy() for key, tensor in sorted(trainer.state_objects().items())}
        for key, array in arrays.items():
            digest.update(key.encode("utf-8"))
            digest.update(array.tobytes())
        result["final_state_sha256"][name] = digest.hexdigest()
        if capture_state:
            states[name] = arrays
    write_json(output / "result.json", result)
    return states


def compare_states(reference, candidate):
    import numpy as np

    checks = {}
    for head, values in reference.items():
        target = candidate[head]
        if values.keys() != target.keys():
            raise AssertionError("State tensor layouts differ")
        groups = {}
        for key, expected in values.items():
            actual = target[key]
            if expected.shape != actual.shape or expected.dtype != actual.dtype:
                raise AssertionError(f"State layout differs for {head}/{key}")
            group = groups.setdefault(key.split(".", 1)[0], {"tensors": 0, "bitwise": 0, "max_abs": 0.0, "failed": []})
            group["tensors"] += 1
            same = np.array_equal(actual, expected)
            group["bitwise"] += int(same)
            peak = float(np.max(np.abs(actual.astype(np.float64) - expected)))
            group["max_abs"] = max(group["max_abs"], peak)
            passed = (np.allclose(actual, expected, atol=1e-6, rtol=1e-4)
                      if np.issubdtype(expected.dtype, np.floating) else same)
            if not passed:
                group["failed"].append(key)
        checks[head] = groups
    return checks


def audit_variants(args, output):
    # Independent restored trajectories in one process, with matching crop and step counts.
    modes = ("serial", "serial-repeat", "prefetch", "device-resident")
    report = {"batch": args.batch, "updates_per_head": args.warmup + args.steps,
              "atol": 1e-6, "rtol": 1e-4, "comparisons": {}}
    reference = None
    baseline_hashes = None
    baseline_losses = None
    for mode in modes:
        args.prefetch = mode == "prefetch"
        args.device_resident = mode == "device-resident"
        dst = create_output(output / mode)
        states = run(args, dst, capture_state=True)
        rows = [json.loads(line) for line in (dst / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
        hashes = [row["batch_sha256"] for row in rows]
        losses = [head["loss_l1"] for row in rows for head in row["heads"].values()]
        if reference is None:
            reference, baseline_hashes, baseline_losses = states, hashes, losses
            continue
        checks = compare_states(reference, states)
        max_loss = max(abs(a - b) for a, b in zip(baseline_losses, losses, strict=True))
        passed = (hashes == baseline_hashes and max_loss <= 1e-6
                  and all(not timers["failed"] for head in checks.values() for timers in head.values()))
        report["comparisons"][mode] = {"passed": passed, "batch_hashes_equal": hashes == baseline_hashes,
                                      "max_abs_step_loss": max_loss, "state": checks}
        write_json(output / "audit.json", report)


def main():
    require_cloud_workspace()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.set_defaults(plan=PLAN)
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument("--prefetch", action="store_true", help="Overlap one unchanged CPU batch with device work")
    variants.add_argument("--device-resident", action="store_true", help="Keep detached teacher tensors on device")
    parser.add_argument("--resume", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--holdout-manifest", type=Path, required=True)
    parser.add_argument("--parity-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch", type=int, choices=(1, 2, 4, 8, 16, 32), required=True)
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--reserve-limit-gib", type=float, default=24.0)
    parser.add_argument("--audit-variants", action="store_true", help="Compare restored FP32 trajectories tensor by tensor")
    args = parser.parse_args()
    if args.warmup < 3 or args.steps < 2:
        parser.error("Use at least three warm-up and two measured steps")
    device_sample()
    output = create_output(args.output)
    if args.audit_variants:
        audit_variants(args, output)
        return
    stop = threading.Event()
    worker = threading.Thread(target=observe, args=(stop, output / "device.jsonl"), daemon=True)
    worker.start()
    try:
        run(args, output)
    finally:
        stop.set()
        worker.join()


if __name__ == "__main__":
    main()
