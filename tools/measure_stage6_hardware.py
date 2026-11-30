"""Compare Stage6 single-card and two-card capacity on ModelArts."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
from threading import Event, Thread
import time

from tools.cloud_guard import ROOT, require_cloud_workspace
from tools.experiment import PLAN, create_output, read_json, write_json

CANDIDATE = ROOT / "configs/stage6_01_head_origins.json"
RESUME_FROM = 2
STOP_AT = 18


def sample_devices(out, finished):
    with (out / "npu-smi.log").open("w", encoding="utf-8") as log:
        while not finished.is_set():
            log.write(time.strftime("\n%Y-%m-%dT%H:%M:%S%z\n"))
            try:
                result = subprocess.run(["npu-smi", "info"], capture_output=True, text=True, timeout=10)
                log.write(result.stdout + result.stderr)
            except (OSError, subprocess.TimeoutExpired) as error:
                log.write(f"{error}\n")
            log.flush()
            finished.wait(5)


def run_group(group, plan, device, output, resume_from, stop_at):
    directory = output / group
    directory.mkdir()
    env = dict(os.environ, ASCEND_RT_VISIBLE_DEVICES=str(device))
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(ROOT), env.get("PYTHONPATH"))))

    def run(name, action, *extra):
        started = time.monotonic()
        with (directory / f"{name}.log").open("w", encoding="utf-8") as log:
            command = [sys.executable, "-m", "tools.experiment", action, "--plan", str(plan),
                       "--output", str(directory / name), *extra]
            with subprocess.Popen(command, cwd=directory, env=env, stdout=log,
                                  stderr=subprocess.STDOUT) as process:
                print(f"{group} {name}, NPU {device}, PID {process.pid}", flush=True)
                try:
                    code = process.wait(timeout=480)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                    raise
                if code:
                    raise RuntimeError(f"{group} {name} exited with code {code}; see {log.name}")
        return time.monotonic() - started

    elapsed = {}
    elapsed["initial"] = run("initial", "train", "--until-step", str(resume_from))
    first_ckpt = directory / "initial" / f"step_{resume_from:06d}.ckpt"
    elapsed["resumed"] = run("resumed", "train", "--until-step", str(stop_at), "--resume", str(first_ckpt))
    ema = directory / "resumed" / "ema.ckpt"
    elapsed["validation"] = run("validation", "evaluate", "--checkpoint", str(ema),
                                "--conv-backend", "matmul_chunked")

    batch_size = read_json(plan)["training"]["batch_size"]
    initial, resumed, evaluation = (read_json(directory / name / "report.json")
                                    for name in ("initial", "resumed", "validation"))
    rows = []
    for name in ("initial", "resumed"):
        rows.extend(json.loads(line) for line in (directory / name / "train.jsonl").read_text().splitlines())
    if ([row["step"] for row in rows] != list(range(1, stop_at + 1))
            or any(len(row["samples"]) != batch_size or len(row["sample_sha256"]) != batch_size
                   for row in rows)
            or not all(row["all_gradients_finite"] and row["gradient_tensors"] == 916 for row in rows)
            or not resumed.get("resume") or resumed["resume"]["state_tensors_exactly_restored"] != 3667
            or resumed["initial_batch_sha256"] != initial["next_batch_sha256"]
            or not evaluation["complete"] or len(evaluation["rows"]) != 8
            or resumed["ema"]["checkpoint_sha256"] != evaluation["checkpoint"]["checkpoint_sha256"]):
        raise ValueError(f"{group} training, recovery or evaluation is incomplete")
    # Omit both the initial process and the first update after reloading.
    stable = rows[resume_from + 1:]
    step_seconds = [row["step_wall_seconds"] for row in stable]
    summary = {
        "device": device, "configuration": resumed["identity"]["model_config"],
        "source_sha256": resumed["identity"]["source_sha256"],
        "pretrained_sha256": resumed["identity"]["pretrained_sha256"],
        "dataset_manifest_sha256": resumed["identity"]["dataset_manifest_sha256"],
        "batch_sha256": [row["batch_sha256"] for row in rows],
        "sample_sha256": [digest for row in rows for digest in row["sample_sha256"]],
        "ema_sha256": resumed["ema"]["checkpoint_sha256"],
        "steady_updates": len(stable),
        "wall_seconds": elapsed, "warm_step_mean_seconds": statistics.mean(step_seconds),
        "warm_crops_per_second": batch_size * len(stable) / sum(step_seconds),
        "warm_step_median_seconds": statistics.median(step_seconds),
        "warm_update_median_seconds": statistics.median(row["audited_update_seconds"] for row in stable),
        "resumed_overhead_seconds": elapsed["resumed"] - sum(step_seconds),
        "first_update_seconds": initial["first_update_seconds"], "restore_seconds": resumed["restore_seconds"],
        "save_seconds": resumed["save_seconds"], "ema_export_seconds": resumed["ema_export_seconds"],
        "training_peak_allocated_bytes": max(r["training_allocator_peak_bytes"] for r in (initial, resumed)),
        "training_peak_reserved_bytes": max(r["training_pool_peak_reserved_bytes"] for r in (initial, resumed)),
        "validation_wall_seconds": evaluation["evaluation_wall_seconds"],
        "validation_peak_allocated_bytes": evaluation["allocator_peak_bytes"],
        "validation_peak_reserved_bytes": evaluation["pool_peak_reserved_bytes"],
    }
    write_json(directory / "summary.json", summary)
    return summary


def main():
    require_cloud_workspace()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", nargs="+", type=int, required=True,
                        help="One available CANN logical device ID for serial runs, or two for parallel")
    parser.add_argument("--batch-size", type=int, choices=(1, 4),
                        help="Benchmark equal data volume: save at 8 crops and finish at 64 per group")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    devices = args.devices
    if len(devices) not in (1, 2) or min(devices) < 0 or len(set(devices)) != len(devices):
        parser.error("Select one or two distinct nonnegative CANN device IDs")
    visible = os.getenv("ASCEND_RT_VISIBLE_DEVICES")
    if visible and not set(map(str, devices)).issubset(visible.split(",")):
        parser.error("Select only from the inherited ASCEND_RT_VISIBLE_DEVICES")
    plan = read_json(PLAN)
    candidate = read_json(CANDIDATE)
    if candidate.pop("head_origins") != "half_shift" or plan != candidate:
        raise ValueError("Expected identical training and data plans apart from the candidate structure")

    output = create_output(args.output)
    batch_size = args.batch_size or 1
    resume_from, stop_at = RESUME_FROM, STOP_AT
    baseline_path, candidate_path = PLAN, CANDIDATE
    if args.batch_size is not None:
        resume_from, stop_at = 8 // batch_size, 64 // batch_size
        plan["training"]["batch_size"] = batch_size
        baseline_path, candidate_path = output / "baseline.json", output / "candidate.json"
        write_json(baseline_path, plan)
        write_json(candidate_path, {**plan, "head_origins": "half_shift"})
    started = time.monotonic()
    finished = Event()
    monitor = Thread(target=sample_devices, args=(output, finished))
    monitor.start()
    try:
        with ThreadPoolExecutor(max_workers=len(devices)) as pool:
            baseline = pool.submit(run_group, "baseline", baseline_path, devices[0], output, resume_from, stop_at)
            candidate = pool.submit(run_group, "candidate", candidate_path, devices[-1], output, resume_from, stop_at)
            b, c = baseline.result(), candidate.result()
    finally:
        finished.set()
        monitor.join()
    identity = ("source_sha256", "pretrained_sha256", "dataset_manifest_sha256", "batch_sha256", "sample_sha256")
    if any(b[key] != c[key] for key in identity):
        raise ValueError("Original and candidate used different sources, data, parameters or training batches")
    def estimates(crops_per_unit):
        scenarios = {}
        for units in (1000, 2000, 5000):
            group_seconds = [
                units * crops_per_unit / group["warm_crops_per_second"] + (units // 1000) * (
                    group["resumed_overhead_seconds"] + group["wall_seconds"]["validation"])
                for group in (b, c)
            ]
            pair_seconds = sum(group_seconds) if len(devices) == 1 else max(group_seconds)
            scenarios[str(units)] = {"baseline_seconds": group_seconds[0], "candidate_seconds": group_seconds[1],
                                     "pair_seconds": pair_seconds}
        return scenarios
    write_json(output / "summary.json", {
        "devices": devices, "cann_home": os.getenv("ASCEND_HOME_PATH"), "python": sys.version,
        "pair_wall_seconds": time.monotonic() - started, "paired_batch_count": stop_at, "batch_size": batch_size,
        "paired_crop_count": stop_at * batch_size, "resume_after_crops": resume_from * batch_size,
        "baseline": b, "candidate": c, "planning_estimates": estimates(batch_size),
        "planning_estimates_by_crop": estimates(1),
    })


if __name__ == "__main__":
    main()
