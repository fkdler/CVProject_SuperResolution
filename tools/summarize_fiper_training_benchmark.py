"""Summarize the Stage A benchmark and extrapolate compute-only Notebook cost."""

import argparse
import csv
import json
import math
from pathlib import Path
import statistics

from tools.cloud_guard import require_cloud_workspace
from tools.experiment import read_json, write_json


def json_lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def collect(directory):
    result = read_json(directory / "result.json")
    metrics = result["phase_seconds"]
    steps = json_lines(directory / "steps.jsonl")
    steady = steps[result["warmup"]:]
    assert len(steady) == result["measured"]
    assert all(value["all_gradients_finite"] for step in steps for value in step["heads"].values())
    device = [r for r in json_lines(directory / "device.jsonl")
              if result["steady_start"] <= r["time"] <= result["steady_end"] and "hbm_mb" in r]
    if not device:
        raise ValueError(f"No valid steady-state telemetry for {directory.name}")
    cores = [r["aicore_pct"] for r in device]
    second_half = len(steady) // 2
    return {
        "batch": result["batch"], "measured_steps": len(steady),
        "cold_seconds": steps[0]["seconds"], "step_mean_seconds": metrics["seconds"]["mean"],
        "step_p50_seconds": metrics["seconds"]["p50"], "step_p90_seconds": metrics["seconds"]["p90"],
        "first_half_mean_seconds": statistics.mean(s["seconds"] for s in steady[:second_half]),
        "second_half_mean_seconds": statistics.mean(s["seconds"] for s in steady[second_half:]),
        "patches_per_second": result["patches_per_second"],
        "data_wait_mean_seconds": metrics["data_seconds"]["mean"],
        "teacher_d2h_mean_seconds": metrics["teacher_plus_d2h_seconds"]["mean"],
        "e1_mean_seconds": result["head_seconds"]["concat"]["wall_seconds"]["mean"],
        "e2_mean_seconds": result["head_seconds"]["factorized"]["wall_seconds"]["mean"],
        "allocated_gib": result["peak_allocated_bytes"] / 1024**3,
        "reserved_gib": result["peak_reserved_bytes"] / 1024**3,
        "device_samples": len(device), "hbm_sample_peak_mb": max(r["hbm_mb"] for r in device),
        "hbm_total_mb": device[0]["total_mb"],
        "aicore_mean_pct": statistics.mean(cores), "aicore_p50_pct": statistics.median(cores),
        "aicore_sample_max_pct": max(cores), "variant": directory.name.rsplit("-batch-", 1)[0] if "-batch-" in directory.name else "serial",
    }


def costs(row, price):
    batch = row["batch"]
    for original_updates in (5000, 10000, 50000):
        for basis, updates in (
            ("optimizer_updates", original_updates),
            ("samples_at_stage_a_batch4", math.ceil(original_updates * 4 / batch)),
        ):
            hours = updates * row["step_mean_seconds"] / 3600
            yield {"batch": batch, "variant": row["variant"], "basis": basis, "stage_a_steps": original_updates,
                   "optimizer_updates_per_head": updates, "shared_input_patches": updates * batch,
                   "npu_hours": hours, "estimated_cny": hours * price}


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    require_cloud_workspace()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sweep", type=Path)
    parser.add_argument("--price", type=float, required=True, help="Reference hourly rate in CNY")
    parser.add_argument("--state-audit", type=Path)
    args = parser.parse_args()
    root = args.sweep
    directories = sorted((p.parent for p in root.glob("batch-*/result.json")), key=lambda p: int(p.name[6:]))
    rows = [collect(p) for p in directories]
    report = {"hourly_reference_cny": args.price, "batches": rows,
              "sweep_stop": (root / "sweep-stop.txt").read_text(encoding="utf-8").strip()}
    comparisons = read_json(args.state_audit)["comparisons"] if args.state_audit else {}
    for mode in ("prefetch", "device-resident"):
        candidate = root / f"{mode}-batch-4"
        if not (candidate / "result.json").exists():
            continue
        row = collect(candidate)
        baseline = root / "batch-4"
        baseline_steps = json_lines(baseline / "steps.jsonl")
        candidate_steps = json_lines(candidate / "steps.jsonl")
        hashes = [step["batch_sha256"] for step in baseline_steps] == [step["batch_sha256"] for step in candidate_steps]
        states = (read_json(baseline / "result.json")["final_state_sha256"]
                  == read_json(candidate / "result.json")["final_state_sha256"])
        differences = [abs(a["heads"][name]["loss_l1"] - b["heads"][name]["loss_l1"])
                       for a, b in zip(baseline_steps, candidate_steps, strict=True) for name in a["heads"]]
        loss_delta = max(differences)
        tested = comparisons.get("serial-repeat", {}).get("passed") and comparisons.get(mode, {}).get("passed")
        tolerance_passed = bool(tested and loss_delta <= 1e-6)
        report[f"{mode}_audit"] = {"all_batch_hashes_equal": hashes, "final_full_states_bitwise_equal": states,
                                   "max_abs_step_loss": loss_delta, "repeat_state_tolerance_passed": tolerance_passed}
        if hashes and (states or tolerance_passed):
            rows.append(row)
        else:
            report[f"unverified_{mode}"] = row
    estimates = [estimate for row in rows for estimate in costs(row, args.price)]
    write_csv(root / "batch-summary.csv", rows)
    write_csv(root / "cost-projection.csv", estimates)
    write_json(root / "summary.json", report)


if __name__ == "__main__":
    main()
