"""Audit the overlap branches and their two-step paired Ascend smoke run."""

import hashlib
import json
from pathlib import Path
import sys

from tools.cloud_guard import require_cloud_workspace
from tools.experiment import read_json, write_json


GROUPS = ("baseline", "same_window", "overlap")


def audit(work, stage):
    runs = {name: read_json(work / name / "parity.json") for name in GROUPS}
    baseline = runs["baseline"]
    fields = ("checkpoint_sha256", "dataset_manifest_sha256", "environment", "outputs")
    if [runs[name]["mode"] for name in GROUPS] != ["none", "same_window", "overlap"]:
        raise ValueError("Wrong pairing of overlap plans")
    for name in GROUPS[1:]:
        report = runs[name]
        if any(report[field] != baseline[field] for field in fields):
            raise ValueError(f"Unmatched stage-zero inference or checkpoint: {name}")
        if (report["parameter_elements"] != baseline["parameter_elements"] + 50980
                or report["parameter_tensors"] != baseline["parameter_tensors"] + 3):
            raise ValueError(f"Unexpected branch parameter count: {name}")
    if runs["same_window"]["branch"]["parameter_sha256"] != runs["overlap"]["branch"]["parameter_sha256"]:
        raise ValueError("Attention arms started from different new parameters")
    if stage == "parity":
        write_json(work / "parity.json", runs)
        print("Passed exact zero-step parity, window visibility and initial gradients", flush=True)
        return

    results = {}
    reference = None
    for name in GROUPS:
        group = work / name
        train = read_json(group / "train/report.json")
        exported = read_json(group / "ema-readback.json")
        rows = [json.loads(line) for line in (group / "train/train.jsonl").read_text(encoding="utf-8").splitlines()]
        fingerprints = [(row["batch_sha256"], row["sample_sha256"]) for row in rows]
        if [row["step"] for row in rows] != [1, 2] or any(
            not row["all_gradients_finite"] or row["gradient_tensors"] != runs[name]["parameter_tensors"]
            or len(row["sample_sha256"]) != 4 for row in rows
        ):
            raise ValueError(f"Invalid paired gradients or update count: {name}")
        if reference is not None and fingerprints != reference:
            raise ValueError("The smoke jobs used different inputs")
        reference = fingerprints
        if (exported["checkpoint_sha256"] != train["ema"]["checkpoint_sha256"]
                or exported["dataset_manifest_sha256"] != baseline["dataset_manifest_sha256"]
                or exported["mode"] != runs[name]["mode"]):
            raise ValueError(f"Wrong post-training EMA readback: {name}")
        if name != "baseline" and exported["branch"]["parameter_sha256"]["qkv"] == runs[name]["branch"]["parameter_sha256"]["qkv"]:
            raise ValueError(f"Branch QKV did not change: {name}")
        results[name] = {
            "steps": len(rows),
            "step_wall_seconds": [row["step_wall_seconds"] for row in rows],
            "gradient_tensors": [row["gradient_tensors"] for row in rows],
            "finite_gradients": all(row["all_gradients_finite"] for row in rows),
            "allocated_peak_bytes": train["training_allocator_peak_bytes"],
            "reserved_peak_bytes": train["training_pool_peak_reserved_bytes"],
            "ema_readback": exported,
        }
    work_report = {"matched_crops": 8, "data_batch_sha256": hashlib.sha256(json.dumps(reference).encode()).hexdigest(),
                   "groups": results, "passed": True}
    write_json(work / "smoke.json", work_report)
    print("Passed matched two-step training and strict EMA readback", flush=True)


if __name__ == "__main__":
    require_cloud_workspace()
    audit(Path(sys.argv[1]), sys.argv[2])
