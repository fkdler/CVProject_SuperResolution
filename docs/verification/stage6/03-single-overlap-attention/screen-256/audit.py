"""Audit the three paired Stage 6 overlapping-attention trajectories on ModelArts."""

import csv
import hashlib
import json
from pathlib import Path
import statistics
import sys

from tools.cloud_guard import require_cloud_workspace
from tools.experiment import read_json, write_json


GROUPS = {"baseline": "none", "same_window": "same_window", "overlap": "overlap"}
STEPS = 256
BATCH_SIZE = 4


def compare(work, official):
    parity = read_json(work / "parity.json")
    initial = read_json(official)
    validations = {}
    training = {}
    batch_reference = None
    plan_reference = None
    source_reference = None
    for name, mode in GROUPS.items():
        root = work / name
        validation = read_json(root / "validation/report.json")
        train = read_json(root / "train/report.json")
        plan = {key: value for key, value in train["plan"].items() if key != "overlap_attention"}
        if (plan["total_steps"] != STEPS or train["initial_step"] != 0
                or plan["training"]["batch_size"] != BATCH_SIZE
                or train["plan"].get("overlap_attention", "none") != mode
                or plan_reference is not None and plan != plan_reference):
            raise ValueError(f"Training plan differs beyond the experiment arm: {name}")
        plan_reference = plan
        batches = []
        timings = []
        log = (root / "train/train.jsonl").read_text(encoding="utf-8").splitlines()
        for step, raw in enumerate(log, 1):
            row = json.loads(raw)
            if (row["step"] != step or not row["all_gradients_finite"] or len(row["sample_sha256"]) != BATCH_SIZE
                    or row["gradient_tensors"] != parity[name]["parameter_tensors"]):
                raise ValueError(f"Incorrect step, crops or gradients: {name} step {step}")
            batches.append((row["batch_sha256"], row["sample_sha256"]))
            timings.append(row["step_wall_seconds"])
        if len(batches) != STEPS or batch_reference is not None and batches != batch_reference:
            raise ValueError(f"Different train crops or update count: {name}")
        batch_reference = batches
        checkpoint = validation["checkpoint"]
        if (not validation["complete"] or checkpoint["kind"] != "experiment_ema" or checkpoint["step"] != STEPS
                or checkpoint["checkpoint_sha256"] != train["ema"]["checkpoint_sha256"]
                or checkpoint["config"].get("overlap_attention", "none") != mode
                or train["identity"]["pretrained_sha256"] != parity[name]["checkpoint_sha256"]
                or train["identity"]["pretrained_sha256"] != initial["checkpoint"]["checkpoint_sha256"]
                or train["identity"]["dataset_manifest_sha256"] != initial["dataset_manifest_sha256"]
                or validation["source_sha256"] != train["identity"]["source_sha256"]
                or source_reference is not None and validation["source_sha256"] != source_reference
                or len(validation["rows"]) != 8):
            raise ValueError(f"Invalid EMA, provenance or validation identity: {name}")
        source_reference = validation["source_sha256"]
        for field in ("split", "scope", "protocol", "self_ensemble", "padding", "quantization", "dataset_manifest_sha256",
                      "environment", "evaluation_order"):
            if validation[field] != initial[field]:
                raise ValueError(f"Validation field differs from fixed official reference: {name} {field}")
        validations[name] = validation
        training[name] = {
            "training_wall_seconds": train["training_wall_seconds"],
            "warm_update_median_seconds": train["warm_update_median_seconds"],
            "warm_step_wall_median_seconds": statistics.median(timings[1:]),
            "training_allocator_peak_bytes": train["training_allocator_peak_bytes"],
            "training_pool_peak_reserved_bytes": train["training_pool_peak_reserved_bytes"],
            "validation_wall_seconds": validation["evaluation_wall_seconds"],
        }

    named = {"official": initial, **validations}
    comparisons = ("official", "baseline", "same_window")
    rows = []
    for images in zip(*(item["rows"] for item in named.values()), strict=True):
        anchor = images[0]
        if any(any(image[key] != anchor[key] for key in ("id", "lr_sha256", "hr_sha256", "lr_shape", "bottom_hr", "right_hr"))
               for image in images):
            raise ValueError("Validation inputs differ")
        row = {"id": anchor["id"]}
        for name, image in zip(named, images, strict=True):
            for metric in ("psnr", "ssim"):
                row[f"{name}_{metric}"] = image[metric]
        for name in comparisons:
            row[f"overlap_minus_{name}_psnr"] = row["overlap_psnr"] - row[f"{name}_psnr"]
        rows.append(row)
    deltas = {
        name: {"mean_delta_psnr": statistics.mean(row[f"overlap_minus_{name}_psnr"] for row in rows),
               "improved_images": sum(row[f"overlap_minus_{name}_psnr"] > 0 for row in rows)}
        for name in comparisons
    }
    result = {
        "steps": STEPS,
        "matched_training_crops": STEPS * BATCH_SIZE,
        "batch_and_crop_sequence_sha256": hashlib.sha256(json.dumps(batch_reference).encode("utf-8")).hexdigest(),
        "dataset_manifest_sha256": initial["dataset_manifest_sha256"],
        "official_ema_sha256": initial["checkpoint"]["checkpoint_sha256"],
        "trained_ema_sha256": {name: report["checkpoint"]["checkpoint_sha256"]
                               for name, report in validations.items()},
        "training": training,
        "averages": {name: report["average"] for name, report in named.items()},
        "overlap_deltas": deltas,
        "passed": all(deltas[name]["mean_delta_psnr"] > 0 and deltas[name]["improved_images"] >= 5
                      for name in ("baseline", "same_window")),
    }
    write_json(work / "comparison.json", result)
    with (work / "comparison.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    require_cloud_workspace()
    compare(Path(sys.argv[1]), Path(sys.argv[2]))
