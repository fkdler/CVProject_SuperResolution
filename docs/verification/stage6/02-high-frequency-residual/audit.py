"""Audit parity, paired batches and the Stage 6 high-frequency validation gate."""

import csv
import json
from pathlib import Path
import statistics
import sys

from tools.cloud_guard import require_cloud_workspace
from tools.experiment import read_json, write_json


GROUPS = ("baseline", "plain", "highpass")


def verify(work):
    runs = {name: read_json(work / name / "parity.json") for name in GROUPS}
    baseline, plain, highpass = (runs[name] for name in GROUPS)
    if [baseline["mode"], plain["mode"], highpass["mode"]] != ["none", "plain", "highpass"]:
        raise ValueError("Unexpected parity groups")
    for variant in (plain, highpass):
        for field in ("outputs", "environment", "official_ema_sha256", "dataset_manifest_sha256"):
            if variant[field] != baseline[field]:
                raise ValueError(f"Zero-step parity mismatch: {variant['mode']} {field}")
        if (variant["parameter_tensors"] != baseline["parameter_tensors"] + 2
                or variant["parameter_elements"] != baseline["parameter_elements"] + 34020):
            raise ValueError("Unexpected parameter count in the new branch")
    if plain["branch"]["depthwise_init_sha256"] != highpass["branch"]["depthwise_init_sha256"]:
        raise ValueError("New branches must use the same initial parameters")
    write_json(work / "parity.json", runs)
    print("Exact zero-step parity and projection gradients verified for both branches", flush=True)


def compare(work, official):
    parity = read_json(work / "parity.json")
    initial = read_json(official)
    validations = {}
    training = {}
    batches_reference = None
    for name in GROUPS:
        root = work / name
        evaluation = read_json(root / "validation/report.json")
        train = read_json(root / "train/report.json")
        batches = []
        log = (root / "train/train.jsonl").read_text(encoding="utf-8").splitlines()
        for step, raw in enumerate(log, 1):
            row = json.loads(raw)
            if (row["step"] != step or not row["all_gradients_finite"] or len(row["sample_sha256"]) != 4
                    or row["gradient_tensors"] != parity[name]["parameter_tensors"]):
                raise ValueError(f"Invalid gradient, step or batch evidence: {name} step {step}")
            batches.append((row["batch_sha256"], row["sample_sha256"]))
        if len(batches) != 256 or batches_reference is not None and batches_reference != batches:
            raise ValueError(f"Different train crops or update count: {name}")
        batches_reference = batches
        if (not evaluation["complete"] or evaluation["checkpoint"]["step"] != 256
                or evaluation["checkpoint"]["checkpoint_sha256"] != train["ema"]["checkpoint_sha256"]
                or train["identity"]["pretrained_sha256"] != parity[name]["official_ema_sha256"]
                or evaluation["checkpoint"]["config"].get("detail_residual", "none") != parity[name]["mode"]
                or evaluation["dataset_manifest_sha256"] != initial["dataset_manifest_sha256"]
                or len(evaluation["rows"]) != 8):
            raise ValueError(f"Invalid EMA or validation identity: {name}")
        for field in ("protocol", "self_ensemble", "padding", "quantization"):
            if evaluation[field] != initial[field]:
                raise ValueError(f"Evaluation protocol changed: {field}")
        validations[name] = evaluation
        training[name] = {
            key: train[key] for key in ("training_wall_seconds", "warm_update_median_seconds",
                                        "training_allocator_peak_bytes", "training_pool_peak_reserved_bytes")
        }

    sources = [report["source_sha256"] for report in validations.values()]
    if sources.count(sources[0]) != len(sources):
        raise ValueError("Evaluations used different sources")
    rows = []
    named = {"official": initial, **validations}
    for images in zip(*(item["rows"] for item in named.values()), strict=True):
        anchor, *_ = images
        if any(any(image[k] != anchor[k] for k in ("id", "lr_sha256", "hr_sha256")) for image in images):
            raise ValueError("Validation inputs differ")
        row = {"id": anchor["id"]}
        for name, image in zip(named, images, strict=True):
            for metric in ("psnr", "ssim"):
                row[f"{name}_{metric}"] = image[metric]
        for name in ("official", "baseline", "plain"):
            row[f"highpass_minus_{name}_psnr"] = row["highpass_psnr"] - row[f"{name}_psnr"]
        rows.append(row)
    deltas = {
        name: {"mean_delta_psnr": statistics.mean(row[f"highpass_minus_{name}_psnr"] for row in rows),
               "improved_images": sum(row[f"highpass_minus_{name}_psnr"] > 0 for row in rows)}
        for name in ("official", "baseline", "plain")
    }
    result = {
        "steps": 256, "matched_training_crops": 1024,
        "dataset_manifest_sha256": initial["dataset_manifest_sha256"],
        "official_ema_sha256": initial["checkpoint"]["checkpoint_sha256"],
        "trained_ema_sha256": {name: report["checkpoint"]["checkpoint_sha256"]
                               for name, report in validations.items()},
        "training": training,
        "averages": {name: report["average"] for name, report in named.items()},
        "highpass_deltas": deltas,
        "passed": all(deltas[name]["mean_delta_psnr"] > 0 and deltas[name]["improved_images"] >= 5
                      for name in ("baseline", "plain")),
    }
    write_json(work / "comparison.json", result)
    with (work / "comparison.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)


def main():
    require_cloud_workspace()
    stage, path, *details = sys.argv[1:]
    if stage == "verify":
        verify(Path(path))
    else:
        compare(Path(path), Path(details[0]))


if __name__ == "__main__":
    main()
