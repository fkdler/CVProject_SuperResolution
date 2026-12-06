"""Audit FIPER paired training and full-image ablations using saved reports."""

import argparse
import hashlib
import json
from pathlib import Path
import statistics

from tools.experiment import read_json, write_json
from tools.feature_adapter import summarize_comparison
from tools.study_fiper import PLAN, check_gradient_routing


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def audit_segments(run, labels, plan_path):
    plan = read_json(plan_path)
    parity = read_json(run / "parity/report.json")
    holdout = file_hash(run / "holdout/manifest.json")
    counts = parity["parameter_elements"]
    if (not all(parity["geometry"].values()) or len(set(counts.values())) != 1
            or any(len({row["output_sha256"] for row in group.values()}) != 1
                   for group in parity["bitwise_parity"].values())):
        raise ValueError("Step-zero geometry, parameter capacity or output parity failed")
    start = 0
    previous = {}
    for label in labels:
        directory = run / label
        report = read_json(directory / "report.json")
        stop = report["completed_steps"]
        with (directory / "train.jsonl").open(encoding="utf-8") as stream:
            rows = [json.loads(line) for line in stream]
        if (report["plan"] != plan or report["start_step"] != start or stop != int(label[4:])
                or not report["frozen_backbone_unchanged"] or report["environment"] != parity["environment"]
                or [row["step"] for row in rows] != list(range(start + 1, stop + 1))):
            raise ValueError(f"Training configuration, step sequence or backbone mismatch in {label}")
        for row in rows:
            step = row["step"]
            size = plan["training"]["batch_size"]
            if ([sample["global_sample"] for sample in row["samples"]] != list(range((step - 1) * size, step * size))
                    or len(row["batch_sha256"]) != 64 or set(row["variants"]) != set(plan["variants"])
                    or any(item["step"] != step or not item["all_gradients_finite"]
                           for item in row["variants"].values())):
                raise ValueError(f"Invalid paired update at step {step}")
            if step <= 2:
                check_gradient_routing(step, row["variants"])
        current = {}
        for name in plan["variants"]:
            state = directory / f"{name}_state.ckpt"
            state_hash = file_hash(state)
            if previous and report["restored"][name]["checkpoint_sha256"] != previous[name]:
                raise ValueError(f"Wrong resumed state in {name}/{label}")
            for kind, artifact in report["artifacts"][name].items():
                checkpoint = directory / f"{name}_{kind}.ckpt"
                if (artifact != read_json(checkpoint.with_suffix(".json"))
                        or artifact["checkpoint_sha256"] != file_hash(checkpoint)
                        or artifact["training_checkpoint_sha256"] != state_hash
                        or artifact["base_sha256"] != parity["official_sha256"]
                        or artifact["dataset_manifest_sha256"] != parity["dataset_manifest_sha256"]
                        or artifact["holdout_manifest_sha256"] != holdout
                        or artifact["shared_initialization_sha256"] != parity["shared_initialization_sha256"]
                        or artifact["plan_sha256"] != file_hash(plan_path)
                        or artifact["parameter_elements"] != counts[name] or artifact["completed_steps"] != stop):
                    raise ValueError(f"Invalid checkpoint or training lineage in {name}/{kind}/{label}")
            current[name] = state_hash
        previous = current
        start = stop
    return report


def contrast(control, candidate):
    summary = summarize_comparison(control, candidate)
    gains = [row["delta_psnr"] for row in summary["per_image_deltas"]]
    summary["median_psnr_gain_db"] = statistics.median(gains)
    summary["mean_psnr_gain_without_best_image_db"] = (sum(gains) - max(gains)) / (len(gains) - 1)
    return summary


def compare(run, plan, training):
    baseline = read_json(run / "official/report.json")
    if (baseline["split"] != "div2k-valid" or baseline["scope"] != "full-image"
            or baseline["protocol"] != {"channel": "BT.601 Y", "crop_border_hr": 4}
            or len(baseline["rows"]) != 8 or not baseline["complete"]):
        raise ValueError("Invalid official DIV2K full-image comparison")
    reports, summaries = {}, {}
    for name in plan["variants"]:
        for kind in ("ema", "live"):
            key = f"{name}_{kind}"
            report = read_json(run / key / "report.json")
            if report["feature_adapter"] != training["artifacts"][name][kind] or not report["feature_residual_measured"]:
                raise ValueError(f"Unexpected checkpoint or missing residual measurement for {key}")
            changes = []
            for original, row in zip(baseline["rows"], report["rows"], strict=True):
                if (row["disabled_prediction_sha256"] != original["prediction_sha256"]
                        or row["disabled_psnr"] != original["psnr"] or row["disabled_ssim"] != original["ssim"]):
                    raise ValueError(f"Disabling {key} must reproduce the official image {row['id']}")
                changes.append({field: row[field] for field in
                                ("id", "enabled_delta_psnr", "enabled_delta_ssim", "changed_uint8_fraction")})
            reports[key] = report
            summaries[f"{key}_vs_official"] = contrast(baseline, report)
            summaries[f"{key}_disabled"] = changes
    for kind in ("ema", "live"):
        summaries[f"factorized_{kind}_vs_concat"] = contrast(reports[f"concat_{kind}"], reports[f"factorized_{kind}"])
    criteria = plan["acceptance"]
    official = summaries["factorized_ema_vs_official"]
    concat = summaries["factorized_ema_vs_concat"]
    checks = {
        "official_mean_gain": official["mean_psnr_gain_db"] >= criteria["min_psnr_gain_vs_official_db"],
        "concat_mean_gain": concat["mean_psnr_gain_db"] > 0,
        "official_improved_count": official["psnr_improved_count"] >= criteria["min_improved_images"],
        "concat_improved_count": concat["psnr_improved_count"] >= criteria["min_improved_images"],
        "official_gain_without_best_image": official["mean_psnr_gain_without_best_image_db"] > 0,
        "concat_gain_without_best_image": concat["mean_psnr_gain_without_best_image_db"] > 0,
    }
    write_json(run / "comparison.json", {"official": baseline["average"], "criteria": checks,
                                         "advance_to_confirmation": all(checks.values()), "comparisons": summaries})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("phase", choices=("pilot", "formal"))
    parser.add_argument("--plan", type=Path, default=PLAN)
    args = parser.parse_args()
    labels = ["step0032"] if args.phase == "pilot" else ["step0032", "step0256", "step1000"]
    training = audit_segments(args.run, labels, args.plan)
    if args.phase == "formal":
        compare(args.run, read_json(args.plan), training)
    print(f"FIPER {args.phase} audit passed")


if __name__ == "__main__":
    main()
