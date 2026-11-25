"""Audit full-image paired quality and sequential inference cost on ModelArts."""

import argparse
import math
from pathlib import Path
import statistics

from tools.cloud_guard import ROOT, require_cloud_workspace
from tools.experiment import WORK, read_json, write_json

VIEW_COUNTS = {"single": 1, "hflip": 2, "d4": 8}
MIN_PSNR_GAIN = 0.05


def audit(run, split):
    div2k = split == "div2k-valid"
    modes = ("single", "hflip", "d4") if div2k else ("single", "d4")
    reports = {mode: read_json(run / f"{split}_{mode}" / "report.json") for mode in modes}
    baseline = reports["single"]
    keys = ("split", "scope", "protocol", "quantization", "padding", "dataset_manifest_sha256",
            "checkpoint", "environment", "source_sha256", "evaluation_order", "inference_timing_scope")
    expected = read_json(ROOT / ("docs/verification/experiment_baseline/acceptance.json" if div2k else
                                 "docs/verification/stage3/evaluation_parity.json"))
    identity = {
        "checkpoint_sha256": baseline["checkpoint"]["checkpoint_sha256"],
        "environment": baseline["environment"],
        "source_sha256": baseline["source_sha256"],
    }
    if (baseline["split"] != split or baseline["scope"] != "full-image"
            or baseline["protocol"] != {"channel": "BT.601 Y", "crop_border_hr": 4}
            or baseline["dataset_manifest_sha256"] != expected["dataset_manifest_sha256"]
            or baseline["checkpoint"]["kind"] != "official_conversion"
            or len(baseline["rows"]) != (8 if div2k else 14)):
        raise ValueError("Report differs from the frozen dataset, checkpoint or metric protocol")
    if not div2k:
        validation = read_json(run / "div2k-valid_acceptance.json")
        if not validation["passed"] or validation["identity"] != identity:
            raise ValueError("Set14 requires the frozen candidate that passed DIV2K validation")

    summary = {}
    for mode, report in reports.items():
        view = report["self_ensemble"]
        if (not report["complete"] or view["mode"] != mode or len(view["views"]) != VIEW_COUNTS[mode]
                or any(report[key] != baseline[key] for key in keys)
                or not 0 < report["allocator_peak_bytes"] <= report["pool_peak_reserved_bytes"]):
            raise ValueError(f"Incompatible {mode} report for {split}")
        rows = []
        for control, candidate in zip(baseline["rows"], report["rows"], strict=True):
            if (any(control[key] != candidate[key] for key in
                    ("id", "lr_sha256", "hr_sha256", "lr_shape", "bottom_hr", "right_hr"))
                    or not all(math.isfinite(candidate[key]) for key in ("psnr", "ssim", "inference_seconds"))
                    or candidate["inference_seconds"] <= 0):
                raise ValueError(f"Invalid or mismatched image in {mode} for {split}")
            rows.append({"id": candidate["id"], "delta_psnr": candidate["psnr"] - control["psnr"],
                         "delta_ssim": candidate["ssim"] - control["ssim"]})
        summary[mode] = {
            "views": view["views"],
            "average": report["average"],
            "mean_psnr_gain_db": statistics.mean(row["delta_psnr"] for row in rows),
            "mean_ssim_gain": statistics.mean(row["delta_ssim"] for row in rows),
            "psnr_improved_count": sum(row["delta_psnr"] > 0 for row in rows),
            "worst_psnr_gain_db": min(row["delta_psnr"] for row in rows),
            "inference_total_seconds": sum(row["inference_seconds"] for row in report["rows"]),
            "allocator_peak_bytes": report["allocator_peak_bytes"],
            "pool_peak_reserved_bytes": report["pool_peak_reserved_bytes"],
            "per_image_deltas": rows,
        }

    d4 = summary["d4"]
    checks = {
        "d4_mean_psnr_gain_at_least_0_05_db": d4["mean_psnr_gain_db"] >= MIN_PSNR_GAIN,
        "d4_mean_ssim_nondecreasing": d4["mean_ssim_gain"] >= 0,
        "d4_psnr_improves_majority_of_images": d4["psnr_improved_count"] > len(baseline["rows"]) / 2,
    }
    return {"split": split, "passed": all(checks.values()), "checks": checks, "identity": identity,
            "protocol": baseline["protocol"], "dataset_manifest_sha256": baseline["dataset_manifest_sha256"],
            "modes": summary}


def main():
    require_cloud_workspace()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--split", choices=("div2k-valid", "set14"), required=True)
    args = parser.parse_args()
    run = args.run_dir.resolve()
    if not run.is_relative_to(WORK):
        raise ValueError("Audit only run artifacts in persistent work storage")
    summary = audit(run, args.split)
    write_json(run / f"{args.split}_acceptance.json", summary)
    if not summary["passed"]:
        raise SystemExit("D4 did not reach the predeclared quality threshold. See the split's acceptance JSON")


if __name__ == "__main__":
    main()
