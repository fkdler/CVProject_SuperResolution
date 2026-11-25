"""Compare bicubic data-consistency candidates on DIV2K and freeze one for Set14."""

import argparse
import math
from pathlib import Path
import statistics

from tools.cloud_guard import ROOT, require_cloud_workspace
from tools.experiment import WORK, read_json, write_json

VARIANTS = ("center1", "center4", "interval4")
MIN_GAIN_DB = 0.02


def audit(run, split):
    is_valid = split == "div2k-valid"
    baseline = read_json(run / f"{split}_baseline/report.json")
    manifest_source = ROOT / ("docs/verification/experiment_baseline/acceptance.json" if is_valid else
                              "docs/verification/stage3/evaluation_parity.json")
    identity = {"checkpoint_sha256": baseline["checkpoint"]["checkpoint_sha256"],
                "source_sha256": baseline["source_sha256"], "environment": baseline["environment"]}
    if (baseline["split"] != split or len(baseline["rows"]) != (8 if is_valid else 14)
            or baseline["dataset_manifest_sha256"] != read_json(manifest_source)["dataset_manifest_sha256"]
            or baseline["scope"] != "full-image" or baseline["checkpoint"]["kind"] != "official_conversion"
            or baseline["protocol"] != {"channel": "BT.601 Y", "crop_border_hr": 4}):
        raise ValueError("Unexpected image set, protocol or model in baseline")
    variants = VARIANTS
    if not is_valid:
        validation = read_json(run / "div2k-valid_acceptance.json")
        if validation["identity"] != identity or validation["selected"] not in VARIANTS:
            raise ValueError("Set14 requires a candidate and code identity frozen on DIV2K")
        variants = (validation["selected"],)
    summary = {}
    keys = ("split", "checkpoint", "environment", "source_sha256", "scope", "protocol", "quantization", "padding",
            "evaluation_order", "dataset_manifest_sha256", "inference_timing_scope")
    measures = ("sr_lr_rmse_codes", "sr_lr_bin_violation_rmse_codes", "hr_lr_rmse_codes",
                "hr_lr_bin_violation_rmse_codes", "inference_seconds")
    for name in ("baseline", *variants):
        report = baseline if name == "baseline" else read_json(run / f"{split}_{name}/report.json")
        if (not report["complete"] or report["bicubic_projection"] != name
                or report["self_ensemble"]["mode"] != "single" or "patch_adapter" in report
                or any(report[key] != baseline[key] for key in keys)):
            raise ValueError(f"Incompatible paired report for {name}")
        deltas = []
        for left, right in zip(baseline["rows"], report["rows"], strict=True):
            if (any(left[key] != right[key] for key in ("id", "lr_sha256", "hr_sha256", "bottom_hr", "right_hr"))
                    or any(abs(left[key] - right[key]) > 1e-5 for key in measures[2:4])
                    or not all(math.isfinite(right[key]) for key in ("psnr", "ssim", *measures))):
                raise ValueError(f"Invalid paired image or ground-truth diagnostics for {name}")
            deltas.append({"id": left["id"], "psnr_gain_db": right["psnr"] - left["psnr"],
                           "ssim_gain": right["ssim"] - left["ssim"],
                           **{key: right[key] for key in measures}})
        summary[name] = {
            "average": report["average"],
            "mean_psnr_gain_db": statistics.mean(row["psnr_gain_db"] for row in deltas),
            "mean_ssim_gain": statistics.mean(row["ssim_gain"] for row in deltas),
            "psnr_improved_count": sum(row["psnr_gain_db"] > 0 for row in deltas),
            "inference_total_seconds": sum(row["inference_seconds"] for row in deltas),
            "allocator_peak_bytes": report["allocator_peak_bytes"],
            **{key: statistics.mean(row[key] for row in deltas) for key in measures[:4]},
            "per_image": deltas,
        }
    def eligible(mode):
        result = summary[mode]
        return (result["mean_psnr_gain_db"] >= MIN_GAIN_DB and result["mean_ssim_gain"] >= 0
                and result["psnr_improved_count"] > len(baseline["rows"]) / 2)

    selected = max((mode for mode in variants if eligible(mode)),
                   key=lambda mode: summary[mode]["mean_psnr_gain_db"], default=None) if is_valid else variants[0]
    return {"split": split, "identity": identity, "dataset_manifest_sha256": baseline["dataset_manifest_sha256"],
            "min_gain_db": MIN_GAIN_DB, "accepted": selected is not None and eligible(selected),
            "selected": selected, "modes": summary}


def main():
    require_cloud_workspace()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--split", choices=("div2k-valid", "set14"), required=True)
    args = parser.parse_args()
    run = args.run.resolve()
    if not run.is_relative_to(WORK):
        raise ValueError("Use persistent cloud work storage")
    result = audit(run, args.split)
    write_json(run / f"{args.split}_acceptance.json", result)
    if result["selected"]:
        print(result["selected"])


if __name__ == "__main__":
    main()
