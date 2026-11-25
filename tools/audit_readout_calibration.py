"""Compare held-out luminance calibrations and freeze an eligible version for Set14."""

import argparse
import math
from pathlib import Path
import statistics

from tools.cloud_guard import ROOT, require_cloud_workspace
from tools.experiment import WORK, read_json, write_json

MODES = ("point", "spatial")
MIN_GAIN_DB = 0.02


def audit(run, split):
    from drct_ms.evaluation import file_sha256

    valid = split == "div2k-valid"
    fit = read_json(run / "fit/report.json")
    if fit["calibration_sha256"] != file_sha256(run / "fit/calibration.json"):
        raise ValueError("Calibration did not come from the recorded fit")
    base = read_json(run / f"{split}_baseline/report.json")
    identity = {"calibration_sha256": fit["calibration_sha256"], "base_sha256": fit["base_sha256"],
                "environment": fit["environment"], "source_sha256": fit["source_sha256"]}
    manifest_file = ROOT / ("docs/verification/experiment_baseline/acceptance.json" if valid else
                            "docs/verification/stage3/evaluation_parity.json")
    if (base["checkpoint"]["checkpoint_sha256"] != identity["base_sha256"]
            or base["source_sha256"] != identity["source_sha256"] or base["environment"] != identity["environment"]
            or base["split"] != split or len(base["rows"]) != (8 if valid else 14)
            or base["dataset_manifest_sha256"] != read_json(manifest_file)["dataset_manifest_sha256"]
            or base["protocol"] != {"channel": "BT.601 Y", "crop_border_hr": 4}
            or "readout_calibration" in base):
        raise ValueError("Baseline does not match the fit or frozen evaluation protocol")
    modes = MODES
    if not valid:
        validation = read_json(run / "div2k-valid_acceptance.json")
        if validation["identity"] != identity or validation["selected"] not in MODES:
            raise ValueError("Set14 requires a candidate frozen on DIV2K")
        modes = (validation["selected"],)
    pairs = {}
    keys = ("split", "checkpoint", "environment", "source_sha256", "scope", "protocol", "quantization", "padding",
            "dataset_manifest_sha256", "evaluation_order", "self_ensemble")
    for mode in ("baseline", *modes):
        report = base if mode == "baseline" else read_json(run / f"{split}_{mode}/report.json")
        if (not report["complete"] or report["scope"] != "full-image" or report["self_ensemble"]["mode"] != "single"
                or any(report[k] != base[k] for k in keys)):
            raise ValueError(f"Incompatible single-view evaluation in {mode}")
        if mode != "baseline" and report["readout_calibration"] != {
            "mode": mode, "sha256": identity["calibration_sha256"], "training_dataset_sha256": fit["dataset_manifest_sha256"]
        }:
            raise ValueError(f"Evaluated calibration differs from the fit in {mode}")
        rows = []
        for a, b in zip(base["rows"], report["rows"], strict=True):
            if (any(a[key] != b[key] for key in ("id", "lr_sha256", "hr_sha256", "bottom_hr", "right_hr"))
                    or not all(math.isfinite(b[key]) for key in ("psnr", "ssim", "inference_seconds"))):
                raise ValueError("Mismatched paired image or nonfinite metrics")
            rows.append({"id": a["id"], "psnr_gain": b["psnr"] - a["psnr"], "ssim_gain": b["ssim"] - a["ssim"]})
        pairs[mode] = {"average": report["average"], "mean_psnr_gain_db": statistics.mean(row["psnr_gain"] for row in rows),
                       "mean_ssim_gain": statistics.mean(row["ssim_gain"] for row in rows),
                       "psnr_improved_count": sum(row["psnr_gain"] > 0 for row in rows), "per_image": rows,
                       "inference_total_seconds": sum(row["inference_seconds"] for row in report["rows"]),
                       "allocator_peak_bytes": report["allocator_peak_bytes"]}

    def eligible(mode):
        row = pairs[mode]
        return (row["mean_psnr_gain_db"] >= MIN_GAIN_DB and row["mean_ssim_gain"] >= 0
                and row["psnr_improved_count"] > len(base["rows"]) / 2)

    selected = max((mode for mode in modes if eligible(mode)), key=lambda mode: pairs[mode]["mean_psnr_gain_db"],
                   default=None) if valid else modes[0]
    return {"split": split, "identity": identity, "dataset_manifest_sha256": base["dataset_manifest_sha256"],
            "min_gain_db": MIN_GAIN_DB, "accepted": selected is not None and eligible(selected),
            "selected": selected, "modes": pairs}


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
