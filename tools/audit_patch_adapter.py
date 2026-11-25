"""Verify paired adapter runs and gate Set14 evaluation on DIV2K evidence."""

import argparse
import json
import math
from pathlib import Path
import statistics

from tools.cloud_guard import ROOT, require_cloud_workspace
from tools.experiment import WORK, read_json, write_json
from tools.train_patch_adapter import PLAN, VARIANTS


def audit_training(run):
    from drct_ms.checkpoint import sha256

    report = read_json(run / "training/report.json")
    plan = read_json(PLAN)
    with (run / "training/train.jsonl").open(encoding="utf-8") as stream:
        batches = [json.loads(line) for line in stream]
    total = plan["total_steps"]
    artifacts = report["artifacts"]
    local, global_ = (artifacts[mode] for mode in VARIANTS)
    shared = ("base_sha256", "dataset_manifest_sha256", "conv_backend", "adapter", "initialization_sha256",
              "plan_sha256", "source_sha256", "parameter_elements")
    if (report["plan"] != plan or not report["frozen_backbone_unchanged"]
            or not all(report["initial_output_bitwise_equal"].values())
            or any(local[key] != global_[key] for key in shared)
            or local["plan_sha256"] != sha256(PLAN)
            or [row["step"] for row in batches] != list(range(1, total + 1))
            or {sample["id"] for row in batches for sample in row["samples"]} != set(report["train_ids"])):
        raise ValueError("Frozen backbone, identical initialization or fixed training budget was not established")
    for mode, artifact in artifacts.items():
        path = run / f"training/{mode}_ema.ckpt"
        if (artifact != read_json(path.with_suffix(".json")) or artifact["checkpoint_sha256"] != sha256(path)
                or artifact["completed_steps"] != total or artifact["attention"] != mode):
            raise ValueError(f"Invalid optimizer or EMA lineage for {mode}")
        for row in batches:
            stats = row["variants"][mode]
            if (stats["step"] != row["step"] or not stats["all_gradients_finite"]
                    or not stats["changed_parameter_tensors"] or not math.isfinite(stats["loss_l1"])):
                raise ValueError(f"Invalid update in paired training for {mode}")
    return report


def audit(run, split):
    training = audit_training(run)
    valid = split == "div2k-valid"
    modes = ("official", *VARIANTS) if valid else ("official", "global")
    reports = {mode: read_json(run / f"{split}_{mode}/report.json") for mode in modes}
    baseline = reports["official"]
    expected = read_json(ROOT / ("docs/verification/experiment_baseline/acceptance.json" if valid else
                                 "docs/verification/stage3/evaluation_parity.json"))
    identity = {"base_sha256": baseline["checkpoint"]["checkpoint_sha256"],
                "global_adapter_sha256": training["artifacts"]["global"]["checkpoint_sha256"],
                "source_sha256": baseline["source_sha256"], "environment": baseline["environment"]}
    if (baseline["split"] != split or baseline["scope"] != "full-image" or "patch_adapter" in baseline
            or baseline["dataset_manifest_sha256"] != expected["dataset_manifest_sha256"]
            or baseline["protocol"] != {"channel": "BT.601 Y", "crop_border_hr": 4}
            or len(baseline["rows"]) != (8 if valid else 14)):
        raise ValueError("Evaluation does not use the frozen per-image benchmark protocol")
    if not valid:
        gate = read_json(run / "div2k-valid_acceptance.json")
        if not gate["passed"] or gate["identity"] != identity:
            raise ValueError("The evaluated Set14 candidate must match the one frozen on DIV2K")
    keys = ("split", "scope", "protocol", "quantization", "padding", "dataset_manifest_sha256",
            "checkpoint", "environment", "source_sha256", "evaluation_order", "inference_timing_scope")
    summary = {}
    for mode, report in reports.items():
        if (not report["complete"] or report["self_ensemble"]["mode"] != "single"
                or any(report[key] != baseline[key] for key in keys)
                or not 0 < report["allocator_peak_bytes"] <= report["pool_peak_reserved_bytes"]):
            raise ValueError(f"Incompatible evaluation report for {mode}")
        if mode != "official":
            artifact = training["artifacts"][mode]
            if (report["patch_adapter"] != artifact or artifact["base_sha256"] != identity["base_sha256"]
                    or artifact["source_sha256"] != report["source_sha256"]):
                raise ValueError(f"Training and evaluation sources or weights differ for {mode}")
        rows = []
        for reference, candidate in zip(baseline["rows"], report["rows"], strict=True):
            if (any(reference[key] != candidate[key] for key in
                    ("id", "lr_shape", "bottom_hr", "right_hr", "lr_sha256", "hr_sha256"))
                    or not all(math.isfinite(candidate[key]) for key in ("psnr", "ssim", "inference_seconds"))):
                raise ValueError("Compared rows do not have the same finite, full-image inputs")
            rows.append({"id": candidate["id"], "delta_psnr": candidate["psnr"] - reference["psnr"],
                         "delta_ssim": candidate["ssim"] - reference["ssim"]})
        summary[mode] = {
            "average": report["average"],
            "mean_psnr_gain_db": statistics.mean(row["delta_psnr"] for row in rows),
            "mean_ssim_gain": statistics.mean(row["delta_ssim"] for row in rows),
            "psnr_improved_count": sum(row["delta_psnr"] > 0 for row in rows),
            "inference_total_seconds": sum(row["inference_seconds"] for row in report["rows"]),
            "allocator_peak_bytes": report["allocator_peak_bytes"],
            "pool_peak_reserved_bytes": report["pool_peak_reserved_bytes"],
            "per_image_deltas": rows,
        }
    global_ = summary["global"]
    thresholds = training["plan"]["acceptance"]
    checks = {
        "global_psnr_gain_vs_official": global_["mean_psnr_gain_db"] >= thresholds["min_psnr_gain_vs_official_db"],
        "global_mean_ssim_nondecreasing": global_["mean_ssim_gain"] >= 0,
        "global_improves_majority": global_["psnr_improved_count"] > len(baseline["rows"]) / 2,
    }
    if valid:
        vs_local = global_["mean_psnr_gain_db"] - summary["local"]["mean_psnr_gain_db"]
        checks["global_psnr_gain_vs_local"] = vs_local >= thresholds["min_psnr_gain_vs_local_db"]
    return {"split": split, "passed": all(checks.values()), "checks": checks, "thresholds": thresholds,
            "identity": identity, "dataset_manifest_sha256": baseline["dataset_manifest_sha256"], "modes": summary}


def main():
    require_cloud_workspace()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--split", choices=("div2k-valid", "set14"), required=True)
    args = parser.parse_args()
    run = args.run_dir.resolve()
    if not run.is_relative_to(WORK):
        raise ValueError("Use cloud run artifacts under the persistent work volume")
    summary = audit(run, args.split)
    write_json(run / f"{args.split}_acceptance.json", summary)
    if not summary["passed"]:
        raise SystemExit(3)


if __name__ == "__main__":
    main()
