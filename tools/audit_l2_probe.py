"""Check the RGB L1 and MSE probe's paired samples, checkpoints and eight-image results."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, median

from tools.audit_learning_rate import validate_evaluation
from tools.cloud_guard import ROOT, require_cloud_workspace
from tools.experiment import read_json, write_json

LOSSES = {"l1": "loss_l1", "mse": "loss_mse"}


def segment(run, group, start, end):
    directory = run / group / f"step{end}"
    report = read_json(directory / "report.json")
    logs = [json.loads(line) for line in (directory / "train.jsonl").read_text(encoding="utf-8").splitlines()]
    if (report["initial_step"] != start or report["saved_checkpoint"]["completed_steps"] != end
            or report["ema"]["step"] != end or report["parameter_elements"] != 27580719
            or report["saved_checkpoint"]["state_tensors"] != 3667 or len(report["train_ids"]) != 800
            or [row["step"] for row in logs] != list(range(start + 1, end + 1))):
        raise ValueError(f"Incomplete full-model training segment: {directory}")
    for row in logs:
        step = row["step"]
        if (not row["all_gradients_finite"] or row["gradient_tensors"] != 916
                or not math.isfinite(row[LOSSES[group]]) or row["changed_parameter_tensors"] < 1
                or not math.isclose(row["learning_rate"], 3e-6, rel_tol=1e-6)
                or len(row["sample_sha256"]) != 4 or
                [p["global_sample"] for p in row["samples"]] != list(range(4 * (step - 1), 4 * step))):
            raise ValueError(f"Invalid update or samples: {directory}, step {step}")
    return report, logs


def pair(run, start, end):
    control, mse = (segment(run, group, start, end) for group in LOSSES)
    l1_report, l1_logs = control
    mse_report, mse_logs = mse
    common = {**l1_report["plan"], "training": {**l1_report["plan"]["training"], "pixel_loss": "mse"}}
    if (l1_report["plan"]["training"]["pixel_loss"] != "l1" or common != mse_report["plan"]
            or l1_report["identity"] != mse_report["identity"]
            or l1_report["environment"] != mse_report["environment"]):
        raise ValueError("Both arms must use the same plan and provenance, apart from pixel loss")
    if any(a[key] != b[key] for a, b in zip(l1_logs, mse_logs, strict=True)
           for key in ("batch_sha256", "sample_sha256", "samples")):
        raise ValueError(f"Pairing failed for the updates after step {start}")
    return dict(zip(LOSSES, (control, mse), strict=True))


def timings(group):
    report, rows = group
    return {
        "warm_wall_median_seconds": median(row["step_wall_seconds"] for row in rows[2:]),
        "warm_wall_mean_seconds": mean(row["step_wall_seconds"] for row in rows[2:]),
        "training_wall_seconds": report["training_wall_seconds"],
        "training_allocator_peak_bytes": report["training_allocator_peak_bytes"],
        "save_and_export_seconds": report["save_seconds"] + report["ema_export_seconds"],
        "restore_seconds": report["restore_seconds"],
    }


def scores(candidate, reference):
    psnr = [row["delta_psnr"] for row in candidate]
    return {
        "mean_delta_psnr": mean(psnr), "median_delta_psnr": median(psnr),
        "mean_delta_psnr_without_best_image": (sum(psnr) - max(psnr)) / (len(psnr) - 1),
        "mean_delta_psnr_without_0892": mean(row["delta_psnr"] for row in candidate if row["id"] != "0892"),
        "better_psnr_images": sum(value > 0 for value in psnr),
        "mean_delta_ssim": mean(row["delta_ssim"] for row in candidate), "reference": reference,
    }


def audit(run, pilot_only):
    pilot = pair(run, 0, 8)
    result = {"pilot": {group: timings(data) for group, data in pilot.items()}}
    if pilot_only:
        write_json(run / "pilot-audit.json", result)
        return
    resumed = pair(run, 8, 500)
    official = read_json(run / "official/report.json")
    historical = ROOT / "docs/verification/stage5/21-full-finetune-learning-rate/comparison.csv"
    with historical.open(encoding="utf-8", newline="") as stream:
        historical_official = {row["id"]: (float(row["reference_psnr"]), float(row["reference_ssim"]))
                               for row in csv.DictReader(stream) if row["reference"] == "official"}
    validate_evaluation(official, official, "official")
    if (official["self_ensemble"]["mode"] != "single" or official["environment"]["conv_backend"] != "matmul_chunked"
            or official["protocol"] != {"channel": "BT.601 Y", "crop_border_hr": 4}
            or {row["id"] for row in official["rows"]} != historical_official.keys()
            or any(abs(row[key] - expected) > 1e-8 for row in official["rows"]
                   for key, expected in zip(("psnr", "ssim"), historical_official[row["id"]], strict=True))):
        raise ValueError("Static official weights must reproduce the historical eight-image scores")
    evaluations = {"official": official}
    for group, (report, _) in resumed.items():
        early = pilot[group][0]
        restored = report["resume"]
        identity = report["identity"]
        if (restored["state_tensors_exactly_restored"] != 3667 or restored["completed_steps"] != 8
                or restored["checkpoint_sha256"] != early["saved_checkpoint"]["checkpoint_sha256"]
                or early["next_batch_sha256"] != report["initial_batch_sha256"]
                or early["identity"] != identity or identity["pretrained_sha256"] != official["checkpoint"]["checkpoint_sha256"]
                or identity["dataset_manifest_sha256"] != official["dataset_manifest_sha256"]):
            raise ValueError(f"Training provenance or full-state resume failed: {group}")
        for kind, key in (("ema", "ema"), ("live", "saved_checkpoint")):
            label = f"{group}_{kind}"
            evaluation = read_json(run / group / f"step500-{kind}/report.json")
            validate_evaluation(evaluation, official, label)
            checkpoint = evaluation["checkpoint"]
            if (checkpoint["step"] != 500 or checkpoint["identity"] != identity
                    or checkpoint["checkpoint_sha256"] != report[key]["checkpoint_sha256"]):
                raise ValueError(f"Evidence refers to the wrong model: {label}")
            evaluations[label] = evaluation

    comparisons, rows = {}, []
    for kind in ("ema", "live"):
        for candidate, reference in ((f"mse_{kind}", f"l1_{kind}"), (f"mse_{kind}", "official"), (f"l1_{kind}", "official")):
            comparison = [
                {"candidate": candidate, "reference": reference, "id": sr["id"],
                 "candidate_psnr": sr["psnr"], "reference_psnr": base["psnr"],
                 "candidate_ssim": sr["ssim"], "reference_ssim": base["ssim"],
                 "delta_psnr": sr["psnr"] - base["psnr"], "delta_ssim": sr["ssim"] - base["ssim"]}
                for sr, base in zip(evaluations[candidate]["rows"], evaluations[reference]["rows"], strict=True)
            ]
            rows.extend(comparison)
            comparisons[f"{candidate}_minus_{reference}"] = scores(comparison, reference)
    versus_l1 = comparisons["mse_ema_minus_l1_ema"]
    versus_official = comparisons["mse_ema_minus_official"]
    result.update({
        "paired_batches": 500, "paired_samples": 2000, "validation_images": 8,
        "environment": official["environment"], "input_identity": resumed["l1"][0]["identity"],
        "training_plans": {group: data[0]["plan"] for group, data in resumed.items()},
        "step_500": {group: timings(data) for group, data in resumed.items()},
        "checkpoints": {label: report["checkpoint"]["checkpoint_sha256"] for label, report in evaluations.items()},
        "averages": {label: evaluation["average"] for label, evaluation in evaluations.items()},
        "primary_comparison": "mse_ema_minus_l1_ema", "comparisons": comparisons,
        "positive_signal": (versus_l1["mean_delta_psnr"] >= 0.005 and versus_official["mean_delta_psnr"] >= 0.005
                            and versus_l1["better_psnr_images"] >= 6 and versus_official["better_psnr_images"] >= 6
                            and versus_l1["mean_delta_psnr_without_best_image"] > 0
                            and versus_official["mean_delta_psnr_without_best_image"] > 0),
    })
    with (run / "comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(run / "comparison.json", result)


def main():
    require_cloud_workspace()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    if not args.run.resolve().is_relative_to(Path("/home/ma-user/work")):
        raise ValueError("The probe reports must be in the persistent work volume")
    audit(args.run, args.pilot)


if __name__ == "__main__":
    main()
