"""Audit the paired Stage5 learning-rate run and report the fixed DIV2K comparisons."""

import argparse
import csv
import json
from pathlib import Path
import statistics

from tools.cloud_guard import require_cloud_workspace
from tools.experiment import read_json, write_json

GROUPS = {"control": 1e-5, "lower": 3e-6}
STEPS = (256, 1000)


def segment(run, group, step):
    directory = run / group / f"step{step}"
    report = read_json(directory / "report.json")
    with (directory / "train.jsonl").open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    start = 0 if step == 256 else 256
    if (report["initial_step"] != start or report["ema"]["step"] != step
            or report["parameter_elements"] != 27580719
            or [row["step"] for row in rows] != list(range(start + 1, step + 1))):
        raise ValueError(f"Training segment is incomplete: {directory}")
    for row in rows:
        if (not row["all_gradients_finite"] or row["gradient_tensors"] != 916
                or len(row["sample_sha256"]) != 4):
            raise ValueError(f"Failed gradient or sample checks: {directory}, step {row['step']}")
    return report, [(row["batch_sha256"], row["sample_sha256"]) for row in rows]


def validate_evaluation(report, official, label):
    fields = ("protocol", "padding", "quantization", "self_ensemble", "dataset_manifest_sha256")
    if (not report["complete"] or len(report["rows"]) != 8
            or any(report[key] != official[key] for key in fields)
            or report["source_sha256"] != official["source_sha256"]
            or report["environment"] != official["environment"]):
        raise ValueError(f"Evaluation conditions differ: {label}")
    original = [(row["id"], row["lr_sha256"], row["hr_sha256"]) for row in official["rows"]]
    used = [(row["id"], row["lr_sha256"], row["hr_sha256"]) for row in report["rows"]]
    if original != used:
        raise ValueError(f"Evaluation images differ: {label}")


def audit(run):
    trained = {group: {step: segment(run, group, step) for step in STEPS} for group in GROUPS}
    official = read_json(run / "official/report.json")
    validate_evaluation(official, official, "official")
    if (official["self_ensemble"]["mode"] != "single"
            or official["environment"]["conv_backend"] != "matmul_chunked"):
        raise ValueError("Expected the predeclared single-forward evaluation")
    for step in STEPS:
        control, control_batches = trained["control"][step]
        lower, lower_batches = trained["lower"][step]
        if (control_batches != lower_batches or control["identity"] != lower["identity"]
                or control["train_ids"] != lower["train_ids"] or len(control["train_ids"]) != 800):
            raise ValueError(f"Training data or model provenance differs at step {step}")
        common = {**control["plan"], "training": {**control["plan"]["training"], "learning_rate": GROUPS["lower"]}}
        if (control["plan"]["training"]["learning_rate"] != GROUPS["control"] or common != lower["plan"]
                or official["checkpoint"]["checkpoint_sha256"] != control["identity"]["pretrained_sha256"]
                or official["dataset_manifest_sha256"] != control["identity"]["dataset_manifest_sha256"]):
            raise ValueError(f"Learning rate is not the only planned change at step {step}")
    for group in GROUPS:
        early = trained[group][256][0]
        final = trained[group][1000][0]
        if (early["saved_checkpoint"]["checkpoint_sha256"] != final["resume"]["checkpoint_sha256"]
                or early["next_batch_sha256"] != final["initial_batch_sha256"]):
            raise ValueError(f"Resume state or next batch differs for {group}")

    evaluations = {"official": official}
    comparisons = []
    for step in STEPS:
        for kind in ("ema", "live"):
            suffix = f"{step}_{kind}"
            for group in GROUPS:
                label = f"{group}_{suffix}"
                report = read_json(run / group / f"step{step}-{kind}" / "report.json")
                validate_evaluation(report, official, label)
                checkpoint = report["checkpoint"]
                training = trained[group][step][0]
                expected = training["ema" if kind == "ema" else "saved_checkpoint"]["checkpoint_sha256"]
                branch = "params_ema" if kind == "ema" else "model"
                if (checkpoint["step"] != step or checkpoint["branch"] != branch
                        or checkpoint["checkpoint_sha256"] != expected):
                    raise ValueError(f"Evaluated the wrong checkpoint: {label}")
                evaluations[label] = report
            comparisons.extend(
                ((f"lower_{suffix}", f"control_{suffix}"),
                 (f"lower_{suffix}", "official"), (f"control_{suffix}", "official"))
            )

    rows = []
    for label, reference in comparisons:
        for output, baseline in zip(evaluations[label]["rows"], evaluations[reference]["rows"], strict=True):
            rows.append({
                "candidate": label, "reference": reference, "id": output["id"],
                "candidate_psnr": output["psnr"], "reference_psnr": baseline["psnr"],
                "candidate_ssim": output["ssim"], "reference_ssim": baseline["ssim"],
                "delta_psnr": output["psnr"] - baseline["psnr"], "delta_ssim": output["ssim"] - baseline["ssim"],
            })
    with (run / "comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    summaries = {}
    for label, reference in comparisons:
        selected = [row for row in rows if row["candidate"] == label and row["reference"] == reference]
        differences = [row["delta_psnr"] for row in selected]
        summaries[f"{label}_minus_{reference}"] = {
            "mean_psnr": statistics.mean(differences), "median_psnr": statistics.median(differences),
            "improved_psnr_images": sum(value > 0 for value in differences),
            "mean_ssim": statistics.mean(row["delta_ssim"] for row in selected),
        }
    write_json(run / "comparison.json", {
        "paired_batches": 1000, "paired_samples": 4000, "validation_images": 8,
        "primary_comparison": "lower_1000_ema_minus_control_1000_ema",
        "averages": {label: report["average"] for label, report in evaluations.items()},
        "comparisons": summaries,
    })


def main():
    require_cloud_workspace()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    audit(parser.parse_args().run)


if __name__ == "__main__":
    main()
