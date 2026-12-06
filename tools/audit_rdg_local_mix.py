"""Audit the paired round 22 controls and the effect of disabling each residual."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics

from tools.cloud_guard import require_cloud_workspace
from tools.experiment import read_json, write_json


GROUPS = {"baseline": "none", "channel": "channel", "spatial": "spatial"}


def audit_parity(root):
    reports = {name: read_json(root / f"{name}.json") for name in GROUPS}
    baseline = reports["baseline"]
    for name, mode in GROUPS.items():
        report = reports[name]
        added = int(name != "baseline")
        if (report["mode"] != mode or report["official_sha256"] != baseline["official_sha256"]
                or report["environment"] != baseline["environment"] or report["outputs"] != baseline["outputs"]
                or len(report["outputs"]) != 2 or report["parameter_elements"] != 27580719 + added * 256
                or report["parameter_tensors"] != 916 + added):
            raise ValueError(f"Zero-step model or input mismatch: {name}")
        if added and (report["components"] != {"max_abs_error": 0.0, "weight_elements": 256}
                      or not math.isfinite(report["gradient_max_abs"]) or report["gradient_max_abs"] <= 0):
            raise ValueError(f"Invalid component or gradient evidence: {name}")
    write_json(root / "parity.json", reports)


def audit_training(root, steps, train_count):
    parity = read_json(root.parent / "parity/parity.json")
    reports = {}
    batch_reference = plan_reference = identity_reference = None
    for name, mode in GROUPS.items():
        directory = root / name / "train"
        report = read_json(directory / "report.json")
        plan = dict(report["plan"])
        identity = report["identity"]
        provenance = {k: identity[k] for k in ("source_sha256", "pretrained_sha256", "dataset_manifest_sha256")}
        if (plan.pop("rdg_local_mix", "none") != mode or report["initial_step"] != 0
                or plan["training"]["batch_size"] != 4 or plan["training"]["learning_rate"] != 3e-6
                or len(report["train_ids"]) != train_count or report["parameter_elements"] != parity[name]["parameter_elements"]
                or report["ema"]["step"] != steps or provenance["pretrained_sha256"] != parity[name]["official_sha256"]
                or plan_reference is not None and plan_reference != plan
                or identity_reference is not None and identity_reference != provenance):
            raise ValueError(f"Invalid training report: {name}")
        batches = []
        with (directory / "train.jsonl").open(encoding="utf-8") as stream:
            for step, raw in enumerate(stream, 1):
                row = json.loads(raw)
                if (row["step"] != step or not row["all_gradients_finite"] or len(row["sample_sha256"]) != 4
                        or row["gradient_tensors"] != parity[name]["parameter_tensors"]):
                    raise ValueError(f"Invalid gradient or crop record: {name} {step}")
                batches.append((row["batch_sha256"], row["sample_sha256"]))
        if len(batches) != steps or batch_reference is not None and batches != batch_reference:
            raise ValueError(f"Different update counts or crop ordering: {name}")
        plan_reference, identity_reference, batch_reference = plan, provenance, batches
        reports[name] = report
    evidence = {"steps": steps, "matched_batches": steps, "matched_crops": steps * 4,
                "training_images": train_count, "dataset_manifest_sha256": provenance["dataset_manifest_sha256"],
                "official_sha256": provenance["pretrained_sha256"],
                "crop_sequence_sha256": hashlib.sha256(json.dumps(batches).encode("utf-8")).hexdigest(),
                "groups": {name: {"ema_sha256": report["ema"]["checkpoint_sha256"],
                                  "training_wall_seconds": report["training_wall_seconds"],
                                  "warm_update_median_seconds": report["warm_update_median_seconds"],
                                  "training_allocator_peak_bytes": report["training_allocator_peak_bytes"]}
                           for name, report in reports.items()}}
    write_json(root / "training-audit.json", evidence)
    return reports


def evaluate_report(path, official):
    report = read_json(path)
    fields = ("split", "scope", "protocol", "self_ensemble", "padding", "quantization", "dataset_manifest_sha256",
              "environment", "source_sha256", "evaluation_order")
    if not report["complete"] or len(report["rows"]) != 8 or any(report[k] != official[k] for k in fields):
        raise ValueError(f"Different evaluation setup: {path}")
    return report


def summarize(rows, candidate, reference):
    psnr = [row[f"{candidate}_psnr"] - row[f"{reference}_psnr"] for row in rows]
    return {"mean_psnr": statistics.mean(psnr), "median_psnr": statistics.median(psnr),
            "improved_images": sum(value > 0 for value in psnr),
            "mean_ssim": statistics.mean(row[f"{candidate}_ssim"] - row[f"{reference}_ssim"] for row in rows),
            "leave_one_out_mean_psnr": {row["id"]: statistics.mean(psnr[:i] + psnr[i + 1:])
                                        for i, row in enumerate(rows)}}


def audit_formal(root, training):
    official = read_json(root / "official/report.json")
    reports = {"official": evaluate_report(root / "official/report.json", official)}
    for name, train in training.items():
        identity = train["identity"]
        if (identity["pretrained_sha256"] != official["checkpoint"]["checkpoint_sha256"]
                or identity["dataset_manifest_sha256"] != official["dataset_manifest_sha256"]
                or identity["source_sha256"] != official["source_sha256"]):
            raise ValueError(f"Training and official evaluation provenance mismatch: {name}")
        for kind in (("ema", "live") if name == "baseline" else ("ema", "live", "disabled")):
            report = evaluate_report(root / name / kind / "report.json", official)
            checkpoint = report["checkpoint"]
            expected = train["saved_checkpoint"] if kind == "live" else train["ema"]
            branch = "model" if kind == "live" else "params_ema"
            if (checkpoint["checkpoint_sha256"] != expected["checkpoint_sha256"] or checkpoint["step"] != 256
                    or checkpoint["branch"] != branch or checkpoint["config"] != identity["model_config"]):
                raise ValueError(f"Wrong evaluated checkpoint: {name} {kind}")
            if name != "baseline":
                diagnostic = {"mode": name, "disabled": kind == "disabled", "measure": kind != "disabled"}
                if report.get("rdg_local_mix") != diagnostic:
                    raise ValueError(f"Wrong intervention: {name} {kind}")
            reports[f"{name}_{kind}"] = report
    rows = []
    for images in zip(*(item["rows"] for item in reports.values()), strict=True):
        anchor = images[0]
        if any(any(image[key] != anchor[key] for key in ("id", "lr_sha256", "hr_sha256", "lr_shape", "bottom_hr", "right_hr"))
               for image in images):
            raise ValueError("Validation input mismatch")
        row = {"id": anchor["id"]}
        for name, image in zip(reports, images, strict=True):
            for key in ("psnr", "ssim", "rdg_mix_relative_rms", "prediction_sha256"):
                if key in image:
                    row[f"{name}_{key}"] = image[key]
            if name.startswith(("channel_", "spatial_")) and not name.endswith("disabled"):
                ratio = image["rdg_mix_relative_rms"]
                if not isinstance(ratio, (int, float)) or not math.isfinite(ratio) or ratio < 0:
                    raise ValueError(f"Invalid feature ratio: {name}")
        rows.append(row)
    pairs = [(f"spatial_{kind}", target) for kind in ("ema", "live")
             for target in ("official", f"baseline_{kind}", f"channel_{kind}")]
    pairs.extend((f"{name}_ema", f"{name}_disabled") for name in ("channel", "spatial"))
    comparisons = {f"{candidate}_minus_{reference}": summarize(rows, candidate, reference)
                   for candidate, reference in pairs}
    gate = [comparisons[f"spatial_ema_minus_{reference}"] for reference in ("baseline_ema", "channel_ema")]
    intervention = {name: {
        "changed_quantized_images": sum(row[f"{name}_ema_prediction_sha256"] != row[f"{name}_disabled_prediction_sha256"]
                                        for row in rows),
        "mean_ema_relative_rms": statistics.mean(row[f"{name}_ema_rdg_mix_relative_rms"] for row in rows),
        "mean_live_relative_rms": statistics.mean(row[f"{name}_live_rdg_mix_relative_rms"] for row in rows),
    } for name in ("channel", "spatial")}
    with (root / "comparison.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    write_json(root / "comparison.json", {"validation_images": len(rows),
               "averages": {name: report["average"] for name, report in reports.items()},
               "comparisons": comparisons, "intervention": intervention,
               "passed_screen": all(item["mean_psnr"] > 0 and item["improved_images"] >= 5 for item in gate)})


def main():
    require_cloud_workspace()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("parity", "pilot", "formal"))
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.phase == "parity":
        audit_parity(args.directory)
    elif args.phase == "pilot":
        audit_training(args.directory, 2, 32)
    else:
        audit_formal(args.directory, audit_training(args.directory, 256, 800))


if __name__ == "__main__":
    main()
