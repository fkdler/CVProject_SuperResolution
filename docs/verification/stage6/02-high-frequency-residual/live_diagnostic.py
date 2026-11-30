"""Compare live step-256 weights using the same full-image evaluation path as EMA."""

import argparse
import csv
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from tools.cloud_guard import ROOT, require_cloud_workspace
from tools import experiment


def evaluate_live(run, dataset, output, group):
    from drct_ms.evaluation import file_sha256

    training = run / group / "train"
    training_report = experiment.read_json(training / "report.json")
    checkpoint = training / "step_000256.ckpt"
    state_info = experiment.read_json(checkpoint.with_suffix(".json"))
    if (state_info["completed_steps"] != 256 or state_info["checkpoint_sha256"] != file_sha256(checkpoint)
            or state_info["checkpoint_sha256"] != training_report["ema"]["training_checkpoint_sha256"]
            or state_info["identity"] != training_report["identity"]
            or state_info["identity"]["dataset_manifest_sha256"] != file_sha256(dataset / "manifest.json")):
        raise ValueError(f"Live checkpoint provenance mismatch: {group}")

    original_loader = experiment.load_model

    def load_live(*args, **kwargs):
        ms, model, ema_info = original_loader(*args, **kwargs)
        state = ms.load_checkpoint(str(checkpoint))
        model_state = {key.removeprefix("model."): value for key, value in state.items() if key.startswith("model.")}
        target = model.parameters_dict()
        if ema_info["step"] != 256 or state_info["identity"]["model_config"] != ema_info["config"]:
            raise ValueError("EMA, model configuration and live state must describe the same step")
        if model_state.keys() != target.keys():
            raise ValueError("Live parameter names do not match the model")
        for name, parameter in target.items():
            value = model_state[name]
            if value.dtype != parameter.dtype or value.shape != parameter.shape:
                raise ValueError(f"Live parameter shape or dtype mismatch: {name}")
        missing, extra = ms.load_param_into_net(model, model_state, strict_load=True)
        if missing or extra:
            raise ValueError(f"Incomplete live load: {missing}, {extra}")
        info = {
            **ema_info, "kind": "training_live_diagnostic", "branch": "model",
            "checkpoint_sha256": state_info["checkpoint_sha256"],
            "paired_ema_sha256": ema_info["checkpoint_sha256"], "parameter_tensors": len(target),
        }
        return ms, model, info

    args = SimpleNamespace(plan=ROOT / f"configs/stage6_02_{group}.json", dataset=dataset, split="div2k-valid",
                           checkpoint=training / "ema.ckpt", conv_backend="matmul_chunked", self_ensemble="single",
                           bicubic_projection=None, patch_adapter=None, feature_adapter=None, readout=None,
                           output=output / group)
    with patch.object(experiment, "load_model", load_live):
        experiment.evaluate(args)


def compare(run, output):
    names = ("baseline_ema", "highpass_ema", "baseline_live", "highpass_live")
    paths = (run / "baseline/validation", run / "highpass/validation", output / "baseline", output / "highpass")
    reports = {name: experiment.read_json(path / "report.json") for name, path in zip(names, paths, strict=True)}
    anchor = reports["baseline_ema"]
    fields = ("protocol", "self_ensemble", "padding", "quantization", "dataset_manifest_sha256", "source_sha256")
    for name, report in reports.items():
        if not report["complete"] or len(report["rows"]) != 8 or any(report[key] != anchor[key] for key in fields):
            raise ValueError(f"Diagnostic used different evaluation conditions: {name}")
    rows = []
    for samples in zip(*(item["rows"] for item in reports.values()), strict=True):
        first = samples[0]
        if any(any(row[key] != first[key] for key in ("id", "lr_sha256", "hr_sha256")) for row in samples):
            raise ValueError("Diagnostic validation inputs differ")
        row = {"id": first["id"], **{name: sample["psnr"] for name, sample in zip(names, samples, strict=True)}}
        row["highpass_minus_baseline_ema"] = row["highpass_ema"] - row["baseline_ema"]
        row["highpass_minus_baseline_live"] = row["highpass_live"] - row["baseline_live"]
        rows.append(row)
    with (output / "comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    averages = {name: report["average"] for name, report in reports.items()}
    report = {
        "averages": averages,
        "highpass_minus_baseline_ema_psnr": averages["highpass_ema"]["psnr"] - averages["baseline_ema"]["psnr"],
        "highpass_minus_baseline_live_psnr": averages["highpass_live"]["psnr"] - averages["baseline_live"]["psnr"],
        "highpass_live_improved_images": sum(row["highpass_minus_baseline_live"] > 0 for row in rows),
    }
    experiment.write_json(output / "comparison.json", report)


def main():
    require_cloud_workspace()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=("baseline", "highpass", "compare"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.group == "compare":
        compare(args.run, args.output)
    else:
        evaluate_live(args.run, args.dataset, args.output, args.group)


if __name__ == "__main__":
    main()
