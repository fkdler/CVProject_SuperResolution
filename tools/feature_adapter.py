"""Train paired frozen-backbone adapters and audit their full-image comparisons."""

import argparse
import json
import math
from pathlib import Path
import statistics
import time

from tools.cloud_guard import ROOT, require_cloud_workspace
from tools.experiment import (DATASET, OFFICIAL, WORK, batch_hash, create_output, div2k_dataset, environment,
                              load_model, parameter_digest, read_json, source_hashes, write_json)

BACKEND = "matmul_chunked"


def train(args):
    import numpy as np

    plan = read_json(args.plan)
    config = plan["training"]
    settings = plan["feature_adapter"]
    control, candidate = plan["variants"]
    if config["mode"] != "pynative" or control == candidate or plan["total_steps"] < 1:
        raise ValueError("Use two variants and a bounded PYNATIVE training plan")
    dataset = div2k_dataset(args.dataset, plan)
    ms, backbone, info = load_model(args.pretrained, config["mode"], config["seed"], BACKEND)
    if info["kind"] != "official_conversion":
        raise ValueError("Initialize both variants from the audited official EMA")
    from drct_ms.checkpoint import load_checkpoint_strict, sha256
    from drct_ms.models.feature_adapter import build_feature_adapter
    from drct_ms.training import Trainer

    models = {variant: build_feature_adapter(settings, variant, backbone) for variant in (control, candidate)}
    shared = {key: p.asnumpy().copy() for key, p in models[control].parameters_dict().items()}
    other = models[candidate].parameters_dict()
    for key, initial in shared.items():
        other[key].set_data(ms.Tensor(initial, ms.float32))
        if not np.array_equal(other[key].asnumpy(), initial):
            raise AssertionError(f"Shared initialization failed for {key}")
    initial = {variant: {key: p.asnumpy().copy() for key, p in model.parameters_dict().items()}
               for variant, model in models.items()}
    common = {"kind": "feature_adapter_ema", "base_sha256": info["checkpoint_sha256"],
              "dataset_manifest_sha256": dataset.manifest_sha256, "conv_backend": BACKEND,
              "adapter": settings, "shared_initialization_sha256": parameter_digest(models[control]),
              "plan_sha256": sha256(args.plan), "source_sha256": source_hashes()}
    trainers = {variant: Trainer(model, config) for variant, model in models.items()}
    frozen_digest = parameter_digest(backbone)
    output = create_output(args.output)
    ms.runtime.synchronize()
    ms.runtime.reset_peak_memory_stats()
    started = time.perf_counter()
    identity_checks = {}
    with (output / "train.jsonl").open("w", encoding="utf-8") as log:
        for step in range(plan["total_steps"]):
            lr, hr, samples = dataset.batch(step, config)
            value = ms.Tensor(lr, ms.float32)
            base, features = models[control].backbone_features(backbone, value)
            if step == 0:
                expected = backbone(value).asnumpy()
                identity_checks["captured_backbone"] = bool(np.array_equal(base.asnumpy(), expected))
                for variant, model in models.items():
                    identity_checks[variant] = bool(np.array_equal((base + model(features)).asnumpy(), expected))
                if not all(identity_checks.values()):
                    raise AssertionError("Captured features and zero residuals must preserve the official output")
            # Train only the heads, using one frozen forward and the same L1 target for both.
            features_host = features.asnumpy()
            target = (ms.Tensor(hr, ms.float32) - base).asnumpy()
            row = {"step": step + 1, "samples": samples, "batch_sha256": batch_hash((lr, hr)),
                   "variants": {name: trainer.update(features_host, target) for name, trainer in trainers.items()}}
            log.write(json.dumps(row, allow_nan=False) + "\n")
            log.flush()
            if step == 0 or (step + 1) % len(dataset.train_ids) == 0:
                print(json.dumps(row, allow_nan=False), flush=True)

    elapsed = time.perf_counter() - started
    allocated = ms.runtime.max_memory_allocated()
    reserved = ms.runtime.max_memory_reserved()
    if parameter_digest(backbone) != frozen_digest:
        raise AssertionError("Frozen backbone parameters changed")
    artifacts, diagnostics, changed = {}, {}, {}
    for variant, trainer in trainers.items():
        changed[variant] = [key for key, p in models[variant].parameters_dict().items()
                            if not np.array_equal(p.asnumpy(), initial[variant][key])]
        if "to_pixels.weight" not in changed[variant]:
            raise AssertionError(f"The reconstruction readout did not learn in {variant}")
        path = output / f"{variant}_ema.ckpt"
        temporary = path.with_name(f"{variant}_partial.ckpt")
        ms.save_checkpoint([{"name": key, "data": value} for key, value in trainer.ema.items()], str(temporary))
        temporary.replace(path)
        reloaded = build_feature_adapter(settings, variant, backbone)
        reloaded.set_train(False)
        load_checkpoint_strict(reloaded, path)
        if any(not np.array_equal(p.asnumpy(), trainer.ema[key].asnumpy())
               for key, p in reloaded.parameters_dict().items()):
            raise AssertionError(f"The {variant} EMA reloaded with different values")
        if settings["kind"] == "rdg_history":
            _, weights = reloaded.project_and_score(features)
            weights = weights.asnumpy().reshape(-1, len(reloaded.rdg_layers)).astype(np.float64)
            diagnostics[variant] = {"depth_weight_mean": weights.mean(axis=0).tolist(),
                                    "depth_weight_spatial_std": weights.std(axis=0).tolist()}
        elif settings["kind"] == "pointwise_retrieval":
            _, _, height, width = features.shape
            _, keys = reloaded.encode_tokens(features)
            indices, weights, slots = reloaded.select_tokens(keys, 0, height * width, height, width)
            indices, weights, slots = indices.asnumpy(), weights.asnumpy(), slots.asnumpy()
            position = np.arange(height * width).reshape(1, -1, 1)
            distances = np.maximum(np.abs(indices // width - position // width),
                                   np.abs(indices % width - position % width))
            anchor_mass = (weights * (slots >= reloaded.neighbour_count)).sum(axis=-1)
            diagnostics[variant] = {"queries_using_anchor_fraction": float((anchor_mass > 0).mean()),
                                    "mean_anchor_attention_mass": float(anchor_mass.mean()),
                                    "weighted_mean_chebyshev_distance_lr": float((weights * distances).sum(axis=-1).mean()),
                                    "max_selected_distance_lr": int(distances[weights > 0].max())}
        artifact = {**common, "variant": variant, "completed_steps": trainer.step,
                    "checkpoint_sha256": sha256(path),
                    "parameter_elements": sum(p.size for p in reloaded.get_parameters())}
        write_json(path.with_suffix(".json"), artifact)
        artifacts[variant] = artifact
    if settings["kind"] == "rdg_history" and "depth_probe.weight" not in changed[candidate]:
        raise AssertionError("The dynamic depth probe did not learn")
    if settings["kind"] == "pointwise_retrieval":
        if any("descriptor.weight" not in changed[variant] for variant in models):
            raise AssertionError("Both retrieval descriptors must update")
        if artifacts[control]["parameter_elements"] != artifacts[candidate]["parameter_elements"]:
            raise AssertionError("The two retrieval heads must have the same parameter count")
    report = {"plan": plan, "environment": environment(ms, config["mode"], BACKEND), "artifacts": artifacts,
              "frozen_backbone_sha256": frozen_digest, "frozen_backbone_unchanged": True,
              "initial_output_bitwise_equal": identity_checks, "changed_parameter_names": changed,
              "ema_diagnostic_sample": samples, "ema_diagnostics": diagnostics,
              "trainer_sha256": sha256(Path(__file__)), "train_ids": dataset.train_ids,
              "training_wall_seconds": elapsed, "allocator_peak_bytes": allocated, "pool_peak_reserved_bytes": reserved}
    write_json(output / "report.json", report)


def audit_training(run, plan_path):
    from drct_ms.checkpoint import sha256

    plan = read_json(plan_path)
    training = run / "training"
    report = read_json(training / "report.json")
    with (training / "train.jsonl").open(encoding="utf-8") as stream:
        batches = [json.loads(line) for line in stream]
    variants = plan["variants"]
    steps = plan["total_steps"]
    artifacts = report["artifacts"]
    common = ("base_sha256", "dataset_manifest_sha256", "conv_backend", "adapter",
              "shared_initialization_sha256", "plan_sha256", "source_sha256")
    checks = report["initial_output_bitwise_equal"]
    if (report["plan"] != plan or report["trainer_sha256"] != sha256(Path(__file__))
            or not report["frozen_backbone_unchanged"]
            or set(checks) != {"captured_backbone", *variants} or not all(checks.values())
            or [row["step"] for row in batches] != list(range(1, steps + 1))
            or {sample["id"] for row in batches for sample in row["samples"]} != set(report["train_ids"])
            or any(artifacts[variants[0]][key] != artifacts[variants[1]][key] for key in common)):
        raise ValueError("Training did not establish the paired plan, samples or frozen backbone")

    for variant in variants:
        path = training / f"{variant}_ema.ckpt"
        artifact = artifacts[variant]
        if (artifact != read_json(path.with_suffix(".json")) or artifact["checkpoint_sha256"] != sha256(path)
                or artifact["completed_steps"] != steps or artifact["variant"] != variant
                or artifact["plan_sha256"] != sha256(plan_path)):
            raise ValueError(f"Invalid EMA lineage for {variant}")
        for row in batches:
            update = row["variants"][variant]
            if (update["step"] != row["step"] or not update["all_gradients_finite"]
                    or update["changed_parameter_tensors"] < 1 or not math.isfinite(update["loss_l1"])):
                raise ValueError(f"Invalid paired update in {variant}")
    return report


def summarize_comparison(baseline, report):
    checked_fields = ("split", "scope", "protocol", "quantization", "padding", "dataset_manifest_sha256",
                      "checkpoint", "environment", "source_sha256", "evaluation_order", "inference_timing_scope")
    if (not report["complete"] or report["self_ensemble"]["mode"] != "single"
            or any(key in report for key in ("patch_adapter", "readout_calibration", "bicubic_projection"))
            or any(report[key] != baseline[key] for key in checked_fields)
            or not 0 < report["allocator_peak_bytes"] <= report["pool_peak_reserved_bytes"]):
        raise ValueError("Incompatible single-view full-image evaluation")
    rows = []
    pair_fields = ("id", "lr_shape", "bottom_hr", "right_hr", "lr_sha256", "hr_sha256")
    for original, result in zip(baseline["rows"], report["rows"], strict=True):
        if (any(original[key] != result[key] for key in pair_fields)
                or not all(math.isfinite(result[key]) for key in ("psnr", "ssim", "inference_seconds"))):
            raise ValueError("Evaluation rows do not have the same finite, full-image inputs")
        rows.append({"id": original["id"], "delta_psnr": result["psnr"] - original["psnr"],
                     "delta_ssim": result["ssim"] - original["ssim"]})
    return {"average": report["average"], "per_image_deltas": rows,
            "mean_psnr_gain_db": statistics.mean(row["delta_psnr"] for row in rows),
            "mean_ssim_gain": statistics.mean(row["delta_ssim"] for row in rows),
            "psnr_improved_count": sum(row["delta_psnr"] > 0 for row in rows),
            "total_inference_seconds": sum(row["inference_seconds"] for row in report["rows"]),
            "allocator_peak_bytes": report["allocator_peak_bytes"], "pool_peak_reserved_bytes": report["pool_peak_reserved_bytes"]}


def audit(args):
    run = args.run_dir.resolve()
    if not run.is_relative_to(WORK):
        raise ValueError("Use cloud run artifacts under the persistent work volume")
    training = audit_training(run, args.plan)
    split = args.split
    is_validation = split == "div2k-valid"
    control, candidate = training["plan"]["variants"]
    artifacts = training["artifacts"]
    settings = training["plan"]["feature_adapter"]
    expected = read_json(ROOT / ("docs/verification/experiment_baseline/acceptance.json" if is_validation else
                                 "docs/verification/stage3/evaluation_parity.json"))
    baseline = read_json(run / f"{split}_official/report.json")
    identity = {"base_sha256": baseline["checkpoint"]["checkpoint_sha256"], "plan_sha256": artifacts[control]["plan_sha256"],
                "adapter_sha256": {name: item["checkpoint_sha256"] for name, item in artifacts.items()},
                "source_sha256": baseline["source_sha256"], "environment": baseline["environment"]}
    if (baseline["split"] != split or baseline["scope"] != "full-image" or "feature_adapter" in baseline
            or baseline["dataset_manifest_sha256"] != expected["dataset_manifest_sha256"]
            or baseline["protocol"] != {"channel": "BT.601 Y", "crop_border_hr": 4}
            or len(baseline["rows"]) != (8 if is_validation else 14)
            or baseline["environment"] != training["environment"]):
        raise ValueError("Evaluation differs from the frozen benchmark")
    variants = (control, candidate)
    if not is_validation:
        gate = read_json(run / "div2k-valid_acceptance.json")
        if gate["selected"] not in variants or gate["identity"] != identity:
            raise ValueError("Set14 must use the adapter frozen by DIV2K")
        variants = (gate["selected"],)

    summary = {"official": summarize_comparison(baseline, baseline)}
    for variant in variants:
        artifact = artifacts[variant]
        result = read_json(run / f"{split}_{variant}/report.json")
        if (result["feature_adapter"] != artifact or artifact["source_sha256"] != identity["source_sha256"]
                or artifact["base_sha256"] != identity["base_sha256"]
                or (is_validation and artifact["dataset_manifest_sha256"] != baseline["dataset_manifest_sha256"])):
            raise ValueError(f"Evaluation checkpoint, sources or data differ for {variant}")
        summary[variant] = summarize_comparison(baseline, result)

    thresholds = training["plan"]["acceptance"]
    checks = {}
    selected = variants[0]
    gain_over_control = None
    if is_validation:
        gain_over_control = summary[candidate]["mean_psnr_gain_db"] - summary[control]["mean_psnr_gain_db"]
        for variant in variants:
            result = summary[variant]
            checks[variant] = {
                "psnr_vs_official": result["mean_psnr_gain_db"] >= thresholds["min_psnr_gain_vs_official_db"],
                "ssim_non_decreasing": result["mean_ssim_gain"] >= 0,
                "improves_majority": result["psnr_improved_count"] > len(baseline["rows"]) / 2,
            }
        checks[candidate]["psnr_vs_control"] = gain_over_control >= thresholds["min_psnr_gain_vs_control_db"]
        selected = next((variant for variant in reversed(variants) if all(checks[variant].values())), None)
    report = {"split": split, "adapter": settings, "selected": selected, "checks": checks, "thresholds": thresholds,
              "candidate_gain_over_control_db": gain_over_control, "identity": identity, "variants": summary,
              "dataset_manifest_sha256": baseline["dataset_manifest_sha256"]}
    write_json(run / f"{split}_acceptance.json", report)
    print(selected or "")


def main():
    require_cloud_workspace()
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    fit = commands.add_parser("train")
    fit.add_argument("--dataset", type=Path, default=DATASET)
    fit.add_argument("--pretrained", type=Path, default=OFFICIAL)
    fit.add_argument("--output", type=Path, required=True)
    fit.set_defaults(run=train)
    summary = commands.add_parser("audit")
    summary.add_argument("run_dir", type=Path)
    summary.add_argument("--split", choices=("div2k-valid", "set14"), required=True)
    summary.set_defaults(run=audit)
    for command in (fit, summary):
        command.add_argument("--plan", type=Path, required=True)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
