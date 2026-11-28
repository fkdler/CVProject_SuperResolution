"""Fit a per-image two-to-four rotation rule on DIV2K and validate it on full images."""

import argparse
import csv
import json
import math
from pathlib import Path
import statistics
import time

from tools.cloud_guard import ROOT, require_cloud_workspace
from tools.experiment import (
    DATASET, OFFICIAL, PLAN, batch_hash, create_output, div2k_dataset, environment,
    evaluation_inputs, load_model, read_json, source_hashes, write_json,
)
from tools.study_d4_view_budget import BACKEND, CONTROLS, CROPS_PER_IMAGE

ROTATIONS = CONTROLS["rotations4"]
PREFIX = ROTATIONS[:2]
GROUPS = {
    "single": (0,),
    "opposite2": PREFIX,
    "counterclockwise2": (0, ROTATIONS[-1]),
    "opposite_plus_clockwise3": ROTATIONS[:3],
    "opposite_plus_counterclockwise3": (*PREFIX, ROTATIONS[-1]),
    "quarter_pair3": (0, *ROTATIONS[2:]),
    "rotations4": ROTATIONS,
}
MAX_FORWARD_MEAN = 3
MAX_PSNR_LOSS_DB = 0.005
MAX_SSIM_LOSS = 0.0001


def view_reader(ms, model, value, views):
    from drct_ms.self_ensemble import oriented_forward

    predicted = {}
    seconds = {}

    def get(index):
        if index not in predicted:
            started = time.perf_counter()
            predicted[index] = oriented_forward(model, value, views[index])
            ms.runtime.synchronize()
            seconds[index] = time.perf_counter() - started
        return predicted[index]

    return get, seconds


def average(get, indices):
    total = get(indices[0])
    if len(indices) == 1:
        return total
    for index in indices[1:]:
        total = total + get(index)
    return total / len(indices)


def luminance_mse(left, right, size):
    height, width = size
    delta = (left - right)[:, :, 4:4 * height - 4, 4:4 * width - 4]
    y = delta[:, 0] * 65.481 + delta[:, 1] * 128.553 + delta[:, 2] * 24.966
    return float((y * y).mean().asnumpy())


def uses_four(score, threshold):
    return score > threshold


def crop_summary(rows, threshold):
    by_id = {}
    forwards = []
    for row in rows:
        four = uses_four(row["disagreement_codes"], threshold)
        forwards.append(4 if four else 2)
        mse = {**row["mse"], "adaptive": row["mse"]["rotations4" if four else "opposite2"]}
        by_id.setdefault(row["id"], []).append(mse)
    per_image = []
    for image_id, crops in sorted(by_id.items()):
        if len(crops) != CROPS_PER_IMAGE:
            raise ValueError(f"Expected four crops for {image_id}")
        per_image.append({"id": image_id, **{
            name: 10 * math.log10(255**2 / statistics.mean(crop[name] for crop in crops))
            for name in crops[0]
        }})
    return {
        "mean_forward_count": statistics.mean(forwards),
        "mean_psnr_db": {name: statistics.mean(row[name] for row in per_image)
                         for name in (*GROUPS, "adaptive")},
        "per_image": per_image,
    }


def fit_threshold(ms, model, dataset, config, views):
    if len(dataset.train_ids) != 32 or config["lr_patch_size"] != 64 or config["batch_size"] != 1:
        raise ValueError("Expected the fixed DIV2K 32-image selection and one LR64 crop per batch")
    rows = []
    total_crops = len(dataset.train_ids) * CROPS_PER_IMAGE
    for step in range(total_crops):
        lr, hr, samples = dataset.batch(step, config)
        size = lr.shape[-2:]
        get, _ = view_reader(ms, model, ms.Tensor(lr, ms.float32), views)
        disagreement = math.sqrt(luminance_mse(get(PREFIX[0]), get(PREFIX[1]), size))
        target = ms.Tensor(hr, ms.float32)
        mse = {name: luminance_mse(average(get, indices), target, size)
               for name, indices in GROUPS.items()}
        rows.append({**samples[0], "batch_sha256": batch_hash((lr, hr)),
                     "disagreement_codes": disagreement, "mse": mse})
        if (step + 1) % 16 == 0:
            print(f"Measured {step + 1}/{total_crops} paired crops", flush=True)

    fit_ids, holdout_ids = dataset.train_ids[::2], dataset.train_ids[1::2]
    fit_rows = [row for row in rows if row["id"] in fit_ids]
    holdout_rows = [row for row in rows if row["id"] in holdout_ids]
    thresholds = sorted({row["disagreement_codes"] for row in fit_rows})
    candidates = []
    for threshold in thresholds:
        summary = crop_summary(fit_rows, threshold)
        if summary["mean_forward_count"] <= MAX_FORWARD_MEAN:
            candidates.append((threshold, summary))
    threshold, fitted = max(
        candidates,
        key=lambda item: (item[1]["mean_psnr_db"]["adaptive"],
                          -item[1]["mean_forward_count"], item[0]),
    )
    return {
        "threshold_codes": threshold, "threshold_trials": len(thresholds),
        "eligible_threshold_trials": len(candidates), "fit_ids": fit_ids, "holdout_ids": holdout_ids,
        "fit": fitted, "holdout": crop_summary(holdout_rows, threshold),
        "scope": "continuous BT.601 Y, HR shave 4, MSE pooled over four crops per image",
        "forward_count": len(ROTATIONS) * len(rows), "crops": rows,
    }


def summarize(rows):
    single = statistics.mean(row["scores"]["single"]["psnr"] for row in rows)
    modes = {
        name: {
            "mean_forward_count": statistics.mean(row["scores"][name]["forwards"] for row in rows),
            "psnr": statistics.mean(row["scores"][name]["psnr"] for row in rows),
            "ssim": statistics.mean(row["scores"][name]["ssim"] for row in rows),
            "sum_of_view_seconds": sum(row["scores"][name]["view_seconds"] for row in rows),
        }
        for name in (*GROUPS, "adaptive")
    }
    adaptive, fixed4 = modes["adaptive"], modes["rotations4"]
    best_fixed3 = max(
        (name for name, views in GROUPS.items() if len(views) == 3),
        key=lambda name: modes[name]["psnr"],
    )
    for result in modes.values():
        result["psnr_gain_vs_single_db"] = result["psnr"] - single
    gain_if_routed = [(row["scores"]["rotations4"]["psnr"] - row["scores"]["opposite2"]["psnr"],
                       row["id"]) for row in rows]
    ranked = sorted(gain_if_routed, key=lambda item: (-item[0], item[1]))
    extra_images = len(rows) * (MAX_FORWARD_MEAN - 2) // 2
    oracle = [(gain, image_id) for gain, image_id in ranked[:extra_images] if gain > 0]
    oracle_psnr = modes["opposite2"]["psnr"] + sum(gain for gain, _ in oracle) / len(rows)
    checks = {
        "mean_budget": adaptive["mean_forward_count"] <= MAX_FORWARD_MEAN,
        "psnr_vs_fixed3": adaptive["psnr"] >= modes[best_fixed3]["psnr"],
        "psnr_vs_fixed4": adaptive["psnr"] >= fixed4["psnr"] - MAX_PSNR_LOSS_DB,
        "ssim_vs_fixed4": adaptive["ssim"] >= fixed4["ssim"] - MAX_SSIM_LOSS,
    }
    return {
        "modes": modes, "checks": checks, "passed_validation": all(checks.values()),
        "best_fixed3": best_fixed3,
        "oracle_psnr_db_at_mean_budget_3": oracle_psnr,
        "oracle_four_view_ids": [image_id for _, image_id in oracle],
        "oracle_gain_over_best_fixed3_db": oracle_psnr - modes[best_fixed3]["psnr"],
        "adaptive_total_seconds_to_host": sum(row["adaptive_seconds_to_host"] for row in rows),
    }


def validate(ms, model, views, window, pairs, read_pair, threshold, output, identity):
    from drct_ms.evaluation import PROTOCOLS, input_from_bgr, metrics, reflect_pad_to_window, to_bgr_uint8, unpad_output

    rows = []
    report = {
        **identity, "split": "div2k-valid", "scope": "full-image", "complete": False,
        "protocol": PROTOCOLS["y_shave4"], "quantization": "uint8 before metrics",
        "prefix_views": list(PREFIX), "control_views": {name: list(indices) for name, indices in GROUPS.items()},
        "threshold_codes": threshold, "rows": rows,
        "limits": {"max_mean_forwards": MAX_FORWARD_MEAN, "max_psnr_loss_db": MAX_PSNR_LOSS_DB,
                   "max_ssim_loss": MAX_SSIM_LOSS},
        "timing_scope": "adaptive tensor creation through FP32 host output, including first use; "
                        "per-mode view seconds are shared and exclude routing, fusion and return",
    }
    path = output / "validation.json"
    write_json(path, report)
    ms.runtime.reset_peak_memory_stats()
    for pair in pairs:
        lr, hr, _ = read_pair(pair["id"])
        padded, size = reflect_pad_to_window(input_from_bgr(lr), window)
        started = time.perf_counter()
        get, seconds = view_reader(ms, model, ms.Tensor(padded, ms.float32), views)
        disagreement = math.sqrt(luminance_mse(get(PREFIX[0]), get(PREFIX[1]), size))
        chosen_name = "rotations4" if uses_four(disagreement, threshold) else "opposite2"
        chosen = GROUPS[chosen_name]
        adaptive = average(get, chosen).asnumpy()
        elapsed = time.perf_counter() - started
        if set(seconds) != set(chosen):
            raise RuntimeError("The timed adaptive path executed a different view budget")

        scores = {}
        for name, indices in {**GROUPS, "adaptive": chosen}.items():
            prediction = adaptive if name == "adaptive" else average(get, indices).asnumpy()
            scores[name] = {
                **metrics(to_bgr_uint8(unpad_output(prediction, size)), hr),
                "forwards": len(indices), "view_seconds": sum(seconds[index] for index in indices),
            }
        if scores["adaptive"] != scores[chosen_name]:
            raise RuntimeError("The adaptive output differs from the fixed output for the same views")
        row = {
            "id": pair["id"], "lr_sha256": pair["lr"]["sha256"], "hr_sha256": pair["hr"]["sha256"],
            "disagreement_codes": disagreement, "adaptive_views": list(chosen),
            "adaptive_seconds_to_host": elapsed, "scores": scores,
        }
        rows.append(row)
        write_json(path, report)
        print(json.dumps(row, allow_nan=False), flush=True)
    rows.sort(key=lambda row: row["id"])
    records = [
        {"id": row["id"], "mode": name, "disagreement_codes": row["disagreement_codes"], **row["scores"][name]}
        for row in rows for name in (*GROUPS, "adaptive")
    ]
    with (output / "per_image.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    report.update(summarize(rows))
    report["allocator_peak_bytes_shared_run"] = ms.runtime.max_memory_allocated()
    report["complete"] = True
    write_json(path, report)


def main():
    require_cloud_workspace()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    from drct_ms.evaluation import file_sha256
    from drct_ms.self_ensemble import ENSEMBLE_VIEWS

    plan = read_json(PLAN)
    config = plan["training"]
    dataset = div2k_dataset(DATASET, plan)
    pairs, manifest, read_pair = evaluation_inputs("div2k-valid", None, plan)
    expected = read_json(ROOT / "docs/verification/experiment_baseline/acceptance.json")["dataset_manifest_sha256"]
    if dataset.manifest_sha256 != expected or manifest != expected or len(pairs) != 8:
        raise ValueError("Expected the audited DIV2K manifest and eight validation pairs")
    ms, model, checkpoint = load_model(OFFICIAL, "pynative", config["seed"], BACKEND)
    output = create_output(args.output)
    views = ENSEMBLE_VIEWS["d4"]
    identity = {
        "checkpoint_sha256": checkpoint["checkpoint_sha256"], "dataset_manifest_sha256": manifest,
        "plan_sha256": file_sha256(PLAN), "environment": environment(ms, "pynative", BACKEND),
        "source_sha256": {**source_hashes(), "tools/study_d4_early_exit.py": file_sha256(__file__),
                          "tools/study_d4_view_budget.py": file_sha256(Path(__file__).with_name("study_d4_view_budget.py"))},
        "view_order": [{"transpose_hw": transpose, "flip_axes_nchw": list(axes)} for transpose, axes in views],
    }
    started = time.perf_counter()
    fit = fit_threshold(ms, model, dataset, config, views)
    fit_path = output / "fit.json"
    write_json(fit_path, {**identity, **fit, "wall_seconds": time.perf_counter() - started})
    validate(ms, model, views, checkpoint["config"]["window_size"], pairs, read_pair, fit["threshold_codes"],
             output, {**identity, "fit_sha256": file_sha256(fit_path)})


if __name__ == "__main__":
    main()
