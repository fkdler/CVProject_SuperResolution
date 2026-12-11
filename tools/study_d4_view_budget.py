"""Select equal-weight D4 subsets on DIV2K crops and test their full-image trade-off."""

import argparse
import csv
from itertools import combinations
import json
import math
from pathlib import Path
import statistics
import time

from tools.cloud_guard import ROOT, require_cloud_workspace
from tools.experiment import (
    DATASET, OFFICIAL, PLAN, WORK, batch_hash, create_output, div2k_dataset, environment,
    evaluation_inputs, load_model, read_json, source_hashes, write_json,
)

BACKEND = "matmul_chunked"
CROPS_PER_IMAGE = 4
CONTROLS = {"single": (0,), "hflip": (0, 1), "flips4": (0, 1, 2, 3),
            "rotations4": (0, 3, 5, 6), "d4": tuple(range(8))}
THRESHOLDS = {"min_gain_db": 0.05, "min_d4_gain_fraction": 0.75, "max_d4_view_time_fraction": 0.65}


def fit_subsets(ms, model, dataset, config, views):
    import numpy as np
    from drct_ms.self_ensemble import oriented_forward

    if len(dataset.train_ids) != 32 or config["lr_patch_size"] != 64 or config["batch_size"] != 1:
        raise ValueError("Expected the fixed DIV2K image selection and LR64 batch size 1")
    grams = {image_id: np.zeros((8, 8), dtype=np.float64) for image_id in dataset.train_ids}
    rgb_to_y = np.array([65.481, 128.553, 24.966], dtype=np.float64)
    samples = []
    for step in range(len(grams) * CROPS_PER_IMAGE):
        lr, hr, sample = dataset.batch(step, config)
        image_id = sample[0]["id"]
        samples.append({**sample[0], "batch_sha256": batch_hash((lr, hr))})
        value = ms.Tensor(lr, ms.float32)
        errors = []
        for view in views:
            residual = oriented_forward(model, value, view).asnumpy()[0] - hr[0]
            errors.append(np.einsum("c,chw->hw", rgb_to_y, residual)[4:-4, 4:-4].ravel())
        errors = np.stack(errors, axis=1)
        grams[image_id] += errors.T @ errors / (len(errors) * CROPS_PER_IMAGE)
        if (step + 1) % 16 == 0:
            print(f"Collected paired residuals for {step + 1}/{len(grams) * CROPS_PER_IMAGE} crops", flush=True)

    fit_ids, holdout_ids = dataset.train_ids[::2], dataset.train_ids[1::2]
    if any(sum(row["id"] == image_id for row in samples) != CROPS_PER_IMAGE for image_id in grams):
        raise ValueError("Expected four crops per image")

    def score(indices, ids):
        return [20 * math.log10(255 / math.sqrt(grams[image_id][np.ix_(indices, indices)].mean()))
                for image_id in ids]

    subsets = {}
    ranking = {}
    for count in (2, 4):
        candidates = [(0, *other) for other in combinations(range(1, len(views)), count - 1)]
        ranked = sorted(((indices, statistics.mean(score(indices, fit_ids))) for indices in candidates),
                        key=lambda item: (-item[1], item[0]))
        subsets[f"fit{count}"] = ranked[0][0]
        ranking[str(count)] = [{"views": list(indices), "fit_psnr_db": psnr} for indices, psnr in ranked]

    groups = {**CONTROLS, **subsets}

    def split_scores(ids):
        scores = {name: score(indices, ids) for name, indices in groups.items()}
        return [{"id": image_id, **{name: values[index] for name, values in scores.items()}}
                for index, image_id in enumerate(ids)]

    return groups, {
        "scope": "DIV2K training crops, unclipped continuous BT.601 Y, HR shave 4, four crops pooled per image",
        "fit_ids": fit_ids, "holdout_ids": holdout_ids, "samples": samples, "ranking": ranking,
        "views_by_mode": {name: list(indices) for name, indices in groups.items()},
        "scores": {"fit": split_scores(fit_ids), "holdout": split_scores(holdout_ids)},
    }


def shared_view_predictions(ms, model, value, views, groups):
    """Evaluate each requested view once and keep each subset's original sum order."""
    from drct_ms.self_ensemble import oriented_forward

    members = {index: [name for name, indices in groups.items() if index in indices]
               for index in sorted(set().union(*groups.values()))}
    sums = {}
    seconds = dict.fromkeys(groups, 0.0)
    ms.runtime.synchronize()
    for index, names in members.items():
        started = time.perf_counter()
        prediction = oriented_forward(model, value, views[index])
        ms.runtime.synchronize()
        elapsed = time.perf_counter() - started
        for name in names:
            sums[name] = sums[name] + prediction if name in sums else prediction
            seconds[name] += elapsed
        ms.runtime.synchronize()
    return sums, seconds


def full_images(ms, model, pairs, read_pair, window, views, groups, path, identity):
    from drct_ms.evaluation import PROTOCOLS, input_from_bgr, metrics, reflect_pad_to_window, to_bgr_uint8, unpad_output

    path.mkdir()
    rows = []
    report_path = path / "report.json"
    report = {**identity, "scope": "full-image", "protocol": PROTOCOLS["y_shave4"],
              "quantization": "uint8 before metrics", "complete": False,
              "timing_scope": "synchronized view forwards shared between groups, excluding fusion and host output",
              "views_by_mode": {name: list(indices) for name, indices in groups.items()}, "rows": rows}
    write_json(report_path, report)
    ms.runtime.synchronize()
    ms.runtime.reset_peak_memory_stats()
    for pair in pairs:
        image_id = pair["id"]
        lr, hr, _ = read_pair(image_id)
        padded, size = reflect_pad_to_window(input_from_bgr(lr), window)
        value = ms.Tensor(padded, ms.float32)
        sums, seconds = shared_view_predictions(ms, model, value, views, groups)
        scores = {}
        for name, total in sums.items():
            sr = (total / len(groups[name])).asnumpy() if len(groups[name]) > 1 else total.asnumpy()
            scores[name] = {**metrics(to_bgr_uint8(unpad_output(sr, size)), hr), "view_seconds": seconds[name]}
        row = {"id": image_id, "lr_sha256": pair["lr"]["sha256"], "hr_sha256": pair["hr"]["sha256"],
               "scores": scores}
        rows.append(row)
        write_json(report_path, report)
        print(json.dumps(row, allow_nan=False), flush=True)
    rows.sort(key=lambda row: row["id"])
    report["modes"] = {}
    for name, indices in groups.items():
        results = [row["scores"][name] for row in rows]
        gains = [row["scores"][name]["psnr"] - row["scores"]["single"]["psnr"] for row in rows]
        report["modes"][name] = {
            "forward_count": len(indices), "average": {key: statistics.mean(row[key] for row in results)
                                                       for key in ("psnr", "ssim")},
            "gain_db": statistics.mean(gains), "improved_images": sum(gain > 0 for gain in gains),
            "sum_of_view_seconds": sum(row["view_seconds"] for row in results),
        }
    records = [{"id": row["id"], "mode": name, **row["scores"][name]} for row in rows for name in groups]
    with (path / "per_image.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    report["allocator_peak_bytes_shared_run"] = ms.runtime.max_memory_allocated()
    report["complete"] = True
    write_json(report_path, report)
    return report


def decide(valid):
    modes = valid["modes"]
    checks = {}
    for name in ("flips4", "rotations4", "fit4"):
        result = modes[name]
        checks[name] = {
            "gain": result["gain_db"] >= THRESHOLDS["min_gain_db"],
            "fraction_of_d4_gain": result["gain_db"] >= modes["d4"]["gain_db"] * THRESHOLDS["min_d4_gain_fraction"],
            "ssim": result["average"]["ssim"] >= modes["single"]["average"]["ssim"],
            "improved_majority": result["improved_images"] > len(valid["rows"]) / 2,
            "time": result["sum_of_view_seconds"] <= modes["d4"]["sum_of_view_seconds"] * THRESHOLDS["max_d4_view_time_fraction"],
        }
    eligible = [name for name, group in checks.items() if all(group.values())]
    return {"thresholds": THRESHOLDS, "checks": checks,
            "selected": max(eligible, key=lambda name: modes[name]["gain_db"], default=None)}


def main():
    require_cloud_workspace()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--test-from", type=Path, help="Use the frozen candidate from a completed DIV2K run")
    args = parser.parse_args()
    from drct_ms.evaluation import file_sha256
    from drct_ms.self_ensemble import ENSEMBLE_VIEWS

    output = create_output(args.output)
    plan = read_json(PLAN)
    config = plan["training"]
    ms, model, checkpoint = load_model(OFFICIAL, "pynative", config["seed"], BACKEND)
    window = checkpoint["config"]["window_size"]
    views = ENSEMBLE_VIEWS["d4"]
    identity = {"checkpoint_sha256": checkpoint["checkpoint_sha256"],
                "environment": environment(ms, "pynative", BACKEND),
                "source_sha256": {**source_hashes(), "tools/study_d4_view_budget.py": file_sha256(__file__)},
                "view_order": [{"transpose_hw": transpose, "flip_axes_nchw": list(axes)} for transpose, axes in views]}
    expected_div2k = read_json(ROOT / "docs/verification/experiment_baseline/acceptance.json")["dataset_manifest_sha256"]
    if args.test_from:
        prior = args.test_from.resolve()
        if not prior.is_relative_to(WORK):
            raise ValueError("Expected the frozen selection under persistent cloud work storage")
        validation = read_json(prior / "div2k-valid/report.json")
        selection = decide(validation)
        name = selection["selected"]
        if (not name or not validation["complete"] or validation["split"] != "div2k-valid"
                or validation["dataset_manifest_sha256"] != expected_div2k
                or any(validation[key] != value for key, value in identity.items())
                or selection != read_json(prior / "selection.json")):
            raise ValueError("Set14 requires an eligible frozen selection with the same code and checkpoint")
        groups = {key: tuple(validation["views_by_mode"][key]) for key in ("single", "hflip", "d4", name)}
        pairs, data_sha, read_pair = evaluation_inputs("set14", None, plan)
        if data_sha != read_json(ROOT / "docs/verification/stage3/evaluation_parity.json")["dataset_manifest_sha256"]:
            raise ValueError("Expected the audited Set14 manifest")
        full_images(ms, model, pairs, read_pair, window, views, groups, output / "set14",
                    {**identity, "split": "set14", "dataset_manifest_sha256": data_sha, "frozen_candidate": name,
                     "selection_sha256": file_sha256(prior / "selection.json")})
        return

    dataset = div2k_dataset(DATASET, plan)
    if dataset.manifest_sha256 != expected_div2k:
        raise ValueError("Expected the audited DIV2K manifest")
    started = time.perf_counter()
    groups, fit = fit_subsets(ms, model, dataset, config, views)
    write_json(output / "fit.json", {**identity, **fit, "dataset_manifest_sha256": dataset.manifest_sha256,
                                    "forward_count": len(fit["samples"]) * len(views),
                                    "wall_seconds": time.perf_counter() - started})
    pairs, data_sha, read_pair = evaluation_inputs("div2k-valid", None, plan)
    if data_sha != expected_div2k or len(pairs) != 8:
        raise ValueError("Expected the audited eight-image DIV2K validation split")
    valid = full_images(ms, model, pairs, read_pair, window, views, groups, output / "div2k-valid",
                        {**identity, "split": "div2k-valid", "dataset_manifest_sha256": data_sha,
                         "fit_sha256": file_sha256(output / "fit.json")})
    write_json(output / "selection.json", decide(valid))


if __name__ == "__main__":
    main()
