"""Compare orthogonal Swin window shifts and edge weighting on paired full images."""

import argparse
import csv
import json
from pathlib import Path
import statistics
import time

from tools.cloud_guard import ROOT, require_cloud_workspace
from tools.experiment import (
    OFFICIAL, PLAN, WORK, create_output, environment, evaluation_inputs, load_model,
    read_json, source_hashes, write_json,
)

BACKEND = "matmul_chunked"
MARGIN, RAMP = 16, 48
CONTROLS = ("official_d4", "hr_d4", "round13_psnr", "round13_ssim")


def predict_origins(ms, model, image, *, keep_joint=True):
    from drct_ms.phase_ensemble import reflect_pad_from_origin
    from drct_ms.self_ensemble import ENSEMBLE_VIEWS, oriented_forward

    height, width = image.shape[-2:]
    scale = model.upscale
    half = model.window_size // 2
    counts = len(ENSEMBLE_VIEWS["d4"])
    predictions, seconds = {}, {}
    joint = None
    for name, top, left in (("origin", 0, 0), ("diagonal", half, half),
                            ("horizontal", 0, half), ("vertical", half, 0)):
        padded = reflect_pad_from_origin(image, model.window_size, top, left)
        value = ms.Tensor(padded, ms.float32)
        total = None
        started = time.perf_counter()
        for view in ENSEMBLE_VIEWS["d4"]:
            prediction = oriented_forward(model, value, view)
            crop = prediction[:, :, top * scale:(top + height) * scale, left * scale:(left + width) * scale]
            total = crop if total is None else total + crop
            if keep_joint and name == "diagonal":
                # Match round 13's order of the sixteen additions for the control.
                joint = joint + crop
            ms.runtime.synchronize()
        if keep_joint and name == "origin":
            joint = total
        predictions[name] = total / counts
        seconds[name] = time.perf_counter() - started
    return predictions, joint / (2 * counts) if keep_joint else None, seconds


def origin_tapers(ms, original):
    from mindspore import ops

    height, width = original.shape[-2:]
    y = ops.arange(0, height, 1, dtype=ms.float32).reshape((height, 1))
    x = ops.arange(0, width, 1, dtype=ms.float32).reshape((1, width))
    dist_y = ops.minimum(y, height - 1 - y)
    dist_x = ops.minimum(x, width - 1 - x)
    fade_x = ops.clip_by_value((dist_x - MARGIN) / RAMP, 0.0, 1.0)
    fade_y = ops.clip_by_value((dist_y - MARGIN) / RAMP, 0.0, 1.0)
    fade_both = ops.clip_by_value((ops.minimum(dist_x, dist_y) - MARGIN) / RAMP, 0.0, 1.0)
    return fade_x, fade_y, fade_both


def origin_shifts(predictions):
    original = predictions["origin"]
    return tuple(predictions[name] - original for name in ("horizontal", "vertical", "diagonal"))


def axis_mix(shifts, tapers):
    shift_x, shift_y, shift_diag = shifts
    fade_x, fade_y, fade_both = tapers
    return fade_x * shift_x + fade_y * shift_y + fade_both * shift_diag


def normalized_axes(original, axis, tapers):
    fade_x, fade_y, fade_both = tapers
    return original + axis / (1 + fade_x + fade_y + fade_both)


def four_origin_prediction(ms, model, image):
    predictions, _, seconds = predict_origins(ms, model, image, keep_joint=False)
    original = predictions["origin"]
    tapers = origin_tapers(ms, original)
    return normalized_axes(original, axis_mix(origin_shifts(predictions), tapers), tapers), seconds


def fused_outputs(ms, predictions, joint, hr):
    original = predictions["origin"]
    diagonal = predictions["diagonal"]
    horizontal = predictions["horizontal"]
    vertical = predictions["vertical"]
    tapers = origin_tapers(ms, original)
    fade_x, fade_y, fade_both = tapers
    baseline_change = fade_both * (joint - original)
    yield "official_d4", original
    yield "hr_d4", hr
    yield "round13_psnr", original + baseline_change
    yield "round13_ssim", (original + hr) / 2 + baseline_change / 2

    shifts = origin_shifts(predictions)
    shift_x, shift_y, shift_diag = shifts
    yield "horizontal_taper", original + fade_x * shift_x / 2
    yield "vertical_taper", original + fade_y * shift_y / 2
    yield "four_equal", (original + diagonal + horizontal + vertical) / 4
    common = fade_both * (shift_x + shift_y + shift_diag)
    axis = axis_mix(shifts, tapers)
    for name, result in (
        ("four_common", original + common / 4),
        ("four_axes", original + axis / 4),
        ("four_normalized", normalized_axes(original, axis, tapers)),
    ):
        yield name, result
        yield f"hr_{name}", (hr + result) / 2


def score_image(ms, model, hr_model, lr, target, selected):
    from drct_ms.evaluation import input_from_bgr, metrics, reflect_pad_to_window, to_bgr_uint8
    from drct_ms.self_ensemble import ensemble_forward

    image = input_from_bgr(lr)
    predictions, joint, seconds = predict_origins(ms, model, image)
    padded, (height, width) = reflect_pad_to_window(image, model.window_size)
    started = time.perf_counter()
    hr = ensemble_forward(hr_model, ms.Tensor(padded, ms.float32), "d4")
    hr = hr[:, :, :height * model.upscale, :width * model.upscale]
    ms.runtime.synchronize()
    seconds["hr_d4"] = time.perf_counter() - started
    scores = {name: metrics(to_bgr_uint8(prediction.asnumpy()), target)
              for name, prediction in fused_outputs(ms, predictions, joint, hr)
              if selected is None or name in selected}
    return scores, seconds


def report_for_run(output, expected, pairs, resume):
    path = output / "report.json"
    if not resume:
        create_output(output)
        report = {**expected, "complete": False, "rows": []}
        write_json(path, report)
        return report
    report = read_json(path)
    prefix = pairs if report["complete"] else pairs[:len(report["rows"])]
    keys = ("id", "lr_sha256", "hr_sha256")
    if report["complete"]:
        prefix = sorted(prefix, key=lambda pair: pair["id"])
    recorded = [tuple(row[key] for key in keys) for row in report["rows"]]
    required = [(pair["id"], pair["lr"]["sha256"], pair["hr"]["sha256"]) for pair in prefix]
    if any(report[key] != value for key, value in expected.items()) or recorded != required:
        raise ValueError("Resume requires the same source, data, weights and recorded image sequence")
    return report


def summarize(rows):
    result = {}
    for name in rows[0]["scores"]:
        scores = [row["scores"][name] for row in rows]
        delta = [row["scores"][name]["psnr"] - row["scores"]["round13_psnr"]["psnr"] for row in rows]
        result[name] = {
            "psnr": statistics.mean(item["psnr"] for item in scores),
            "ssim": statistics.mean(item["ssim"] for item in scores),
            "psnr_gain_vs_round13_db": statistics.mean(delta),
            "psnr_better_images": sum(gain > 0 for gain in delta),
            "psnr_delta_range_db": [min(delta), max(delta)],
        }
    return result


def evaluate(run, hr_checkpoint, hr_sha, split, resume):
    from drct_ms.evaluation import PROTOCOLS, file_sha256

    plan = read_json(PLAN)
    config = plan["training"]
    pairs, data_sha, read_pair = evaluation_inputs(split, None, plan)
    valid = split == "div2k-valid"
    reference = ROOT / ("docs/verification/experiment_baseline/acceptance.json" if valid else
                        "docs/verification/stage3/evaluation_parity.json")
    if data_sha != read_json(reference)["dataset_manifest_sha256"] or len(pairs) != (8 if valid else 14):
        raise ValueError("Expected the audited full-image dataset")
    ms, model, official_info = load_model(OFFICIAL, config["mode"], config["seed"], BACKEND)
    _, hr_model, hr_info = load_model(hr_checkpoint, config["mode"], config["seed"], BACKEND)
    if (hr_info["kind"] != "experiment_ema" or hr_info["identity"]["arm"] != "hr"
            or hr_info["identity"]["pretrained_sha256"] != official_info["checkpoint_sha256"]
            or hr_info["checkpoint_sha256"] != hr_sha or hr_info["step"] != 128):
        raise ValueError("Expected the round 12 frozen HR EMA")
    identity = {"official_sha256": official_info["checkpoint_sha256"], "hr_sha256": hr_sha,
                "source_sha256": {**source_hashes(), "tools/study_multi_origin_fusion.py": file_sha256(__file__)},
                "environment": environment(ms, config["mode"], BACKEND), "taper_hr": [MARGIN, RAMP]}
    selected = None
    validation_hash = None
    if not valid:
        frozen = read_json(run / "freeze.json")
        validation_hash = file_sha256(run / "div2k-valid/report.json")
        if frozen["identity"] != identity or frozen["validation_sha256"] != validation_hash:
            raise ValueError("Set14 requires the selection frozen on DIV2K")
        selected = frozen["test_modes"]
    expected = {"identity": identity, "split": split, "dataset_manifest_sha256": data_sha,
                "protocol": PROTOCOLS["y_shave4"], "quantization": "uint8 before metrics",
                "selection": selected, "validation_sha256": validation_hash,
                "forward_count_per_image": 40}
    output = run / split
    path = output / "report.json"
    report = report_for_run(output, expected, pairs, resume)
    ms.runtime.synchronize()
    ms.runtime.reset_peak_memory_stats()
    for pair in pairs[len(report["rows"]):]:
        started = time.perf_counter()
        lr, hr, _ = read_pair(pair["id"])
        scores, seconds = score_image(ms, model, hr_model, lr, hr, selected)
        row = {"id": pair["id"], "lr_sha256": pair["lr"]["sha256"], "hr_sha256": pair["hr"]["sha256"],
               "scores": scores, "inference_seconds": seconds, "wall_seconds": time.perf_counter() - started}
        report["rows"].append(row)
        write_json(path, report)
        print(json.dumps(row, allow_nan=False), flush=True)
    rows = sorted(report["rows"], key=lambda row: row["id"])
    modes = summarize(rows)
    report.update(rows=rows, modes=modes, complete=True,
                  evaluation_wall_seconds=sum(row["wall_seconds"] for row in rows),
                  highest_allocator_peak_bytes=max(report.get("highest_allocator_peak_bytes", 0),
                                                   ms.runtime.max_memory_allocated()))
    records = [{"id": row["id"], "mode": name, "lr_sha256": row["lr_sha256"],
                "hr_sha256": row["hr_sha256"], **scores}
               for row in rows for name, scores in row["scores"].items()]
    with (output / "per_image.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    write_json(path, report)
    if valid:
        new = [name for name in modes if name not in CONTROLS]
        winners = {metric: max(new, key=lambda name: modes[name][metric]) for metric in ("psnr", "ssim")}
        write_json(run / "freeze.json", {"identity": identity, "validation_sha256": file_sha256(path),
                                        "winners": winners,
                                        "test_modes": sorted(set((*CONTROLS, *winners.values())))})
    print(json.dumps(modes, indent=2))


def main():
    require_cloud_workspace()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--hr-checkpoint", type=Path, required=True)
    parser.add_argument("--hr-sha256", required=True)
    parser.add_argument("--split", choices=("div2k-valid", "set14"), required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run = args.run.resolve()
    if not run.is_relative_to(WORK) or run == WORK or not run.is_dir():
        raise ValueError("Use a dedicated directory in the cloud work volume")
    evaluate(run, args.hr_checkpoint, args.hr_sha256, args.split, args.resume)


if __name__ == "__main__":
    main()
