"""Freeze geometry and checkpoint fusion on DIV2K before testing Set14."""

import argparse
import csv
import json
from pathlib import Path
import statistics
import time

from tools.cloud_guard import ROOT, require_cloud_workspace
from tools.experiment import (
    OFFICIAL, PLAN, WORK, create_output, environment, evaluation_inputs,
    load_model, read_json, source_hashes, write_json,
)

BACKEND = "matmul_chunked"
TAPERS = ((16, 48), (32, 64))
BASELINES = ("official_d4", "hr_d4")


def candidates(ms, official, joint, hr):
    from mindspore import ops

    mixed = (official + hr) / 2
    yield "official_d4", official
    yield "hr_d4", hr
    yield "midpoint", mixed
    yield "joint16", joint
    height, width = official.shape[-2:]
    y = ops.arange(0, height, 1, dtype=ms.float32).reshape((height, 1))
    x = ops.arange(0, width, 1, dtype=ms.float32).reshape((1, width))
    edge = ops.minimum(ops.minimum(y, height - 1 - y), ops.minimum(x, width - 1 - x))
    residual = joint - official
    for margin, ramp in TAPERS:
        change = ops.clip_by_value((edge - margin) / ramp, 0.0, 1.0) * residual
        yield f"taper_{margin}_{ramp}", official + change
        yield f"midpoint_taper_{margin}_{ramp}", mixed + change / 2


def evaluate(run, hr_path, expected_hr_sha, split):
    from drct_ms.evaluation import (
        PROTOCOLS, file_sha256, input_from_bgr, metrics, reflect_pad_to_window,
        to_bgr_uint8, unpad_output,
    )
    from drct_ms.phase_ensemble import phase_predictions
    from drct_ms.self_ensemble import ensemble_forward

    plan = read_json(PLAN)
    config = plan["training"]
    pairs, data_sha, read_pair = evaluation_inputs(split, None, plan)
    valid = split == "div2k-valid"
    reference = ROOT / ("docs/verification/experiment_baseline/acceptance.json" if valid else
                        "docs/verification/stage3/evaluation_parity.json")
    if data_sha != read_json(reference)["dataset_manifest_sha256"] or len(pairs) != (8 if valid else 14):
        raise ValueError("Expected the audited full-image dataset")
    ms, model, official_info = load_model(OFFICIAL, config["mode"], config["seed"], BACKEND)
    _, tuned, hr_info = load_model(hr_path, config["mode"], config["seed"], BACKEND)
    if (hr_info["kind"] != "experiment_ema" or hr_info["identity"]["arm"] != "hr"
            or hr_info["identity"]["pretrained_sha256"] != official_info["checkpoint_sha256"]
            or hr_info["checkpoint_sha256"] != expected_hr_sha or hr_info["step"] != 128):
        raise ValueError("Expected the frozen HR checkpoint from round 12")
    identity = {"official_sha256": official_info["checkpoint_sha256"], "hr_sha256": expected_hr_sha,
                "source_sha256": {**source_hashes(), "tools/study_region_fusion.py": file_sha256(__file__)},
                "environment": environment(ms, config["mode"], BACKEND),
                "tapers_hr": [list(pair) for pair in TAPERS]}
    modes = None
    if not valid:
        frozen = read_json(run / "freeze.json")
        if frozen["identity"] != identity or frozen["validation_sha256"] != file_sha256(run / "div2k-valid/report.json"):
            raise ValueError("Set14 requires the frozen DIV2K selection from the same code and weights")
        modes = set(frozen["test_modes"])

    output = create_output(run / split)
    path = output / "report.json"
    report = {"identity": identity, "split": split, "dataset_manifest_sha256": data_sha,
              "protocol": PROTOCOLS["y_shave4"], "quantization": "uint8 before metrics",
              "forward_count_per_image": 24, "rows": [], "complete": False}
    write_json(path, report)
    ms.runtime.synchronize()
    ms.runtime.reset_peak_memory_stats()
    started = time.perf_counter()
    for pair in pairs:
        lr, hr, _ = read_pair(pair["id"])
        image = input_from_bgr(lr)
        predictions, seconds = phase_predictions(model, image, model.window_size, ("d4", "joint16"))
        padded, original_size = reflect_pad_to_window(image, model.window_size)
        hr_start = time.perf_counter()
        tuned_prediction = ensemble_forward(tuned, ms.Tensor(padded, ms.float32), "d4").asnumpy()
        seconds["hr_d4"] = time.perf_counter() - hr_start
        arguments = [ms.Tensor(predictions[name], ms.float32) for name in ("d4", "joint16")]
        arguments.append(ms.Tensor(unpad_output(tuned_prediction, original_size), ms.float32))
        scores = {name: metrics(to_bgr_uint8(array.asnumpy()), hr)
                  for name, array in candidates(ms, *arguments) if modes is None or name in modes}
        row = {"id": pair["id"], "lr_sha256": pair["lr"]["sha256"], "hr_sha256": pair["hr"]["sha256"],
               "scores": scores, "inference_seconds": seconds}
        report["rows"].append(row)
        write_json(path, report)
        print(json.dumps(row, allow_nan=False), flush=True)
    rows = sorted(report["rows"], key=lambda row: row["id"])
    stats = {}
    for name in rows[0]["scores"]:
        values = [row["scores"][name] for row in rows]
        delta = [row["scores"][name]["psnr"] - row["scores"]["official_d4"]["psnr"] for row in rows]
        stats[name] = {"psnr": statistics.mean(value["psnr"] for value in values),
                       "ssim": statistics.mean(value["ssim"] for value in values),
                       "psnr_gain_vs_official_db": statistics.mean(delta),
                       "psnr_improved_images": sum(value > 0 for value in delta),
                       "psnr_delta_range_db": [min(delta), max(delta)]}
    report.update(rows=rows, modes=stats, complete=True, wall_seconds=time.perf_counter() - started,
                  allocator_peak_bytes=ms.runtime.max_memory_allocated())
    records = [{"id": row["id"], "mode": name, "lr_sha256": row["lr_sha256"],
                "hr_sha256": row["hr_sha256"], **values}
               for row in rows for name, values in row["scores"].items()]
    with (output / "per_image.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    write_json(path, report)
    if valid:
        best = {key: max(stats, key=lambda name: stats[name][key]) for key in ("psnr", "ssim")}
        write_json(run / "freeze.json", {"identity": identity, "validation_sha256": file_sha256(path),
                                        "winners": best,
                                        "test_modes": sorted(set((*BASELINES, *best.values())))})
    print(json.dumps(stats, indent=2))


def main():
    require_cloud_workspace()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--hr-checkpoint", type=Path, required=True)
    parser.add_argument("--hr-sha256", required=True)
    parser.add_argument("--split", choices=("div2k-valid", "set14"), required=True)
    args = parser.parse_args()
    run = args.run.resolve()
    if not run.is_relative_to(WORK) or run == WORK or not run.is_dir():
        raise ValueError("Use a dedicated experiment directory in the cloud work volume")
    evaluate(run, args.hr_checkpoint, args.hr_sha256, args.split)


if __name__ == "__main__":
    main()
