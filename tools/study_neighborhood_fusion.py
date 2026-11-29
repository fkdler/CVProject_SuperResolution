"""Compare two D4 checkpoint branches with the same official four-origin prediction."""

import argparse
import csv
import json
from pathlib import Path
import statistics
import time

from tools.cloud_guard import ROOT, require_cloud_workspace
from tools.experiment import (
    OFFICIAL, PLAN, WORK, environment, evaluation_inputs, load_model, read_json, source_hashes, write_json,
)
from tools.study_multi_origin_fusion import BACKEND, MARGIN, RAMP, fused_outputs, predict_origins, report_for_run


OLD_FUSION = "hr_four_normalized"
NEW_FUSION = "real_four_normalized"
ROUND14_MODES = ("official_d4", "hr_d4", "four_normalized", OLD_FUSION)
FORWARDS = {"official_d4": 8, "hr_d4": 8, "real_d4": 8,
            "four_normalized": 32, OLD_FUSION: 40, NEW_FUSION: 40}
METRICS = ("psnr", "ssim")
PAIR_KEYS = ("id", "lr_sha256", "hr_sha256")


def score_image(ms, model, donors, lr, target):
    from drct_ms.evaluation import input_from_bgr, metrics, reflect_pad_to_window, to_bgr_uint8
    from drct_ms.self_ensemble import ensemble_forward

    image = input_from_bgr(lr)
    predictions, joint, seconds = predict_origins(ms, model, image)
    padded, (height, width) = reflect_pad_to_window(image, model.window_size)
    lr_tensor = ms.Tensor(padded, ms.float32)
    scale = model.upscale
    d4 = {}
    for name, donor in donors.items():
        started = time.perf_counter()
        pred = ensemble_forward(donor, lr_tensor, "d4")
        d4[name] = pred[:, :, :height * scale, :width * scale]
        ms.runtime.synchronize()
        seconds[name] = time.perf_counter() - started
    outputs = {name: value for name, value in fused_outputs(ms, predictions, joint, d4["hr_d4"])
               if name in ROUND14_MODES}
    outputs["real_d4"] = d4["real_d4"]
    outputs[NEW_FUSION] = (d4["real_d4"] + outputs["four_normalized"]) / 2
    return {name: metrics(to_bgr_uint8(pred.asnumpy()), target) for name, pred in outputs.items()}, seconds


def reference_controls(run, split, data_sha, protocol, pairs, checkpoints):
    from drct_ms.evaluation import file_sha256

    paths = {name: run / f"{name}_{split}.json" for name in ("round14", "round16_real")}
    reference = {name: read_json(path) for name, path in paths.items()}
    old = reference["round14"]
    real = reference["round16_real"]
    if (old["identity"]["official_sha256"] != checkpoints["official"]
            or old["identity"]["hr_sha256"] != checkpoints["hr"]
            or real["checkpoint_sha256"] != checkpoints["real"] or real["arm"] != "real"):
        raise ValueError("The reference reports must describe the three pinned checkpoints")
    required = sorted((pair["id"], pair["lr"]["sha256"], pair["hr"]["sha256"]) for pair in pairs)
    for name, report in reference.items():
        recorded = [tuple(row[key] for key in PAIR_KEYS) for row in report["rows"]]
        if (not report["complete"] or report["split"] != split or report["protocol"] != protocol
                or report["dataset_manifest_sha256"] != data_sha or recorded != required):
            raise ValueError(f"Unpaired reference benchmark: {name}")
    controls = {row["id"]: {**{mode: row["scores"][mode] for mode in ROUND14_MODES},
                            "real_d4": donor["scores"]["d4"]}
                for row, donor in zip(old["rows"], real["rows"], strict=True)}
    return controls, {name: file_sha256(path) for name, path in paths.items()}


def summarize(rows, controls):
    errors = {mode: {metric: max(abs(row["scores"][mode][metric] - controls[row["id"]][mode][metric])
                                for row in rows) for metric in METRICS}
              for mode in (*ROUND14_MODES, "real_d4")}
    if any(values["psnr"] > 0.001 or values["ssim"] > 1e-5 for values in errors.values()):
        raise ValueError(f"Historical control differs by more than the audit tolerance: {errors}")
    averages = {mode: {metric: statistics.mean(row["scores"][mode][metric] for row in rows)
                       for metric in METRICS} for mode in FORWARDS}
    paired = {}
    for mode in (OLD_FUSION, "four_normalized"):
        paired[mode] = {}
        for metric in METRICS:
            deltas = [row["scores"][NEW_FUSION][metric] - row["scores"][mode][metric] for row in rows]
            paired[mode][metric] = {"mean_delta": statistics.mean(deltas), "better_images": sum(d > 0 for d in deltas),
                                    "worse_images": sum(d < 0 for d in deltas), "range": [min(deltas), max(deltas)]}
    return {"averages": averages, "new_vs_controls": paired, "historical_control_max_abs_error": errors}


def evaluate(run, hr_checkpoint, real_checkpoint, hr_sha, real_sha, split, resume):
    from drct_ms.evaluation import PROTOCOLS, file_sha256

    plan = read_json(PLAN)
    config = plan["training"]
    pairs, data_sha, read_pair = evaluation_inputs(split, None, plan)
    valid = split == "div2k-valid"
    reference = ROOT / ("docs/verification/experiment_baseline/acceptance.json" if valid else
                        "docs/verification/stage3/evaluation_parity.json")
    if data_sha != read_json(reference)["dataset_manifest_sha256"] or len(pairs) != (8 if valid else 14):
        raise ValueError("Expected the audited full-image dataset")
    ms, model, official = load_model(OFFICIAL, config["mode"], config["seed"], BACKEND)
    checkpoints = {"official": official["checkpoint_sha256"], "hr": hr_sha, "real": real_sha}
    donors = {}
    for arm, path in (("hr", hr_checkpoint), ("real", real_checkpoint)):
        _, donor, info = load_model(path, config["mode"], config["seed"], BACKEND)
        if (info["kind"] != "experiment_ema" or info["step"] != 128 or info["identity"]["arm"] != arm
                or info["identity"]["pretrained_sha256"] != checkpoints["official"]
                or info["checkpoint_sha256"] != checkpoints[arm]):
            raise ValueError(f"Unexpected {arm} EMA checkpoint")
        donors[f"{arm}_d4"] = donor
    protocol = PROTOCOLS["y_shave4"]
    controls, reference_hashes = reference_controls(run, split, data_sha, protocol, pairs, checkpoints)
    sources = source_hashes()
    for name in ("study_multi_origin_fusion.py", Path(__file__).name):
        sources[f"tools/{name}"] = file_sha256(Path(__file__).with_name(name))
    identity = {"checkpoints": checkpoints, "source_sha256": sources,
                "environment": environment(ms, config["mode"], BACKEND), "taper_hr": [MARGIN, RAMP],
                "combination": "(official_four_origin + donor_d4) / 2 before uint8 quantization",
                "forward_count_by_mode": FORWARDS, "shared_forward_count_per_image": 48}
    validation_sha = None
    if not valid:
        frozen = read_json(run / "freeze.json")
        validation_sha = file_sha256(run / "div2k-valid/report.json")
        if (frozen["identity"] != identity or frozen["validation_sha256"] != validation_sha
                or frozen["comparison"] != [OLD_FUSION, NEW_FUSION]):
            raise ValueError("Set14 requires the paired experiment frozen on DIV2K")
    expected = {"identity": identity, "split": split, "dataset_manifest_sha256": data_sha,
                "reference_sha256": reference_hashes, "protocol": protocol, "validation_sha256": validation_sha,
                "quantization": "uint8 before metrics"}
    output = run / split
    path = output / "report.json"
    report = report_for_run(output, expected, pairs, resume)
    ms.runtime.synchronize()
    ms.runtime.reset_peak_memory_stats()
    for pair in pairs[len(report["rows"]):]:
        started = time.perf_counter()
        lr, hr, _ = read_pair(pair["id"])
        scores, seconds = score_image(ms, model, donors, lr, hr)
        row = {"id": pair["id"], "lr_sha256": pair["lr"]["sha256"], "hr_sha256": pair["hr"]["sha256"],
               "scores": scores, "inference_seconds": seconds, "wall_seconds": time.perf_counter() - started}
        report["rows"].append(row)
        write_json(path, report)
        print(json.dumps(row, allow_nan=False), flush=True)
    rows = sorted(report["rows"], key=lambda row: row["id"])
    summary = summarize(rows, controls)
    records = [{**{key: row[key] for key in PAIR_KEYS}, "mode": name, **scores}
               for row in rows for name, scores in row["scores"].items()]
    with (output / "per_image.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    report.update(rows=rows, complete=True, **summary, evaluation_wall_seconds=sum(row["wall_seconds"] for row in rows),
                  allocator_peak_bytes=max(report.get("allocator_peak_bytes", 0), ms.runtime.max_memory_allocated()))
    write_json(path, report)
    if valid:
        write_json(run / "freeze.json", {"identity": identity, "validation_sha256": file_sha256(path),
                                         "comparison": [OLD_FUSION, NEW_FUSION]})
    print(json.dumps(summary, indent=2))


def main():
    require_cloud_workspace()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--hr-checkpoint", type=Path, required=True)
    parser.add_argument("--real-checkpoint", type=Path, required=True)
    parser.add_argument("--hr-sha256", required=True)
    parser.add_argument("--real-sha256", required=True)
    parser.add_argument("--split", choices=("div2k-valid", "set14"), required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    run = args.run.resolve()
    if not run.is_dir() or not run.is_relative_to(WORK) or run == WORK:
        raise ValueError("Use a dedicated directory on the ModelArts persistent work volume")
    evaluate(run, args.hr_checkpoint, args.real_checkpoint, args.hr_sha256, args.real_sha256, args.split, args.resume)


if __name__ == "__main__":
    main()
