"""Paired full-image evaluation of window-origin and geometric self-ensembles."""

import argparse
import csv
import json
from pathlib import Path
import statistics
import time

from tools.cloud_guard import ROOT, require_cloud_workspace
from tools.experiment import (OFFICIAL, PLAN, WORK, create_output, environment, evaluation_inputs, load_model,
                              read_json, source_hashes, write_json)

MODES = ("single", "d4", "phase4", "phase8", "joint16")
MIN_GAIN_DB = 0.02
BACKEND = "matmul_chunked"


def summarize(rows, group_views, modes):
    summary = {}
    for mode in modes:
        values = [row["scores"][mode] for row in rows]
        gains = [score["psnr"] - row["scores"]["d4"]["psnr"] for row, score in zip(rows, values, strict=True)]
        summary[mode] = {
            "forward_count": len(group_views[mode]),
            "views": [{"origin_lr": list(origin), "transpose_hw": transpose, "flip_axes_nchw": list(axes)}
                      for origin, (transpose, axes) in group_views[mode]],
            "average": {key: statistics.mean(score[key] for score in values) for key in ("psnr", "ssim", "psnr_y32")},
            "mean_gain_vs_d4_db": statistics.mean(gains),
            "mean_interior_gain_vs_d4_db": statistics.mean(score["psnr_y32"] - row["scores"]["d4"]["psnr_y32"]
                                                             for row, score in zip(rows, values, strict=True)),
            "mean_ssim_gain_vs_d4": statistics.mean(score["ssim"] - row["scores"]["d4"]["ssim"]
                                                    for row, score in zip(rows, values, strict=True)),
            "psnr_improved_vs_d4": sum(gain > 0 for gain in gains),
            "sum_of_view_seconds": sum(score["view_seconds"] for score in values),
        }
    return summary


def evaluate(run, split, *, diagnostic_all=False):
    from drct_ms.evaluation import PROTOCOLS, file_sha256, input_from_bgr, metrics, to_bgr_uint8

    valid = split == "div2k-valid"
    if diagnostic_all and valid:
        raise ValueError("The supplemental comparison is only defined on Set14")
    plan = read_json(PLAN)
    pairs, manifest_sha, read_pair = evaluation_inputs(split, None, plan)
    audited_manifest = ROOT / ("docs/verification/experiment_baseline/acceptance.json" if valid else
                               "docs/verification/stage3/evaluation_parity.json")
    if manifest_sha != read_json(audited_manifest)["dataset_manifest_sha256"]:
        raise ValueError("Expected the frozen per-image data manifest")
    config = plan["training"]
    ms, model, checkpoint = load_model(OFFICIAL, config["mode"], config["seed"], BACKEND)
    from drct_ms.phase_ensemble import phase_predictions, views_by_mode

    identity = {"checkpoint_sha256": checkpoint["checkpoint_sha256"],
                "environment": environment(ms, config["mode"], BACKEND),
                "source_sha256": {**source_hashes(), "tools/phase_study.py": file_sha256(Path(__file__))}}
    selected = None
    modes = MODES
    if not valid and not diagnostic_all:
        validation = read_json(run / "div2k-valid/summary.json")
        selected = validation["selected"]
        if validation["identity"] != identity or selected not in MODES[2:]:
            raise ValueError("Set14 requires a candidate and code identity frozen on DIV2K")
        modes = ("single", "d4", selected)
    output = create_output(run / split)
    window = checkpoint["config"]["window_size"]
    group_views = views_by_mode(window)
    details = {"identity": identity, "dataset_manifest_sha256": manifest_sha,
               "split": split, "scope": "full-image", "protocol": PROTOCOLS["y_shave4"],
               "quantization": "uint8 before metrics", "interior_diagnostic": "BT.601 Y, shave 32 HR pixels",
               "timing_scope": "sum of synchronized view forwards, excluding fusion and host image I/O; shared process",
               "evaluation_order": [p["id"] for p in pairs], "rows": [], "complete": False}
    if diagnostic_all:
        details["diagnostic_scope"] = "all preset variants, no selection on Set14"
    write_json(output / "report.json", details)
    ms.runtime.synchronize()
    ms.runtime.reset_peak_memory_stats()
    started = time.perf_counter()
    for pair in pairs:
        image_id = pair["id"]
        lr, hr, trim = read_pair(image_id)
        predictions, seconds = phase_predictions(model, input_from_bgr(lr), window, modes)
        scores = {}
        for mode, result in predictions.items():
            quantized = to_bgr_uint8(result)
            interior = metrics(quantized[28:-28, 28:-28], hr[28:-28, 28:-28])["psnr"]
            scores[mode] = {**metrics(quantized, hr), "psnr_y32": interior, "view_seconds": seconds[mode]}
        row = {"id": image_id, "lr_shape": list(lr.shape[:2]), **trim,
               "lr_sha256": pair["lr"]["sha256"], "hr_sha256": pair["hr"]["sha256"], "scores": scores}
        details["rows"].append(row)
        write_json(output / "report.json", details)
        print(json.dumps(row, allow_nan=False), flush=True)

    rows = details["rows"]
    rows.sort(key=lambda row: row["id"])
    results = summarize(rows, group_views, modes)
    for mode in modes:
        records = [{**{key: value for key, value in row.items() if key != "scores"}, **row["scores"][mode]} for row in rows]
        with (output / f"{mode}.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)

    def eligible(name):
        result = results[name]
        return (result["mean_gain_vs_d4_db"] >= MIN_GAIN_DB and result["mean_ssim_gain_vs_d4"] >= 0
                and result["psnr_improved_vs_d4"] > len(rows) / 2)

    if valid:
        selected = max((mode for mode in modes[2:] if eligible(mode)),
                       key=lambda mode: results[mode]["mean_gain_vs_d4_db"], default=None)
    summary = {"identity": identity, "split": split, "dataset_manifest_sha256": manifest_sha,
               "required_gain_vs_d4_db": MIN_GAIN_DB, "selected": selected,
               "accepted": None if diagnostic_all else selected is not None and eligible(selected), "modes": results,
               "allocator_peak_bytes_shared_run": ms.runtime.max_memory_allocated(),
               "pool_peak_reserved_bytes_shared_run": ms.runtime.max_memory_reserved(),
               "wall_seconds": time.perf_counter() - started}
    if diagnostic_all:
        summary["diagnostic_scope"] = details["diagnostic_scope"]
    details["complete"] = True
    write_json(output / "report.json", details)
    write_json(output / "summary.json", summary)


def main():
    require_cloud_workspace()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--split", choices=("div2k-valid", "set14"), required=True)
    parser.add_argument("--diagnostic-all", action="store_true",
                        help="Compare every preset on Set14 without selecting a candidate")
    args = parser.parse_args()
    run = args.run_dir.resolve()
    if not run.is_relative_to(WORK):
        raise ValueError("Use persistent cloud work storage")
    evaluate(run, args.split, diagnostic_all=args.diagnostic_all)


if __name__ == "__main__":
    main()
