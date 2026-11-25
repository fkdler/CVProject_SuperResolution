"""Check paired Stage 5 inference artifacts on ModelArts."""

import argparse
import hashlib
from pathlib import Path

from tools.cloud_guard import ROOT, require_cloud_workspace
from tools.experiment import WORK, read_json, write_json
from tools.verify_alignment import errors

BASELINE = "matmul"
CANDIDATE = "matmul_chunked"
ATOL = RTOL = 1e-4


def read_pair(run, suffix):
    baseline, candidate = [read_json(run / f"{backend}_{suffix}" / "report.json")
                           for backend in (BASELINE, CANDIDATE)]
    for report, backend in ((baseline, BASELINE), (candidate, CANDIDATE)):
        environment = report["environment"]
        if (environment["conv_backend"] != backend or environment["mode"] != "pynative"
                or report["checkpoint"]["kind"] != "official_conversion"):
            raise ValueError(f"Unexpected backend, mode or checkpoint in {backend}_{suffix}")
    for key in ("checkpoint", "source_sha256"):
        if baseline[key] != candidate[key]:
            raise ValueError(f"Mismatched {key} in paired {suffix} reports")
    baseline_env = {k: v for k, v in baseline["environment"].items() if k != "conv_backend"}
    candidate_env = {k: v for k, v in candidate["environment"].items() if k != "conv_backend"}
    if baseline_env != candidate_env:
        raise ValueError(f"Mismatched environments in paired {suffix} reports")
    return baseline, candidate


def benchmark(run, plan, h, w):
    import numpy as np

    suffix = f"{h}x{w}"
    baseline, candidate = read_pair(run, suffix)
    arrays = []
    for backend, report in ((BASELINE, baseline), (CANDIDATE, candidate)):
        if (report["input_shape"] != [1, 3, h, w] or report["output_shape"] != [1, 3, h * 4, w * 4]
                or report["parameter_elements"] != 27580719
                or len(report["warmup_ms"]) != plan["warmup"] or len(report["samples_ms"]) != plan["repeats"]
                or not all(t > 0 for t in report["samples_ms"])):
            raise ValueError(f"Unexpected benchmark configuration in {backend}_{suffix}")
        raw = np.load(run / f"{backend}_{suffix}" / "output.npy", allow_pickle=False)
        if (list(raw.shape) != report["output_shape"] or raw.dtype != np.float32
                or hashlib.sha256(raw.tobytes()).hexdigest() != report["output_sha256"]):
            raise ValueError(f"Raw output and report differ in {backend}_{suffix}")
        arrays.append(raw)
    if baseline["input_sha256"] != candidate["input_sha256"]:
        raise ValueError(f"Benchmark inputs differ for {suffix}")
    raw_baseline, raw_candidate = arrays
    summary_keys = ("p50_ms", "p95_ms", "allocator_peak_bytes", "pool_peak_reserved_bytes")
    return {
        "shape_lr": [h, w],
        "checkpoint_sha256": baseline["checkpoint"]["checkpoint_sha256"],
        BASELINE: {key: baseline[key] for key in summary_keys},
        CANDIDATE: {key: candidate[key] for key in summary_keys},
        "raw_fp32": errors(raw_candidate, raw_baseline),
        "raw_allclose": bool(np.allclose(raw_candidate, raw_baseline, atol=ATOL, rtol=RTOL)),
        "allocator_reduction_percent": 100 * (1 - candidate["allocator_peak_bytes"] / baseline["allocator_peak_bytes"]),
        "p50_change_percent": 100 * (candidate["p50_ms"] / baseline["p50_ms"] - 1),
    }


def quality(run):
    baseline, candidate = read_pair(run, "div2k")
    for report in (baseline, candidate):
        if (not report["complete"] or report["scope"] != "full-image" or report["split"] != "div2k-valid"
                or report["protocol"] != {"channel": "BT.601 Y", "crop_border_hr": 4}
                or report["quantization"] != "uint8 before metrics" or len(report["rows"]) != 8):
            raise ValueError("Expected all eight DIV2K validation images with the published protocol")
    for key in ("dataset_manifest_sha256", "evaluation_order", "padding"):
        if baseline[key] != candidate[key]:
            raise ValueError(f"Quality comparison has different {key}")
    rows = []
    for left, right in zip(baseline["rows"], candidate["rows"], strict=True):
        if any(left[key] != right[key] for key in ("id", "lr_sha256", "hr_sha256", "bottom_hr", "right_hr")):
            raise ValueError("Quality comparison contains different images or trims")
        rows.append({"id": left["id"], **{f"delta_{key}": right[key] - left[key] for key in ("psnr", "ssim")}})
    return {
        "dataset_manifest_sha256": baseline["dataset_manifest_sha256"],
        "checkpoint_sha256": baseline["checkpoint"]["checkpoint_sha256"],
        BASELINE: baseline["average"],
        CANDIDATE: candidate["average"],
        "per_image": rows,
    }


def main():
    require_cloud_workspace()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    run = parser.parse_args().run_dir.resolve()
    if not run.is_relative_to(WORK):
        raise ValueError("Audit only run artifacts in persistent work storage")
    plan = read_json(ROOT / "configs/stage5_01_matmul_row_chunks.json")["benchmark"]
    speed = [benchmark(run, plan, *shape) for shape in plan["shapes_lr"]]
    scores = quality(run)
    largest = speed[-1]
    checks = {
        "paired_official_ema": all(row["checkpoint_sha256"] == scores["checkpoint_sha256"] for row in speed),
        "raw_fp32_parity": all(row["raw_allclose"] for row in speed),
        "div2k_per_image_parity": all(abs(row["delta_psnr"]) <= 0.001 and abs(row["delta_ssim"]) <= 1e-5
                                     for row in scores["per_image"]),
        "largest_shape_allocator_reduction_at_least_10_percent": largest["allocator_reduction_percent"] >= 10,
        "largest_shape_p50_increase_at_most_25_percent": largest["p50_change_percent"] <= 25,
    }
    write_json(run / "acceptance.json", {"passed": all(checks.values()), "checks": checks,
                                         "raw_atol": ATOL, "raw_rtol": RTOL, "benchmark": speed, "div2k": scores})
    if not all(checks.values()):
        raise SystemExit("Stage 5 acceptance failed. See acceptance.json")


if __name__ == "__main__":
    main()
