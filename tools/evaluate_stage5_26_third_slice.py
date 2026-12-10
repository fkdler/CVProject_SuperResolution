"""Audit matched Stage 5 round 26 runs and evaluate the historical eight DIV2K images."""

import argparse
from collections import Counter
import csv
import fcntl
import math
from pathlib import Path
import statistics
import time

from tools.cloud_guard import require_cloud_workspace

require_cloud_workspace()

from tools.evaluate_full_image_distillation_probe import check_baseline, evaluate_weights, install_weights
from tools.experiment import OFFICIAL, evaluation_inputs, load_model, read_json, write_json
from tools.pack_lsdir_stage5_26 import file_digest
from tools.stage5_26_lsdir_data import work_path
from tools.study_full_image_distillation import EVAL_BACKEND, SELECTION
from tools.train_stage5_26_third_slice import (ARMS, CONFIG, SEGMENTS, checked_state, log_rows, state_file,
                                              training_inputs)

ALPHAS = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)


def audit(run, dataset, end):
    reports, all_samples = {}, {}
    for arm in ARMS:
        _, _, identity = training_inputs(run, dataset, arm)
        root = run / "slice3" / arm
        reports[arm], all_samples[arm] = {}, []
        for step in SEGMENTS:
            if step > end:
                break
            report = checked_state(root, step, identity)
            previous = step - 256
            log = root / report["training_log"]
            rows = log_rows(log)
            if (file_digest(log) != report["training_log_sha256"] or report["segment_start"] != previous + 1
                    or [row["step"] for row in rows] != list(range(previous + 1, step + 1))):
                raise ValueError(f"Training log integrity failure: {arm}/{step}")
            if previous:
                prior = reports[arm][previous]
                restored = report["segment_resume"]
                if (restored["state"]["state_tensors_exactly_restored"] != 3667
                        or restored["state"]["completed_steps"] != previous
                        or restored["state"]["checkpoint_sha256"] != prior["checkpoint"]["checkpoint_sha256"]
                        or restored["first_batch"] != rows[0]["batch"]
                        or restored["first_batch"] != prior["next_batch"]):
                    raise ValueError(f"Cross-process training recovery failed: {arm}")
            elif report["segment_resume"] is not None:
                raise ValueError(f"Initial arm did not start from the official EMA: {arm}")
            for row in rows:
                first = CONFIG["batch_size"] * (row["step"] - 1)
                samples = row["batch"]["samples"]
                if (not row["all_gradients_finite"] or row["gradient_tensors"] != 916 or row["changed_parameter_tensors"] < 1
                        or not math.isfinite(row["loss_mse"])
                        or [s["global_sample"] for s in samples] != list(range(first, first + CONFIG["batch_size"]))):
                    raise ValueError(f"Invalid update/sampler evidence: {arm}/{row['step']}")
                all_samples[arm].extend(samples)
            reports[arm][step] = report
    a, b = (all_samples[arm] for arm in ARMS)
    for index, (control, mixture) in enumerate(zip(a, b, strict=True)):
        if control["dataset"] != "DIV2K" or mixture["dataset"] != ("DIV2K" if index % 5 == 4 else "LSDIR"):
            raise ValueError(f"Dataset allocation differs at sample {index}")
        if index % 5 == 4 and control != mixture:
            raise ValueError(f"Shared DIV2K anchor bytes or coordinates differ at sample {index}")
    counts = {arm: dict(Counter(sample["dataset"] for sample in all_samples[arm])) for arm in ARMS}
    return reports, counts


def comparison(candidate, reference):
    by_id = {}
    for a, b in zip(candidate["rows"], reference["rows"], strict=True):
        if any(a[key] != b[key] for key in ("id", "hr_sha256", "lr_sha256")):
            raise ValueError(f"Historical validation inputs differ: {a['id']}")
        by_id[a["id"]] = a["psnr"] - b["psnr"]
    largest = max(by_id, key=by_id.get)
    return {"mean_delta_psnr": statistics.mean(by_id.values()),
            "improved_images": sum(delta > 0 for delta in by_id.values()),
            "top_gain_image": largest,
            "mean_delta_without_largest": statistics.mean(value for image, value in by_id.items() if image != largest),
            "mean_delta_without_0892": statistics.mean(value for image, value in by_id.items() if image != "0892"),
            "per_image_delta_psnr": by_id}


def summarize(args, reports, counts, evaluations, elapsed):
    official = evaluations["official"]
    scores = {label: {"mean_psnr": statistics.mean(row["psnr"] for row in report["rows"]),
                      "mean_ssim": statistics.mean(row["ssim"] for row in report["rows"]),
                      "vs_official": comparison(report, official)}
              for label, report in evaluations.items()}
    results = {"step": args.step, "validation_images": [row["id"] for row in official["rows"]],
               "training": {arm: {step: {k: report[k] for k in ("checkpoint", "segment_resume",
                            "steady_step_seconds", "wall_seconds", "peak_allocated_bytes", "peak_reserved_bytes")}
                            for step, report in reports[arm].items()} for arm in ARMS},
               "sample_counts": counts, "shared_div2k_anchors": counts["B"]["DIV2K"],
               "evaluation_seconds": elapsed, "scores": scores}
    if args.step == 512:
        best = {arm: max((alpha_label(arm, alpha) for alpha in ALPHAS), key=lambda key: scores[key]["mean_psnr"])
                for arm in ARMS}
        vs_official = scores[best["B"]]["vs_official"]
        vs_a = comparison(evaluations[best["B"]], evaluations[best["A"]])
        criteria = {"delta_vs_official_at_least_0_01": vs_official["mean_delta_psnr"] >= 0.01,
                    "delta_vs_a_at_least_0_005": vs_a["mean_delta_psnr"] >= 0.005,
                    "improves_5_images_vs_each": min(vs_official["improved_images"], vs_a["improved_images"]) >= 5,
                    "positive_without_largest_vs_each": min(vs_official["mean_delta_without_largest"],
                                                            vs_a["mean_delta_without_largest"]) > 0,
                    "positive_without_0892_vs_each": min(vs_official["mean_delta_without_0892"],
                                                         vs_a["mean_delta_without_0892"]) > 0,
                    "ssim_at_least_official": scores[best["B"]]["mean_ssim"] >= scores["official"]["mean_ssim"]}
        results.update(best_by_arm=best, best_b_vs_a=vs_a, criteria=criteria, promote=all(criteria.values()))
    rows = [{"candidate": label, **row, "delta_psnr": scores[label]["vs_official"]["per_image_delta_psnr"][row["id"]]}
            for label, report in evaluations.items() for row in report["rows"]]
    root = args.run / "slice3"
    table = root / f"step{args.step}-per-image.csv"
    part = table.with_suffix(".csv.part")
    with part.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    part.replace(table)
    write_json(root / f"step{args.step}-evaluation.json", results)


def alpha_label(arm, alpha):
    return "official" if alpha == 0 else f"step512-{arm}-alpha{alpha:g}"


def evaluate(args):
    started = time.perf_counter()
    reports, counts = audit(args.run, args.dataset, args.step)
    pairs, dataset_sha, reader = evaluation_inputs("div2k-valid", args.dataset, SELECTION)
    if len(pairs) != 8 or dataset_sha != reports["A"][args.step]["checkpoint"]["identity"]["dataset_manifest_sha256"]:
        raise ValueError("Expected the historical eight DIV2K validation images")
    ms, model, info = load_model(OFFICIAL, "pynative", 0, EVAL_BACKEND)
    history = read_json(args.history)
    if (info["checkpoint_sha256"] != reports["A"][args.step]["checkpoint"]["identity"]["official_ema_sha256"]
            or info["checkpoint_sha256"] != history["checkpoint"]["checkpoint_sha256"]):
        raise ValueError("Official EMA evaluation endpoint differs from the reference")
    parameters = model.parameters_dict()
    official = {name: param.asnumpy().copy() for name, param in parameters.items()}
    directory = args.run / "slice3" / "evaluations"
    directory.mkdir(exist_ok=True)
    common = {"official_sha256": info["checkpoint_sha256"], "dataset_manifest_sha256": dataset_sha,
              "conv_backend": EVAL_BACKEND, "protocol": "uint8 BT.601 Y / HR shave4 / single",
              "evaluation_source_sha256": file_digest(Path(__file__))}
    evaluations = {}

    def evaluate_candidate(label, checkpoint=None, checkpoint_sha=None, branch="model", alpha=0):
        digest = install_weights(ms, parameters, official, checkpoint, branch, alpha)
        identity = {**common, "training_state_sha256": checkpoint_sha, "weights_sha256": digest,
                    "branch": branch if checkpoint is not None else "official", "alpha": alpha if branch == "model" else None}
        evaluations[label] = evaluate_weights(ms, model, directory / f"{label}.json", identity, pairs, reader)

    evaluate_candidate("official")
    check_baseline(evaluations["official"], history, dataset_sha)
    for arm in ARMS:
        path = state_file(args.run / "slice3" / arm, args.step)
        checkpoint = ms.load_checkpoint(str(path))
        sha = reports[arm][args.step]["checkpoint"]["checkpoint_sha256"]
        candidates = (("live", "model", 1.0), ("ema", "ema", 1.0)) if args.step == 256 else (
            (f"alpha{alpha:g}", "model", alpha) for alpha in ALPHAS[1:])
        for label, branch, alpha in candidates:
            evaluate_candidate(f"step{args.step}-{arm}-{label}", checkpoint, sha, branch, alpha)
        del checkpoint
    summarize(args, reports, counts, evaluations, time.perf_counter() - started)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--history", required=True, type=Path)
    parser.add_argument("--step", required=True, type=int, choices=SEGMENTS)
    args = parser.parse_args()
    args.run, args.dataset, args.history = map(work_path, (args.run, args.dataset, args.history))
    with (args.run / "slice3-device.lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        evaluate(args)


if __name__ == "__main__":
    main()
