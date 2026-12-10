"""Audit the paired probe and scan official-to-live DRCT-L weights on ModelArts."""

import argparse
import csv
import fcntl
import hashlib
import json
import math
from pathlib import Path
import statistics
import time

from tools.cloud_guard import require_cloud_workspace
from tools.experiment import OFFICIAL, WORK, evaluation_inputs, load_model, read_json, write_json
from tools.study_full_image_distillation import EVAL_BACKEND, SELECTION
from tools.train_full_image_distillation_probe import ARMS, CONFIG, MANIFEST_SHA256, STEPS

ALPHAS = (0.25, 0.5, 0.75, 1.0)


def audit_training(run):
    from drct_ms.evaluation import file_sha256

    reports, logs = {}, {}
    for arm in ARMS:
        reports[arm] = {}
        logs[arm] = []
        for end in STEPS:
            directory = run / "probe" / arm / f"step{end}"
            path = directory / f"step_{end:06d}.ckpt"
            report = read_json(directory / "report.json")
            identity = report["identity"]
            checkpoint = report["checkpoint"]
            rows = [json.loads(line) for line in (directory / "train.jsonl").read_text(encoding="utf-8").splitlines()]
            if (checkpoint != read_json(path.with_suffix(".json")) or checkpoint["checkpoint_sha256"] != file_sha256(path)
                    or checkpoint["identity"] != identity or checkpoint["completed_steps"] != end
                    or checkpoint["state_tensors"] != 3667 or identity["arm"] != arm or identity["training"] != CONFIG
                    or identity["teacher_manifest_sha256"] != MANIFEST_SHA256 or identity["drop_path_rate"] != 0.0
                    or [row["step"] for row in rows] != list(range(end - 127, end + 1))):
                raise ValueError(f"Incomplete training or checkpoint: {arm}/{end}")
            for row in rows:
                step = row["step"]
                if (not row["all_gradients_finite"] or row["gradient_tensors"] != 916
                        or not math.isfinite(row["loss_mse"]) or row["changed_parameter_tensors"] < 1
                        or [sample["index"] for sample in row["samples"]] != [2*step - 2, 2*step - 1]):
                    raise ValueError(f"Invalid gradient/update/sampler evidence: {arm}/{step}")
            if end == 128:
                if report["resume"] is not None:
                    raise ValueError("The first training segment must start from official weights")
            else:
                first = reports[arm][128]
                resumed = report["resume"]
                if (first["identity"] != identity or resumed["state_tensors_exactly_restored"] != 3667
                        or resumed["completed_steps"] != 128 or resumed["next_sample"] != 256
                        or resumed["checkpoint_sha256"] != first["checkpoint"]["checkpoint_sha256"]
                        or rows[0]["batch_sha256"] != first["next_batch_sha256"]):
                    raise ValueError(f"Resume evidence failed: {arm}")
            reports[arm][end] = report
            logs[arm].extend(rows)
        if {sample["id"] for row in logs[arm] for sample in row["samples"]} != set(identity["train_ids"]):
            raise ValueError(f"Expected the complete frozen training split: {arm}")
    first, second = [reports[arm][256]["identity"] for arm in ARMS]
    if ({**first, "arm": ARMS[1]} != second or len(set(first["train_ids"])) != 200
            or any(a[key] != b[key] for a, b in zip(*(logs[arm] for arm in ARMS), strict=True)
                   for key in ("batch_sha256", "samples"))):
        raise ValueError("Paired training inputs or provenance differ")
    return reports


def install_weights(ms, parameters, official, checkpoint, branch, alpha):
    import numpy as np

    expected = {f"{branch}.{name}" for name in parameters}
    if checkpoint is not None and expected != {k for k in checkpoint if k.startswith(branch + ".")}:
        raise ValueError(f"Checkpoint does not exactly cover {branch} weights")
    digest = hashlib.sha256()
    for name, parameter in parameters.items():
        value = official[name]
        if checkpoint is not None:
            update = checkpoint[f"{branch}.{name}"]
            if update.shape != parameter.shape or update.dtype != parameter.dtype:
                raise ValueError(f"Checkpoint weight shape/dtype differs: {name}")
            update = update.asnumpy()
            value = update if alpha == 1.0 else np.float32(1.0 - alpha) * value + np.float32(alpha) * update
        if not np.isfinite(value).all():
            raise ValueError(f"Nonfinite installed weight: {name}")
        parameter.set_data(ms.Tensor(value, dtype=parameter.dtype))
        actual = parameter.asnumpy()
        if not np.array_equal(value, actual):
            raise ValueError(f"Weight readback mismatch: {name}")
        digest.update(name.encode("utf-8") + b"\0")
        digest.update(actual.tobytes())
    return digest.hexdigest()


def evaluate_weights(ms, model, output, identity, pairs, read_pair):
    from drct_ms.evaluation import (input_from_bgr, metrics, reflect_pad_to_window, to_bgr_uint8, unpad_output)

    if output.exists():
        previous = read_json(output)
        if previous["identity"] != identity:
            raise ValueError(f"Evaluation identity mismatch: {output}")
        return previous
    rows = []
    started = time.perf_counter()
    for pair in pairs:
        image_id = pair["id"]
        lr, hr, _ = read_pair(image_id)
        padded, original = reflect_pad_to_window(input_from_bgr(lr), model.window_size)
        result = to_bgr_uint8(unpad_output(model(ms.Tensor(padded, ms.float32)).asnumpy(), original))
        rows.append({"id": image_id, "lr_sha256": pair["lr"]["sha256"], "hr_sha256": pair["hr"]["sha256"],
                     "prediction_sha256": hashlib.sha256(result.tobytes()).hexdigest(), **metrics(result, hr)})
    rows.sort(key=lambda row: row["id"])
    report = {"identity": identity, "rows": rows, "wall_seconds": time.perf_counter() - started}
    write_json(output, report)
    print(f'{output.stem} mean={statistics.mean(row["psnr"] for row in rows):.8f} dB', flush=True)
    return report


def check_baseline(report, history, dataset_sha):
    keys = ("id", "lr_sha256", "hr_sha256")
    if (not history["complete"] or history["dataset_manifest_sha256"] != dataset_sha
            or history["environment"]["conv_backend"] != EVAL_BACKEND
            or history["self_ensemble"]["mode"] != "single"
            or history["protocol"] != {"channel": "BT.601 Y", "crop_border_hr": 4}):
        raise ValueError("Historical official report has a different evaluation protocol")
    for actual, expected in zip(report["rows"], history["rows"], strict=True):
        if (any(actual[k] != expected[k] for k in keys)
                or any(abs(actual[k] - expected[k]) > 1e-8 for k in ("psnr", "ssim"))):
            raise ValueError(f"Static official scores did not reproduce for {actual['id']}")


def summarize(run, reports, evaluations, elapsed):
    official = evaluations["official"]["rows"]
    rows, scores = [], {}
    for label, report in evaluations.items():
        changes = []
        for candidate, baseline in zip(report["rows"], official, strict=True):
            if any(candidate[key] != baseline[key] for key in ("id", "lr_sha256", "hr_sha256")):
                raise ValueError(f"Evaluation inputs differ: {label}/{candidate['id']}")
            delta = candidate["psnr"] - baseline["psnr"]
            changes.append(delta)
            rows.append({"candidate": label, "id": candidate["id"], "psnr": candidate["psnr"],
                         "ssim": candidate["ssim"], "delta_psnr": delta,
                         "delta_ssim": candidate["ssim"] - baseline["ssim"], "prediction_sha256": candidate["prediction_sha256"]})
        scores[label] = {"identity": report["identity"], "mean_psnr": statistics.mean(row["psnr"] for row in report["rows"]),
                         "mean_ssim": statistics.mean(row["ssim"] for row in report["rows"]),
                         "mean_delta_psnr": statistics.mean(changes), "median_delta_psnr": statistics.median(changes),
                         "improved_images": sum(delta > 0 for delta in changes),
                         "mean_delta_without_best_image": (sum(changes) - max(changes)) / (len(changes) - 1),
                         "mean_delta_without_0892": statistics.mean(delta for row, delta in zip(official, changes)
                                                                      if row["id"] != "0892")}
    best_by_arm = {arm: max((f"{arm}-alpha{alpha:g}" for alpha in ALPHAS), key=lambda key: scores[key]["mean_psnr"])
                   for arm in ARMS}
    best = max(best_by_arm.values(), key=lambda key: scores[key]["mean_psnr"])
    signal = scores[best]
    with (run / "slice3-per-image.csv.part").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (run / "slice3-per-image.csv.part").replace(run / "slice3-per-image.csv")
    write_json(run / "slice3-summary.json", {"paired_updates": 256, "paired_crops": 512, "validation_images": 8,
               "evaluation_seconds_this_invocation": elapsed, "best_nonzero_by_arm": best_by_arm, "best_nonzero": best,
               "positive_signal_vs_official": (signal["mean_delta_psnr"] >= 0.01 and signal["improved_images"] >= 5
                                               and signal["mean_delta_without_best_image"] > 0), "scores": scores,
               "training": {arm: {step: {key: report[key] for key in ("resume", "peak_allocated_bytes",
                            "steady_step_median_seconds", "command_wall_seconds")} for step, report in reports[arm].items()}
                            for arm in ARMS}})


def evaluate(args):
    from drct_ms.evaluation import file_sha256

    started = time.perf_counter()
    reports = audit_training(args.run)
    pairs, dataset_sha, read_pair = evaluation_inputs("div2k-valid", args.dataset, SELECTION)
    reference = reports[ARMS[0]][256]["identity"]
    if len(pairs) != 8 or dataset_sha != reference["dataset_manifest_sha256"]:
        raise ValueError("Expected the historical eight DIV2K validation images")
    ms, model, info = load_model(OFFICIAL, "pynative", 0, EVAL_BACKEND)
    if info["checkpoint_sha256"] != reference["official_ema_sha256"]:
        raise ValueError("Official interpolation endpoint does not match training")
    model.set_train(False)
    parameters = model.parameters_dict()
    official = {name: param.asnumpy().copy() for name, param in parameters.items()}
    directory = args.run / "probe" / "evaluations"
    directory.mkdir(exist_ok=True)
    common = {"official_sha256": info["checkpoint_sha256"], "dataset_manifest_sha256": dataset_sha,
              "conv_backend": EVAL_BACKEND, "protocol": "uint8 BT.601 Y / HR shave4 / single",
              "evaluation_source_sha256": file_sha256(__file__)}
    evaluations = {}

    def score(label, checkpoint=None, checkpoint_sha=None, branch="model", alpha=0.0):
        digest = install_weights(ms, parameters, official, checkpoint, branch, alpha)
        identity = {**common, "training_state_sha256": checkpoint_sha, "weights_sha256": digest,
                    "branch": branch if checkpoint is not None else "official", "alpha": alpha if branch == "model" else None}
        evaluations[label] = evaluate_weights(ms, model, directory / f"{label}.json", identity, pairs, read_pair)

    score("official")
    check_baseline(evaluations["official"], read_json(args.history), dataset_sha)
    for arm in ARMS:
        path = args.run / "probe" / arm / "step256" / "step_000256.ckpt"
        checkpoint = ms.load_checkpoint(str(path))
        sha = reports[arm][256]["checkpoint"]["checkpoint_sha256"]
        for alpha in ALPHAS:
            score(f"{arm}-alpha{alpha:g}", checkpoint, sha, alpha=alpha)
        score(f"{arm}-ema", checkpoint, sha, branch="ema", alpha=1.0)
        del checkpoint
    summarize(args.run, reports, evaluations, time.perf_counter() - started)


def main():
    require_cloud_workspace()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--history", type=Path, required=True)
    args = parser.parse_args()
    args.run = args.run.resolve()
    if not args.run.is_relative_to(WORK) or args.run == WORK:
        raise ValueError("Use a persistent work subdirectory")
    with (args.run / "command.lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        evaluate(args)


if __name__ == "__main__":
    main()
