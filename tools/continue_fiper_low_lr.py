"""Continue only the Stage C factorized teacher arm with a lower head learning rate."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median
import time

from tools.cloud_guard import require_cloud_workspace
from tools.continue_fiper_direct import optimized_heads, read_run
from tools.experiment import OFFICIAL, batch_hash, create_output, environment, parameter_digest, read_json, write_json
from tools.study_fiper_direct import BACKEND, PLAN, build_head, paired_diagnostics, paired_heads
from tools.study_fiper_projection import (
    FORK_STEP, KINDS, PROJECTION_RATE, VALID_IMAGES, ProjectionPair, compare_targets, context, diagnostic_models,
    frozen_targets, new_projection, restore_pair, save_pair,
)


VARIANT = "factorized"
START = 10000
CHECKPOINTS = (10500, 11000)
HEAD_RATE = 2e-5
SOURCE_REPORT_SHA = "6dea7c061cf3266f2019b90e74abd9f7b77df46c6851b330cba496c830b462e1"
BASELINE_SHA = "c66e91b8ffdaf08f3c8d0cebb2c7a907d03830e81e9adf71e6847f12b00ab949"


def study_context(args):
    from drct_ms.checkpoint import sha256

    ms, teacher, plan, dataset, fork, original_identity, _ = context(args)
    parent = read_run(args.step_10000)
    if (parent["identity"] != original_identity or parent["training"] != plan["training"]
            or parent["completed_steps"] != START or sha256(args.step_10000 / "report.json") != SOURCE_REPORT_SHA):
        raise ValueError("Expected the audited teacher arm at step 10000")
    identity = {
        "phase": "factorized_teacher_lower_head_lr", "parent": original_identity, "parent_report_sha256": SOURCE_REPORT_SHA,
        "parent_step": START, "head_lr_before": plan["training"]["learning_rate"], "head_lr": HEAD_RATE,
        "projection_lr": PROJECTION_RATE, "trainer_sha256": sha256(__file__),
    }
    return ms, teacher, plan, dataset, fork, parent, identity


def learning_rates(pair):
    return {name: float(trainer.optimizer.get_lr().asnumpy().reshape(-1)[0])
            for name, trainer in pair.groups.items()}


def verify_rates(pair, head_rate):
    actual = learning_rates(pair)
    for name, expected in (("head", head_rate), ("projection", PROJECTION_RATE)):
        if not math.isclose(actual[name], expected, rel_tol=1e-6):
            raise AssertionError(f"Unexpected effective {name} learning rate: {actual[name]}")
    return actual


def train(args):
    import numpy as np
    from drct_ms.checkpoint import sha256

    ms, teacher, plan, dataset, fork, parent, identity = study_context(args)
    original = plan["training"]
    config = {**original, "learning_rate": HEAD_RATE}
    previous_path = args.resume or args.step_10000
    previous = read_run(args.resume) if args.resume else parent
    start = previous["completed_steps"]
    if args.resume:
        if (previous["identity"], previous["training"], start, args.until_step) != (
                identity, config, CHECKPOINTS[0], CHECKPOINTS[1]):
            raise ValueError("The second segment must resume this experiment at 10500")
    elif args.until_step != CHECKPOINTS[0]:
        raise ValueError("The first segment must end at 10500")
    initialized_head = paired_heads(ms, plan, plan["capacity"]["train_chunk_rows"])[VARIANT]
    head = optimized_heads({VARIANT: initialized_head}, plan)[VARIANT]
    pair = ProjectionPair(ms, head, new_projection(ms, teacher.conv_before_upsample),
                          config if args.resume else original)
    source_paths = [args.step_10000 / "report.json"]
    for name in pair.groups:
        source_paths.extend(args.step_10000 / f"{VARIANT}_{name}_state{suffix}" for suffix in (".ckpt", ".json"))
    source_digests = {str(path): sha256(path) for path in source_paths}
    restored = restore_pair(args, VARIANT, pair, fork, previous, previous_path)
    if (restored["head"]["state_tensors_exactly_restored"], restored["projection"]["state_tensors_exactly_restored"],
            restored["head"]["next_sample"], pair.projection.step) != (291, 11, start * config["batch_size"],
                                                                      start - FORK_STEP):
        raise AssertionError("Both optimizer groups must restore all state and counters")
    rates_before = verify_rates(pair, HEAD_RATE if args.resume else original["learning_rate"])
    if not args.resume:
        # The schedule value is a scalar Tensor outside the checkpoint state. Keep
        # the restored Adam object, including its moments and bias-correction powers.
        pair.head.schedule.initial = ms.Tensor(HEAD_RATE, ms.float32)
        pair.head.config = config
    rates_after = verify_rates(pair, HEAD_RATE)

    fixed_lr, fixed_hr, fixed_samples = dataset.batch(0, config)
    fixed_x, fixed_target = frozen_targets(ms, teacher, fixed_lr)
    fixed_rgb = fixed_target.asnumpy()
    teacher_digest = parameter_digest(teacher)
    if teacher_digest != fork["frozen_teacher_sha256"] or fixed_samples != fork["fixed_samples"]:
        raise AssertionError("Fixed crops or teacher differ from Stage A")

    def diagnostics():
        return {VARIANT: {
            kind: paired_diagnostics(ms, model, projection(fixed_x).asnumpy(), fixed_rgb, fixed_hr)
            for kind, projection, model in diagnostic_models(ms, plan, teacher, VARIANT, pair)}}

    before = diagnostics()
    for kind in KINDS:
        if abs(before[VARIANT][kind]["teacher_l1"] - previous["diagnostics_after"][VARIANT][kind]["teacher_l1"]) > 1e-7:
            raise AssertionError(f"Restored fixed-crop result differs for {kind}")
    output = create_output(args.output)
    times = []
    batch = config["batch_size"]
    ms.runtime.synchronize()
    ms.runtime.reset_peak_memory_stats()
    began = time.perf_counter()
    with ThreadPoolExecutor(max_workers=1) as pool, (output / "train.jsonl").open("w", encoding="utf-8") as log:
        upcoming = pool.submit(dataset.batch, start, config)
        for step in range(start + 1, args.until_step + 1):
            step_started = time.perf_counter()
            lr, hr, samples = upcoming.result()
            if step < args.until_step:
                upcoming = pool.submit(dataset.batch, step, config)
            if [sample["global_sample"] for sample in samples] != list(range((step - 1) * batch, step * batch)):
                raise AssertionError("The resumed crop sequence is discontinuous")
            x, target = frozen_targets(ms, teacher, lr)
            first = step == start + 1
            observed = first or step == args.until_step
            target_audit = compare_targets(ms, {VARIANT: pair}, x, target, hr, "teacher") if first else None
            rates = verify_rates(pair, HEAD_RATE) if observed else None
            update = pair.update(x, target, observed)
            if observed:
                if update["gradient_tensors"] != 74 or any(
                        max(value["update_max_abs"] for value in group["parameters"].values()) <= 0
                        for group in update["audit"].values()):
                    raise AssertionError("Each group must have finite gradients and update parameters")
            if target_audit:
                expected = target_audit["heads"][VARIANT]["rgb_l1"]
                if (abs(update["loss_l1"] - expected["teacher"]) > 1e-6
                        or abs(update["loss_l1"] - expected["hr"]) < 1e-5):
                    raise AssertionError("First resumed loss does not match the teacher objective")
            ms.runtime.synchronize()
            times.append(time.perf_counter() - step_started)
            row = {"step": step, "samples": samples, "batch_sha256": batch_hash((lr, hr)),
                   "step_seconds": times[-1], "learning_rates": rates, "target_audit": target_audit, "update": update}
            log.write(json.dumps(row, allow_nan=False) + "\n")
            log.flush()
            if observed or step % 32 == 0:
                print(f"step {step}  {times[-1]:.3f} seconds", flush=True)
    seconds = time.perf_counter() - began
    peaks = {"allocated": ms.runtime.max_memory_allocated(), "reserved": ms.runtime.max_memory_reserved()}
    if (parameter_digest(teacher) != teacher_digest
            or not np.array_equal(frozen_targets(ms, teacher, fixed_lr)[1].asnumpy(), fixed_rgb)):
        raise AssertionError("Frozen teacher changed while training")
    if any(sha256(path) != digest for path, digest in source_digests.items()):
        raise AssertionError("The original 10000-step state changed")
    saved = save_pair(ms, output, VARIANT, pair, identity, plan, teacher)
    write_json(output / "report.json", {
        "identity": identity, "start_step": start, "completed_steps": args.until_step, "training": config,
        "environment": environment(ms, "pynative", BACKEND), "source_digests": source_digests,
        "resumed": restored, "rates_before": rates_before, "rates_after": rates_after,
        "frozen_teacher_sha256": teacher_digest, "training_seconds": seconds, "warm_p50_seconds": median(times[20:]),
        "training_peak_bytes": peaks, "diagnostics_before": before, "diagnostics_after": diagnostics(),
        "artifacts": {VARIANT: saved}, "train_log_sha256": sha256(output / "train.jsonl"),
    })


def evaluate(args):
    import numpy as np
    from drct_ms.checkpoint import load_checkpoint_strict, sha256
    from drct_ms.evaluation import input_from_bgr, metrics, reflect_pad_to_window, to_bgr_uint8, unpad_output
    from tools.fetch_set14 import png_header

    ms, teacher, plan, dataset, _, parent, identity = study_context(args)
    baseline = read_json(args.baseline)
    if (not baseline["complete"] or not baseline["official_exact"] or baseline["identity"] != parent["identity"]
            or sha256(args.baseline) != BASELINE_SHA or tuple(row["id"] for row in baseline["rows"]) != VALID_IMAGES
            or tuple(pair["id"] for pair in dataset.valid_pairs) != VALID_IMAGES):
        raise ValueError("Use the audited teacher baseline and the historical eight")
    previous = {row["id"]: row for row in baseline["rows"]}
    models, hashes = {}, {}
    for step, directory in zip(CHECKPOINTS, args.checkpoints, strict=True):
        report = read_run(directory)
        if report["identity"] != identity or report["completed_steps"] != step:
            raise ValueError(f"Unexpected low-learning-rate checkpoint at {directory}")
        for kind in KINDS:
            head = build_head(plan, VARIANT, plan["capacity"]["eval_chunk_rows"])
            projection = new_projection(ms, teacher.conv_before_upsample)
            label = f"{kind}_{step}"
            hashes[label] = {}
            for name, model in (("head", head), ("projection", projection)):
                path = directory / f"{VARIANT}_{name}_{kind}.ckpt"
                digest = sha256(path)
                if report["artifacts"][VARIANT][name][f"{kind}_sha256"] != digest:
                    raise ValueError(f"Inference weights changed: {path}")
                load_checkpoint_strict(model, path)
                model.set_train(False)
                hashes[label][name] = digest
            models[label] = (projection, head)

    def padded_area(pair):
        dims = png_header(dataset.paths[pair["id"]][0])
        return ((dims["height"] + 15) // 16) * ((dims["width"] + 15) // 16)

    output = create_output(args.output)
    rows = []
    began = time.perf_counter()
    ms.runtime.reset_peak_memory_stats()
    for pair in sorted(dataset.valid_pairs, key=padded_area, reverse=True):
        key = pair["id"]
        lr, hr, _ = dataset.read_pair(key)
        if any(pair[role]["sha256"] != previous[key][f"{role}_sha256"] for role in ("lr", "hr")):
            raise AssertionError(f"Historical input changed for {key}")
        padded, layout = reflect_pad_to_window(input_from_bgr(lr), 16)
        x, rgb = frozen_targets(ms, teacher, padded)
        target = unpad_output(rgb.asnumpy(), layout)
        e0 = to_bgr_uint8(target)
        official = {**metrics(e0, hr), "prediction_sha256": hashlib.sha256(e0.tobytes()).hexdigest()}
        if official != previous[key]["official"]:
            raise AssertionError(f"Historical official result differs for {key}")
        weights = {f"{kind}_{START}": {metric: previous[key][f"{VARIANT}_{kind}_{START}"][metric]
                                     for metric in ("psnr", "ssim", "teacher_l1")} for kind in KINDS}
        for label, (projection, head) in models.items():
            rgb = unpad_output(head(projection(x)).asnumpy(), layout)
            weights[label] = {**metrics(to_bgr_uint8(rgb), hr),
                              "teacher_l1": float(np.mean(np.abs(rgb - target), dtype=np.float64))}
        rows.append({"id": key, "official": official, "weights": weights,
                     "input_hashes": {role: pair[role]["sha256"] for role in ("lr", "hr")}})
        print(f"evaluated {key}", flush=True)
        write_json(output / "partial.json", {"rows": rows})
    rows.sort(key=lambda row: row["id"])

    def summarize(label, kind):
        original_label = f"{kind}_{START}"
        scores = [row["weights"][label] for row in rows]
        deltas = [row["weights"][label]["psnr"] - row["weights"][original_label]["psnr"] for row in rows]
        other_scores = [row["weights"][label]["psnr"] for row in rows if row["id"] != "0892"]
        other_deltas = [row["weights"][label]["psnr"] - row["weights"][original_label]["psnr"]
                        for row in rows if row["id"] != "0892"]
        return {**{metric: mean(score[metric] for score in scores) for metric in ("psnr", "ssim", "teacher_l1")},
                "improved_images": sum(delta > 0 for delta in deltas), "delta_psnr": mean(deltas),
                "psnr_0892": rows[-1]["weights"][label]["psnr"], "psnr_other_seven": mean(other_scores),
                "delta_psnr_other_seven": mean(other_deltas)}

    summary = {f"{kind}_{step}": summarize(f"{kind}_{step}", kind)
               for step in (START, *CHECKPOINTS) for kind in KINDS}
    early, final = (summary[f"ema_{step}"] for step in CHECKPOINTS)
    passed = (0 < early["delta_psnr"] < final["delta_psnr"] and final["delta_psnr"] >= 0.01
              and final["improved_images"] >= 5 and final["delta_psnr_other_seven"] > 0)
    write_json(output / "report.json", {
        "complete": True, "identity": identity, "protocol": baseline["protocol"],
        "teacher_protocol": baseline["teacher_protocol"], "baseline_sha256": BASELINE_SHA, "checkpoints": hashes,
        "official_exact": True, "official_mean_psnr": mean(row["official"]["psnr"] for row in rows),
        "rows": rows, "summary": summary, "passes_planned_ema_gate": passed,
        "wall_seconds": time.perf_counter() - began,
        "peak_bytes": {"allocated": ms.runtime.max_memory_allocated(), "reserved": ms.runtime.max_memory_reserved()},
    })
    with (output / "per-image.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("id", "weights", "y_psnr", "y_ssim", "teacher_rgb_l1", "delta_y_psnr_vs_10000"))
        for row in rows:
            for step in (START, *CHECKPOINTS):
                for kind in KINDS:
                    label = f"{kind}_{step}"
                    score = row["weights"][label]
                    writer.writerow((row["id"], label, score["psnr"], score["ssim"], score["teacher_l1"],
                                     score["psnr"] - row["weights"][f"{kind}_{START}"]["psnr"]))


def main():
    require_cloud_workspace()
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    for name, action in (("train", train), ("evaluate", evaluate)):
        command = commands.add_parser(name)
        command.set_defaults(action=action, supervision="teacher")
        command.add_argument("--plan", type=Path, default=PLAN)
        command.add_argument("--pretrained", type=Path, default=OFFICIAL)
        for flag in ("dataset", "holdout-manifest", "parity-report", "output", "fork", "branch-from", "step-10000"):
            command.add_argument(f"--{flag}", type=Path, required=True)
        if name == "train":
            command.add_argument("--resume", type=Path)
            command.add_argument("--until-step", required=True, type=int, choices=CHECKPOINTS)
        else:
            command.add_argument("--baseline", required=True, type=Path)
            command.add_argument("--checkpoints", required=True, type=Path, nargs=2)
    args = parser.parse_args()
    args.action(args)


if __name__ == "__main__":
    main()
