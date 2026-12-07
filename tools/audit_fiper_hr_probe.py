"""Audit the FIPER HR probe and compare it with a completed Stage A control when supplied."""

import argparse
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import statistics

from tools.cloud_guard import ROOT, require_cloud_workspace
from tools.experiment import create_output, read_json, write_json


HEADS = ("concat", "factorized")
WEIGHTS = ("live", "ema")
STEPS = (5500, 6000)
VALID = ("0801", "0814", "0827", "0840", "0853", "0866", "0879", "0892")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checked_evaluation(directory, baseline):
    path = directory / "evaluation/report.json"
    actual = read_json(path)
    if not actual["complete"] or tuple(r["id"] for r in actual["rows"]) != VALID:
        raise ValueError(f"Incomplete historical eight-image report in {directory}")
    for key in ("protocol", "teacher_protocol", "split", "dataset_manifest_sha256", "holdout_manifest_sha256",
                "teacher_checkpoint_sha256", "source_sha256", "execution_source_sha256"):
        if actual[key] != baseline[key]:
            raise ValueError(f"Evaluation provenance differs in {directory}: {key}")
    for left, right in zip(actual["rows"], baseline["rows"], strict=True):
        for field in ("id", "lr_shape", "lr_sha256", "hr_sha256"):
            if left[field] != right[field]:
                raise ValueError(f"Image provenance differs for {left['id']}: {field}")
        for field in ("prediction_sha256", "psnr", "ssim"):
            if left["official"][field] != right["official"][field]:
                raise ValueError(f"Official reference differs for {left['id']}: {field}")
    return actual, sha(path)


def checked_trajectory(directory, fork, evaluation, *, hr_probe):
    if (directory / "workflow.exit").read_text().strip() != "0":
        raise ValueError(f"Incomplete training or evaluation workflow in {directory}")
    previous = read_json(fork / "report.json")
    fork_report = previous
    base_identity = previous["identity"]
    identity = None
    segments, streams = {}, {}
    for end in STEPS:
        start = end - 500
        path = directory / f"step{end}"
        report = read_json(path / "report.json")
        if (report["start_step"], report["completed_steps"], report["paired_batches"],
                report["paired_crops"], report["all_gradients_finite"]) != (start, end, 500, 2000, True):
            raise ValueError(f"Unexpected paired budget in {path}")
        for key in ("training", "execution", "environment", "transfer", "frozen_teacher_sha256", "fixed_samples"):
            if report[key] != fork_report[key]:
                raise ValueError(f"Continuation changes {key} in {path}")
        if hr_probe:
            probe_sha = sha(ROOT / "tools/study_fiper_hr_probe.py")
            expected = {**base_identity, "phase": "ground_truth_hr_probe", "supervision": "ground_truth_rgb_l1",
                        "fork_step": 5000, "fork_report_sha256": sha(fork / "report.json"),
                        "fork_checkpoints": {name: fork_report["artifacts"][name]["state"]["checkpoint_sha256"]
                                             for name in HEADS},
                        "probe_source_sha256": probe_sha}
            if report["identity"] != expected or report["trainer_sha256"] != probe_sha:
                raise ValueError(f"HR probe lineage differs in {path}")
            target = read_json(path / "first-target.json")
            if (target != report["target_audit"] or target["shape"] != [4, 3, 256, 256]
                    or target["dtype"] != "float32" or target["ground_truth_sha256"] == target["teacher_rgb_sha256"]):
                raise ValueError(f"Expected audited, distinct HR and teacher targets in {path}")
        else:
            if report["phase"] != "teacher_warmup" or report["identity"] != base_identity:
                raise ValueError(f"Expected a Stage A teacher continuation in {path}")
        if identity is None:
            identity = report["identity"]
        elif identity != report["identity"]:
            raise ValueError(f"Continuation identity changes in {path}")
        checkpoint_parent = fork if start == 5000 else directory / f"step{start}"
        for name in HEADS:
            restore = report["resumed"][name]
            saved = report["artifacts"][name]
            replay = saved["verified_restore"]
            if (restore["state_tensors_exactly_restored"] != 291 or replay["state_tensors_exactly_restored"] != 291
                    or (restore["completed_steps"], restore["next_sample"]) != (start, start * 4)
                    or (replay["completed_steps"], replay["next_sample"]) != (end, end * 4)
                    or restore["checkpoint_sha256"] != previous["artifacts"][name]["state"]["checkpoint_sha256"]
                    or restore["checkpoint_sha256"] != sha(checkpoint_parent / f"{name}_state.ckpt")
                    or replay["checkpoint_sha256"] != saved["state"]["checkpoint_sha256"]
                    or replay["checkpoint_sha256"] != sha(path / f"{name}_state.ckpt")):
                raise ValueError(f"Checkpoint lineage differs for {path}/{name}")
            for kind in WEIGHTS:
                ck = evaluation["head_checkpoints"][f"{name}_{kind}_{end}"]
                if (ck["step"] != end or ck["weights"] != kind or ck["checkpoint_sha256"] != saved[f"{kind}_sha256"]
                        or ck["checkpoint_sha256"] != sha(path / f"{name}_{kind}.ckpt")):
                    raise ValueError(f"Evaluation checkpoint differs for {path}/{name}/{kind}")
            for step in (start + 1, end):
                ema = report["ema_audit"]["observed_updates"][str(step)][name]
                if ema["tensors_checked"] != 72 or ema["max_abs_error_post_optimizer"] > 2e-7:
                    raise ValueError(f"EMA recurrence differs for {name} at {step}")
        log = path / "train.jsonl"
        rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
        if len(rows) != 500:
            raise ValueError(f"Wrong number of training batches in {path}")
        for step, row in enumerate(rows, start + 1):
            if (row["step"] != step or not re.fullmatch("[0-9a-f]{64}", row["batch_sha256"])
                    or set(row["variants"]) != set(HEADS)
                    or [item["global_sample"] for item in row["samples"]] != list(range((step - 1) * 4, step * 4))):
                raise ValueError(f"Batch provenance differs at {path}/{step}")
            for name, update in row["variants"].items():
                if (update["step"] != step or not update["all_gradients_finite"] or update["gradient_tensors"] != 72
                        or not math.isfinite(update["loss_l1"])
                        or not math.isclose(update["learning_rate"], fork_report["training"]["learning_rate"], rel_tol=1e-7)):
                    raise ValueError(f"Update differs for {path}/{name}/{step}")
                if hr_probe and step == start + 1:
                    check = target["heads"][name]
                    measured = update["loss_l1"]
                    if (measured != check["measured_loss_l1"] or abs(measured - check["expected_hr_rgb_l1"]) > 1e-6
                            or abs(measured - check["alternative_teacher_rgb_l1"]) < 1e-5):
                        raise ValueError(f"First-step RGB L1 does not match HR for {path}/{name}")
        segments[str(end)] = {
            **{key: report[key] for key in ("start_step", "completed_steps", "paired_batches", "paired_crops",
               "resumed", "artifacts", "ema_audit", "training_wall_seconds")},
            "train_log_sha256": sha(log), "unique_train_images": len({s["id"] for row in rows for s in row["samples"]}),
            "warm_pair_p50_seconds": statistics.median(row["paired_seconds"] for row in rows[10:]),
            "warm_shared_patches_per_second": 4 / statistics.mean(row["paired_seconds"] for row in rows[10:]),
            "peak_allocated_gib": report["training_peak_allocated_bytes"] / 2**30,
            "peak_reserved_gib": report["training_peak_reserved_bytes"] / 2**30,
            **({"first_target": target} if hr_probe else {}),
        }
        streams[end] = [(row["step"], row["batch_sha256"], row["samples"]) for row in rows]
        previous = report
    return identity, segments, streams


def difference(current, current_label, reference, reference_label):
    fields = ("psnr", "ssim", "teacher_l1")
    rows = {left["id"]: {key: left[current_label][key] - right[reference_label][key] for key in fields}
            for left, right in zip(current["rows"], reference["rows"], strict=True)}
    values = [row["psnr"] for row in rows.values()]
    return {
        **{f"{key}_mean_delta": statistics.mean(row[key] for row in rows.values()) for key in fields},
        "psnr_median_delta": statistics.median(values), "psnr_better_count": sum(x > 0 for x in values),
        "psnr_mean_delta_without_best": statistics.mean(sorted(values)[:-1]), "per_image": rows,
    }


def audit(args):
    baseline = read_json(args.fork.parent / "evaluation/report.json")
    evaluation, ev_sha = checked_evaluation(args.probe, baseline)
    identity, segments, streams = checked_trajectory(args.probe, args.fork, evaluation, hr_probe=True)
    for line in (args.probe / "fork-original.sha256").read_text().splitlines():
        digest, path = line.split(maxsplit=1)
        if sha(Path(path)) != digest:
            raise ValueError("The shared fork files changed")
    contrasts = {}
    for end in STEPS:
        for kind in WEIGHTS:
            contrasts[f"factorized_vs_concat_{kind}_{end}"] = difference(
                evaluation, f"factorized_{kind}_{end}", evaluation, f"concat_{kind}_{end}"
            )
            for head in HEADS:
                label = f"{head}_{kind}_{end}"
                contrasts[f"{label}_vs_fork"] = difference(evaluation, label, baseline, f"{head}_{kind}_5000")
                if end == 6000:
                    contrasts[f"{label}_vs_5500"] = difference(evaluation, label, evaluation, f"{head}_{kind}_5500")
    times = {key: (args.probe / f"{key}.txt").read_text().strip() for key in ("started", "finished")}
    wall = (datetime.fromisoformat(times["finished"]) - datetime.fromisoformat(times["started"])).total_seconds()
    hbm = re.findall(r"([0-9]+)\s*/\s*32768", (args.probe / "npu-smi-samples.log").read_text())
    output = create_output(args.output)
    result = {
        "complete": True, "identity": identity, "segments": segments, "crop_stream_matches_control": None,
        "timing": {**times, "seconds": wall, "historical_cny": wall * 20.828 / 3600,
                   "peak_hbm_mb": max(map(int, hbm)), "device_hbm_total_mb": 32768,
                   "idle_after": "No running processes found" in (args.probe / "after-npu.log").read_text()},
        "evaluation": {"protocol": evaluation["protocol"], "official_prediction_hash_matches": len(VALID),
                       "sha256": ev_sha, "average": evaluation["average"], "fork_average": baseline["average"],
                       "contrasts": contrasts},
    }
    if args.control is not None:
        control_eval, control_sha = checked_evaluation(args.control, baseline)
        _, control_segments, control_streams = checked_trajectory(
            args.control, args.fork, control_eval, hr_probe=False
        )
        if streams != control_streams:
            raise ValueError("A/B crop bytes or augmentation order differ")
        result["crop_stream_matches_control"] = True
        result["control"] = {
            "matched_batches": sum(map(len, streams.values())), "matched_crops": sum(map(len, streams.values())) * 4,
            "evaluation_sha256": control_sha, "segments": control_segments,
            "B_minus_A": {label: difference(evaluation, label, control_eval, label)
                          for end in STEPS for head in HEADS for kind in WEIGHTS
                          for label in (f"{head}_{kind}_{end}",)},
        }
    write_json(output / "direct-stage-b-probe.json", result)
    shutil.copyfile(args.probe / "evaluation/per-image.csv", output / "direct-stage-b-probe.csv")
    print(json.dumps({
        "timing": result["timing"],
        "performance": {step: {k: part[k] for k in ("warm_pair_p50_seconds", "warm_shared_patches_per_second",
                         "peak_allocated_gib", "peak_reserved_gib")} for step, part in segments.items()},
        "average": evaluation["average"],
        "contrasts": {key: {k: v for k, v in row.items() if k != "per_image"} for key, row in contrasts.items()},
        **({"B_minus_A": {key: {k: v for k, v in row.items() if k != "per_image"}
                         for key, row in result["control"]["B_minus_A"].items()}} if args.control else {}),
    }, indent=2))


def main():
    require_cloud_workspace()
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("probe", "fork", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--control", type=Path)
    audit(parser.parse_args())


if __name__ == "__main__":
    main()
