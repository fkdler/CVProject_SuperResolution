"""Audit the Stage C engineering gate and the paired frozen/adapted FIPER screen."""

import argparse
import csv
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import re
import statistics

from tools.cloud_guard import require_cloud_workspace
from tools.experiment import read_json, write_json


HEADS = ("concat", "factorized")
KINDS = ("live", "ema")
STEPS = (8500, 9000)
IMAGES = ("0801", "0814", "0827", "0840", "0853", "0866", "0879", "0892")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def seconds(directory):
    times = [(directory / f"{name}.txt").read_text().strip() for name in ("started", "finished")]
    return (datetime.fromisoformat(times[1]) - datetime.fromisoformat(times[0])).total_seconds()


def rows_for(directory, start, end, *, adapted):
    rows = [json.loads(line) for line in (directory / "train.jsonl").read_text().splitlines()]
    if len(rows) != end - start:
        raise ValueError(f"Unexpected number of updates in {directory}")
    for step, row in enumerate(rows, start + 1):
        if (row["step"] != step or tuple(row["variants"]) != HEADS
                or [s["global_sample"] for s in row["samples"]] != list(range((step - 1) * 4, step * 4))):
            raise ValueError(f"Incorrect batch at step {step}: {directory}")
        for update in row["variants"].values():
            if not math.isfinite(update["loss_l1"]):
                raise ValueError(f"Nonfinite loss at step {step}")
            if adapted:
                if (update["head_step"], update["projection_step"], update["gradient_tensors"]) != (step, step - 8000, 74):
                    raise ValueError(f"Invalid joint update at step {step}")
            elif (update["step"] != step or update["gradient_tensors"] != 72 or not update["all_gradients_finite"]
                  or not math.isclose(update["learning_rate"], 1e-4, rel_tol=1e-7)):
                raise ValueError(f"Invalid frozen control update at step {step}")
    return rows


def adapted_segment(directory, parent, start, end, *, supervision_branch=False):
    report = read_json(directory / "report.json")
    if (report["start_step"], report["completed_steps"], report["projection_params"]) != (start, end, 103744):
        raise ValueError("Stage C has an unexpected budget or trainable projection")
    previous = read_json(parent / "report.json")
    if (report["training"] != previous["training"]
            or report["frozen_teacher_sha256"] != previous["frozen_teacher_sha256"]
            or report["environment"] != previous["environment"]):
        raise ValueError("Stage C accidentally changes the inherited training recipe")
    if start == 8000:
        if (report["identity"]["fork_report_sha256"] != sha(parent / "report.json")
                or set(report["zero_step"]) != set(HEADS)):
            raise ValueError("Missing zero-step validation of the exact Stage A fork")
    elif supervision_branch:
        branch = report["identity"]
        if branch["branch_step"] != start or branch["branch_report_sha256"] != sha(parent / "report.json"):
            raise ValueError("Incorrect parent for the new supervision branch")
    elif report["identity"] != previous["identity"]:
        raise ValueError("Stage C continuation changes experiment identity")

    rows = rows_for(directory, start, end, adapted=True)
    for head in HEADS:
        for group, expected in (("head", 291), ("projection", 11)):
            artifacts = report["artifacts"][head][group]
            checkpoint = directory / f"{head}_{group}_state.ckpt"
            snapshot = artifacts["verified_restore"]
            counter = end if group == "head" else end - 8000
            if (snapshot["completed_steps"], snapshot["next_sample"], snapshot["state_tensors_exactly_restored"],
                    snapshot["checkpoint_sha256"]) != (counter, counter * 4, expected, sha(checkpoint)):
                raise ValueError(f"Stage C {head}/{group} full-state roundtrip failed")
            for kind in KINDS:
                if sha(directory / f"{head}_{group}_{kind}.ckpt") != artifacts[f"{kind}_sha256"]:
                    raise ValueError("Stage C weight export failed its hash check")
            if group == "head" or start != 8000:
                saved = report["resumed"][head][group]
                previous_artifact = (previous["artifacts"][head] if start == 8000 else previous["artifacts"][head][group])
                if (saved["checkpoint_sha256"] != previous_artifact["state"]["checkpoint_sha256"]
                        or saved["state_tensors_exactly_restored"] != expected):
                    raise ValueError(f"Incorrect parent for {head}/{group}")
            for row in (rows[0], rows[-1]):
                audit = row["variants"][head]["audit"][group]
                if (audit["tensors_checked"] != (72 if group == "head" else 2)
                        or audit["max_abs_error_post_optimizer"] > 2e-7):
                    raise ValueError("EMA invariant failed")
                if group == "projection" and any(
                        v["gradient_max_abs"] <= 0 or v["update_max_abs"] <= 0 for v in audit["parameters"].values()):
                    raise ValueError("An unfrozen tensor was not exercised")
    return report, rows


def pulse(directory, report, rows):
    artifacts = {
        head: {group: {key: value for key, value in saved.items() if key != "state"}
               for group, saved in groups.items()}
        for head, groups in report["artifacts"].items()
    }
    return {"train_seconds": report["training_wall_seconds"],
            "warm_pair_p50_seconds": statistics.median(row["paired_seconds"] for row in rows[2:] or rows),
            "peak_allocated_gib": report["training_peak_bytes"]["allocated"] / 2**30,
            "peak_reserved_gib": report["training_peak_bytes"]["reserved"] / 2**30,
            "resumed": report["resumed"], "artifacts": artifacts,
            "teacher_diagnostics_before": report["diagnostics_before"], "teacher_diagnostics_after": report["diagnostics_after"],
            "zero_step": report["zero_step"], "report_sha256": sha(directory / "report.json"),
            "first_update": {k: v["audit"]["projection"] for k, v in rows[0]["variants"].items()}}


def pilot(root, fork):
    directory = root / "pilot"
    if (directory / "workflow.exit").read_text().strip() != "0":
        raise ValueError("Stage C pilot must finish successfully before comparison")
    first, first_rows = adapted_segment(directory / "step8002", fork, 8000, 8002)
    last, last_rows = adapted_segment(directory / "step8032", directory / "step8002", 8002, 8032)
    path = directory / "evaluation/report.json"
    evaluation = read_json(path)
    if (evaluation["identity"] != last["identity"] or not evaluation["complete"] or not evaluation["official_exact"]
            or tuple(row["id"] for row in evaluation["rows"]) != ("0879",)):
        raise ValueError("Stage C pilot lacks the verified 0879 whole-image evaluation")
    sampled = [int(v) for v in re.findall(r"(\d+)\s*/\s*32768", (directory / "npu.log").read_text())]
    if not sampled:
        raise ValueError("Stage C pilot lacks device HBM samples")
    p50 = statistics.median(row["paired_seconds"] for row in last_rows[2:])
    return {"complete": True, "environment": last["environment"], "identity": last["identity"],
            "wall_seconds": seconds(directory), "shared_batches": 32, "shared_crops": 128,
            "step8002": pulse(directory / "step8002", first, first_rows),
            "step8032": pulse(directory / "step8032", last, last_rows),
            "paired_step_p50_seconds": p50, "shared_patches_per_second": 4 / p50,
            "peak_sampled_npu_hbm_mib": max(sampled), "evaluation": evaluation,
            "eval_sha256": sha(path)}


def full(root, fork, accepted, output):
    baseline = read_json(fork.parent / "evaluation/report.json")
    a = read_json(root / "A/evaluation/report.json")
    c = read_json(root / "C/evaluation/report.json")
    for candidate in (a, c, baseline):
        if (not candidate["complete"] or tuple(r["id"] for r in candidate["rows"]) != IMAGES
                or candidate["protocol"] != baseline["protocol"]
                or candidate["teacher_protocol"] != baseline["teacher_protocol"]):
            raise ValueError("Evaluations must match the historical development protocol")
    if not c["official_exact"] or c["identity"] != accepted["identity"]:
        raise ValueError("Stage C evaluation does not match the accepted implementation")
    for left, right, old in zip(a["rows"], c["rows"], baseline["rows"], strict=True):
        for row in (left, right):
            if any(row[k] != old[k] for k in ("id", "lr_sha256", "hr_sha256", "lr_shape")) or any(
                    row["official"][k] != old["official"][k] for k in ("psnr", "ssim", "prediction_sha256")):
                raise ValueError("Official evaluation or inputs changed")
    for directory in (root / "A", root / "C"):
        if (directory / "workflow.exit").read_text().strip() != "0":
            raise ValueError("Both serial stages must complete before audit")
    if (root / "A/finished.txt").read_text() > (root / "C/started.txt").read_text():
        raise ValueError("Expected Stage A to finish before Stage C started")
    segments, result, table = {}, {}, []
    previous_a = previous_c = fork
    for start, end in zip((8000, 8500), STEPS, strict=True):
        a_dir, c_dir = (root / arm / f"step{end}" for arm in ("A", "C"))
        a_report = read_json(a_dir / "report.json")
        c_report, c_rows = adapted_segment(c_dir, previous_c, start, end)
        prior = read_json(previous_a / "report.json")
        if ((a_report["start_step"], a_report["completed_steps"], a_report["paired_batches"]) != (start, end, 500)
                or a_report["identity"] != prior["identity"] or a_report["execution"] != prior["execution"]
                or a_report["training"] != c_report["training"]
                or a_report["frozen_teacher_sha256"] != c_report["frozen_teacher_sha256"]
                or c_report["identity"] != accepted["identity"]):
            raise ValueError("The frozen and adapted arms must share the same audited fork and recipe")
        for head in HEADS:
            prior_hash = prior["artifacts"][head]["state"]["checkpoint_sha256"]
            if (a_report["resumed"][head]["checkpoint_sha256"] != prior_hash
                    or sha(previous_a / f"{head}_state.ckpt") != prior_hash
                    or a_report["artifacts"][head]["verified_restore"]["state_tensors_exactly_restored"] != 291):
                raise ValueError("Incorrect frozen A checkpoint recovery")
            for kind in KINDS:
                label = f"{head}_{kind}_{end}"
                if sha(a_dir / f"{head}_{kind}.ckpt") != a["head_checkpoints"][label]["checkpoint_sha256"] or any(
                        c_report["artifacts"][head][name][f"{kind}_sha256"] != c["checkpoints"][label][name]
                        for name in ("head", "projection")):
                    raise ValueError("Evaluation weights differ from requested checkpoints")
        a_rows = rows_for(a_dir, start, end, adapted=False)
        for left, right in zip(a_rows, c_rows, strict=True):
            if any(left[k] != right[k] for k in ("step", "batch_sha256", "samples")):
                raise ValueError(f"Unmatched A/C samples at step {left['step']}")
        if start == 8000:
            for head in HEADS:
                if abs(a_rows[0]["variants"][head]["loss_l1"] - c_rows[0]["variants"][head]["loss_l1"]) > 1e-7:
                    raise ValueError("First formal A/C training losses do not match")
        segments[str(end)] = {"paired_batches": len(a_rows), "shared_crops": len(a_rows) * 4,
                              "a_log_sha256": sha(a_dir / "train.jsonl"), "c_log_sha256": sha(c_dir / "train.jsonl"),
                              "a_train_seconds": a_report["training_wall_seconds"], "c": pulse(c_dir, c_report, c_rows)}
        previous_a, previous_c = a_dir, c_dir
        for head in HEADS:
            for kind in KINDS:
                label = f"{head}_{kind}_{end}"
                current = []
                for left, right in zip(a["rows"], c["rows"], strict=True):
                    row = {"step": end, "head": head, "weights": kind, "id": left["id"], "e0_psnr": left["official"]["psnr"]}
                    for arm, item in (("a", left[label]), ("c", right[label])):
                        row.update({f"{arm}_{key}": item[key] for key in ("psnr", "ssim", "teacher_l1")})
                    row["c_minus_a_psnr"] = row["c_psnr"] - row["a_psnr"]
                    table.append(row)
                    current.append(row)
                delta = [row["c_minus_a_psnr"] for row in current]
                result[label] = {"mean": {k: statistics.mean(row[k] for row in current) for k in current[0]
                                          if k.startswith(("e0_", "a_", "c_"))},
                                 "improved": sum(v > 0 for v in delta), "per_image_psnr_gain": dict(zip(IMAGES, delta, strict=True))}

    output.mkdir(exist_ok=False)
    with (output / "direct-stage-ac-9000.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
    interaction = {f"{kind}_{step}": result[f"factorized_{kind}_{step}"]["mean"]["c_minus_a_psnr"]
                   - result[f"concat_{kind}_{step}"]["mean"]["c_minus_a_psnr"] for kind in KINDS for step in STEPS}
    write_json(output / "direct-stage-ac-9000.json", {
        "complete": True, "identity": accepted["identity"], "pilot_gate": accepted,
        "arm_seconds": {arm: seconds(root / arm) for arm in ("A", "C")},
        "matched_batches": 1000, "matched_crops": 4000, "segments": segments, "results": result,
        "eval_sha256": {arm: sha(root / arm / "evaluation/report.json") for arm in ("A", "C")},
        "factorized_minus_concat_interaction_db": interaction,
    })


def main():
    require_cloud_workspace()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--fork", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    gate = pilot(args.root, args.fork)
    if args.output:
        full(args.root, args.fork, gate, args.output)
    else:
        write_json(args.root / "pilot/acceptance.json", gate)
        print(json.dumps({key: gate[key] for key in (
            "complete", "wall_seconds", "paired_step_p50_seconds", "peak_sampled_npu_hbm_mib")}), flush=True)


if __name__ == "__main__":
    main()
