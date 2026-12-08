"""Verify the paired teacher/HR continuations from the same adapted Stage C state."""

import argparse
import csv
from pathlib import Path
import re
import statistics

from tools.cloud_guard import require_cloud_workspace
from tools.experiment import read_json, write_json

if __package__:
    from . import audit_fiper_projection as projection
else:
    import audit_fiper_projection as projection

if __package__:
    from .study_fiper_projection import SUPERVISION, SUPERVISION_FORK_STEP
else:
    from study_fiper_projection import SUPERVISION, SUPERVISION_FORK_STEP


FORK_EVAL_SHA256 = "2334c2a3223a9a5ab9a7812a80e279986856f1e06961b06ecd6abef39a861540"
ARMS = tuple(SUPERVISION)
ENDPOINTS = (9500, 10000)
PILOT_ENDPOINTS = (9002, 9004)


def target_evidence(row, arm):
    target = row["target_audit"]
    candidates = target["candidate_sha256"]
    if (target["supervision"] != arm or target["shape"] != [4, 3, 256, 256] or target["dtype"] != "float32"
            or target["target_sha256"] != candidates[arm] or candidates["teacher"] == candidates["hr"]
            or candidates["teacher"] != row["teacher_sha256"]):
        raise ValueError("Unexpected training target")
    for head, record in target["heads"].items():
        expected = record["rgb_l1"]
        alternate = "hr" if arm == "teacher" else "teacher"
        measured = row["variants"][head]["loss_l1"]
        if abs(measured - expected[arm]) > 1e-6 or abs(measured - expected[alternate]) < 1e-5:
            raise ValueError(f"{arm}/{head} measured loss does not identify the training target")
    return {**target, "measured": {head: v["loss_l1"] for head, v in row["variants"].items()}}


def trajectories(directory, fork, endpoints, source):
    records, streams = {}, {}
    for arm in ARMS:
        lane = directory / arm
        if (lane / "workflow.exit").read_text().strip() != "0":
            raise ValueError(f"Incomplete {arm} lane")
        parent = fork
        for start, end in zip((SUPERVISION_FORK_STEP, endpoints[0]), endpoints, strict=True):
            current = lane / f"step{end}"
            report, rows = projection.adapted_segment(
                current, parent, start, end, supervision_branch=start == SUPERVISION_FORK_STEP)
            identity = report["identity"]
            if (identity["supervision"] != SUPERVISION[arm] or report["trainer_sha256"] != source
                    or identity["implementation_sha256"] != source or identity["branch_step"] != SUPERVISION_FORK_STEP
                    or identity["branch_report_sha256"] != projection.sha(fork / "report.json")):
                raise ValueError("Wrong supervision, resume lineage, or implementation")
            records.setdefault(str(end), {})[arm] = {
                "identity": identity, "metrics": projection.pulse(current, report, rows),
                "first_target": target_evidence(rows[0], arm), "train_log_sha256": projection.sha(current / "train.jsonl"),
            }
            streams.setdefault(end, {})[arm] = [(r["step"], r["batch_sha256"], r["samples"]) for r in rows]
            parent = current
    if (directory / "teacher/finished.txt").read_text().strip() > (directory / "hr/started.txt").read_text().strip():
        raise ValueError("Expected serial teacher then HR")
    for end in endpoints:
        if streams[end]["teacher"] != streams[end]["hr"]:
            raise ValueError(f"Samples, crops or enhancements differ at checkpoint {end}")
        teacher, hr = (records[str(end)][arm] for arm in ARMS)
        if ({k: v for k, v in teacher["identity"].items() if k != "supervision"}
                != {k: v for k, v in hr["identity"].items() if k != "supervision"}
                or teacher["first_target"]["candidate_sha256"] != hr["first_target"]["candidate_sha256"]):
            raise ValueError("Branches differ in more than the selected supervision")
        if end == endpoints[0] and (
                teacher["first_target"]["heads"] != hr["first_target"]["heads"]
                or teacher["metrics"]["teacher_diagnostics_before"] != hr["metrics"]["teacher_diagnostics_before"]
                or teacher["metrics"]["resumed"] != hr["metrics"]["resumed"]):
            raise ValueError("The two branches did not start from the exact same live and EMA state")
    return records


def pilot(root, fork, source):
    directory = root / "pilot"
    if (directory / "workflow.exit").read_text().strip() != "0":
        raise ValueError("The short audit must finish successfully")
    segments = trajectories(directory, fork, PILOT_ENDPOINTS, source)
    sampled = [int(v) for v in re.findall(r"(\d+)\s*/\s*32768", (directory / "npu.log").read_text())]
    return {"complete": True, "source_sha256": source, "fork_report_sha256": projection.sha(fork / "report.json"),
            "paired_batches": 4, "shared_crops": 16, "wall_seconds": projection.seconds(directory),
            "peak_sampled_npu_hbm_mib": max(sampled), "segments": segments}


def checked_evaluation(root, arm, segments, baseline_path):
    if projection.sha(baseline_path) != FORK_EVAL_SHA256:
        raise ValueError("The evaluated Stage C step 9000 parent differs")
    baseline = read_json(baseline_path)
    path = root / arm / "evaluation/report.json"
    report = read_json(path)
    if (not report["complete"] or not report["official_exact"] or tuple(x["id"] for x in report["rows"]) != projection.IMAGES
            or report["identity"] != segments[str(ENDPOINTS[-1])][arm]["identity"]
            or report["identity"]["implementation_sha256"] != report["evaluator_sha256"]
            or any(report[k] != baseline[k] for k in ("protocol", "teacher_protocol", "environment"))):
        raise ValueError("Evaluation differs from the accepted supervision test")
    for row, original in zip(report["rows"], baseline["rows"], strict=True):
        if any(row[k] != original[k] for k in ("id", "lr_sha256", "hr_sha256", "lr_shape", "official")):
            raise ValueError(f"Evaluation data or official output differs on {row['id']}")
    for end in ENDPOINTS:
        artifacts = segments[str(end)][arm]["metrics"]["artifacts"]
        for head in projection.HEADS:
            for kind in projection.KINDS:
                if report["checkpoints"][f"{head}_{kind}_{end}"] != {
                    group: record[f"{kind}_sha256"] for group, record in artifacts[head].items()
                }:
                    raise ValueError("Unexpected evaluation weights")
    return report, projection.sha(path)


def summarize(teacher, hr, baseline):
    summary, table = {}, []
    for end in ENDPOINTS:
        for head in projection.HEADS:
            for kind in projection.KINDS:
                label = f"{head}_{kind}_{end}"
                old = f"{head}_{kind}_{SUPERVISION_FORK_STEP}"
                current = []
                for a, b, c0 in zip(teacher["rows"], hr["rows"], baseline["rows"], strict=True):
                    row = {"step": end, "head": head, "weights": kind, "id": a["id"], "official_psnr": a["official"]["psnr"]}
                    for group, item in (("teacher", a[label]), ("hr", b[label]), ("fork", c0[old])):
                        row.update({f"{group}_{key}": item[key] for key in ("psnr", "ssim", "teacher_l1")})
                    row["hr_minus_teacher_psnr"] = row["hr_psnr"] - row["teacher_psnr"]
                    table.append(row)
                    current.append(row)
                deltas = [row["hr_minus_teacher_psnr"] for row in current]
                fields = list(current[0])[4:]
                summary[label] = {
                    "mean": {k: statistics.mean(row[k] for row in current) for k in fields},
                    "hr_improved_vs_teacher": sum(d > 0 for d in deltas),
                    "hr_improved_vs_fork": sum(row["hr_psnr"] > row["fork_psnr"] for row in current),
                    "teacher_improved_vs_fork": sum(row["teacher_psnr"] > row["fork_psnr"] for row in current),
                    "mean_gain_without_best_image": statistics.mean(sorted(deltas)[:-1]),
                    "image_gain": dict(zip(projection.IMAGES, deltas, strict=True)),
                }
    return summary, table


def full(root, fork, output, acceptance, source):
    segments = trajectories(root, fork, ENDPOINTS, source)
    for arm in ARMS:
        formal = segments[str(ENDPOINTS[0])][arm]
        short = acceptance["segments"][str(PILOT_ENDPOINTS[0])][arm]
        if formal["first_target"] != short["first_target"] or formal["metrics"]["resumed"] != short["metrics"]["resumed"]:
            raise ValueError("Formal fork differs from the accepted trial")
    baseline = fork.parent / "evaluation/report.json"
    results = {arm: checked_evaluation(root, arm, segments, baseline) for arm in ARMS}
    summary, table = summarize(results["teacher"][0], results["hr"][0], read_json(baseline))
    interaction = {f"{kind}_{end}": summary[f"factorized_{kind}_{end}"]["mean"]["hr_minus_teacher_psnr"]
                   - summary[f"concat_{kind}_{end}"]["mean"]["hr_minus_teacher_psnr"]
                   for kind in projection.KINDS for end in ENDPOINTS}
    output.mkdir(exist_ok=False)
    with (output / "direct-stage-c-supervision-10000.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
    write_json(output / "direct-stage-c-supervision-10000.json", {
        "complete": True, "pilot": acceptance, "matched_batches": 1000, "matched_crops": 4000,
        "arm_seconds": {arm: projection.seconds(root / arm) for arm in ARMS},
        "evaluation": {arm: {"sha256": digest, "wall_seconds": report["wall_seconds"], "peak_bytes": report["peak_bytes"]}
                       for arm, (report, digest) in results.items()},
        "segments": segments, "results": summary, "factorized_minus_concat_interaction_db": interaction,
    })


def main():
    require_cloud_workspace()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--fork", type=Path, required=True)
    operation = parser.add_mutually_exclusive_group()
    operation.add_argument("--output", type=Path)
    operation.add_argument("--verify-gate", action="store_true")
    args = parser.parse_args()
    source = projection.sha(args.root / "study_fiper_projection.py")
    acceptance = pilot(args.root, args.fork, source)
    gate = args.root / "pilot/acceptance.json"
    if args.output:
        full(args.root, args.fork, args.output, acceptance, source)
    elif args.verify_gate:
        if read_json(gate) != acceptance:
            raise ValueError("Stored pilot gate differs from the accepted source, checkpoints, or logs")
    else:
        write_json(gate, acceptance)
        print({k: acceptance[k] for k in ("complete", "paired_batches", "shared_crops", "wall_seconds", "peak_sampled_npu_hbm_mib")})


if __name__ == "__main__":
    main()
