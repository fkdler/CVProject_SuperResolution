"""Audit the paired formal run using its saved reports."""
from hashlib import sha256
import json
from pathlib import Path
import statistics

root = Path.cwd()

def read(path):
    return json.loads((root / path).read_text())

reports = {}
traces = {}
groups = {}

for name in ("baseline", "candidate"):
    first = read(f"{name}/step500/report.json")
    second = read(f"{name}/step1000/report.json")
    if (len(first["train_ids"]) != 800 or first["plan"]["training"]["batch_size"] != 4
            or first["initial_step"] != 0 or second["initial_step"] != 500
            or first["saved_checkpoint"]["completed_steps"] != 500
            or second["saved_checkpoint"]["completed_steps"] != 1000
            or first["identity"] != second["identity"]
            or first["saved_checkpoint"]["checkpoint_sha256"] != second["resume"]["checkpoint_sha256"]
            or first["next_batch_sha256"] != second["initial_batch_sha256"]
            or second["resume"]["state_tensors_exactly_restored"] != 3667):
        raise ValueError(f"Checkpoint or sampler continuity failed for {name}")
    rows = [json.loads(line)
            for part in ("step500", "step1000")
            for line in (root / name / part / "train.jsonl").read_text().splitlines()]
    if ([row["step"] for row in rows] != list(range(1, 1001))
            or any(not row["all_gradients_finite"] or row["gradient_tensors"] != 916
                   or len(row["sample_sha256"]) != 4 for row in rows)):
        raise ValueError(f"Gradient or step audit failed for {name}")
    traces[name] = [(r["batch_sha256"], tuple(r["sample_sha256"])) for r in rows]
    evaluation = read(f"{name}/validation/report.json")
    if (evaluation["checkpoint"]["checkpoint_sha256"] != second["ema"]["checkpoint_sha256"]
            or evaluation["checkpoint"]["config"] != second["identity"]["model_config"]):
        raise ValueError(f"Evaluation checkpoint differs for {name}")
    reports[name] = evaluation
    groups[name] = {
        "identity": second["identity"],
        "optimizer_updates": len(rows),
        "crops_seen": sum(len(r["sample_sha256"]) for r in rows),
        "all_gradients_finite": True,
        "resumed_state_tensors": second["resume"]["state_tensors_exactly_restored"],
        "training_loop_seconds": sum(r["training_wall_seconds"] for r in (first, second)),
        "mean_steady_step_seconds": statistics.mean(
            r["step_wall_seconds"] for i, r in enumerate(rows, 1) if i not in (1, 501)),
        "training_peak_allocated_bytes": max(r["training_allocator_peak_bytes"] for r in (first, second)),
        "training_peak_reserved_bytes": max(r["training_pool_peak_reserved_bytes"] for r in (first, second)),
        "ema_sha256": second["ema"]["checkpoint_sha256"],
    }

orig, cand = (groups[name]["identity"].copy() for name in ("baseline", "candidate"))
cfg = cand["model_config"].copy()
if cfg.pop("head_origins") != "half_shift":
    raise ValueError("Candidate configuration differs")
cand["model_config"] = cfg
if traces["baseline"] != traces["candidate"] or orig != cand:
    raise ValueError("The paired training inputs or provenance do not match")
reports["official"] = read("official/validation/report.json")
official = reports["official"]
if official["checkpoint"]["checkpoint_sha256"] != orig["pretrained_sha256"]:
    raise ValueError("Incorrect official EMA")
cases = [(r["id"], r["lr_sha256"], r["hr_sha256"]) for r in official["rows"]]
if len(cases) != 8 or len({c[0] for c in cases}) != 8:
    raise ValueError("Eight held-out cases required")
for name, report in reports.items():
    if (not report["complete"] or report["protocol"] != official["protocol"]
            or report["dataset_manifest_sha256"] != orig["dataset_manifest_sha256"]
            or report["self_ensemble"]["mode"] != "single"
            or [(r["id"], r["lr_sha256"], r["hr_sha256"]) for r in report["rows"]] != cases):
        raise ValueError(f"Evaluation identities differ for {name}")

def delta(reference):
    diffs = [{"id": a["id"], "psnr_db": c["psnr"] - a["psnr"], "ssim": c["ssim"] - a["ssim"]}
             for c, a in zip(reports["candidate"]["rows"], reports[reference]["rows"], strict=True)]
    return {"mean_psnr_db": statistics.mean(r["psnr_db"] for r in diffs),
            "mean_ssim": statistics.mean(r["ssim"] for r in diffs),
            "improved_images": sum(r["psnr_db"] > 0 for r in diffs), "per_image": diffs}

contrasts = {reference: delta(reference) for reference in ("official", "baseline")}
audit = {
    "matched_batches": 1000, "matched_sample_hashes": 4000,
    "batch_trace_sha256": sha256(json.dumps(traces["baseline"]).encode()).hexdigest(),
    "train_image_count": 800, "validation_image_count": 8,
    "training_started": (root / "training-start.txt").read_text().strip(),
    "evaluation_finished": (root / "workflow-finished.txt").read_text().strip(),
    "training": groups, "scores": {key: report["average"] for key, report in reports.items()},
    "candidate_minus": contrasts,
    "advancement_criterion_passed": all(d["mean_psnr_db"] > 0 and d["improved_images"] >= 5
                                        for d in contrasts.values()),
}
(root / "audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n")
print(json.dumps({key: audit[key] for key in ("scores", "matched_batches", "advancement_criterion_passed")}))
