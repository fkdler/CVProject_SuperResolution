"""Summarize a completed Stage6 32+32 paired run on ModelArts."""

import json
import math
from pathlib import Path
import statistics

from tools.cloud_guard import require_cloud_workspace


def main():
    project = require_cloud_workspace()
    root = project / "capacity"

    def read(run):
        return json.loads((root / run / "report.json").read_text(encoding="utf-8"))

    def wall(run):
        return float((root / f"{run}.wall").read_text(encoding="utf-8").strip())

    groups = {}
    for side in "bc":
        steps = {}
        segments = []
        for end in (32, 64):
            name = f"{side}{end}"
            report = read(name)
            rows = [json.loads(line) for line in (root / name / "train.jsonl").read_text().splitlines()]
            assert [r["step"] for r in rows] == list(range(end - 31, end + 1)), name
            assert all(r["all_gradients_finite"] and r["gradient_tensors"] == 916 for r in rows), name
            assert report["parameter_elements"] == 27580719
            assert report["initial_batch_sha256"] == rows[0]["batch_sha256"]
            assert report["ema"]["step"] == end and report["saved_checkpoint"]["completed_steps"] == end
            assert report["saved_checkpoint"]["state_tensors"] == 3667
            if end == 64:
                assert report["resume"]["completed_steps"] == 32
                assert report["resume"]["state_tensors_exactly_restored"] == 3667
                assert report["resume"]["checkpoint_sha256"] == segments[0]["saved_checkpoint"]["checkpoint_sha256"]
                assert report["initial_batch_sha256"] == segments[0]["next_batch_sha256"]
            segments.append(report)
            steps.update({r["step"]: r for r in rows})
        assert segments[0]["identity"] == segments[1]["identity"]
        assert segments[0]["plan"] == segments[1]["plan"]
        groups[side] = (steps, segments)

    b, c = groups["b"], groups["c"]
    assert all((b[0][i]["batch_sha256"], b[0][i]["samples"], b[0][i]["learning_rate"]) ==
               (c[0][i]["batch_sha256"], c[0][i]["samples"], c[0][i]["learning_rate"])
               for i in range(1, 65))
    for key in ("identity", "plan"):
        b_meta, c_meta = (group[1][0][key].copy() for group in (b, c))
        config = c_meta["model_config"].copy() if key == "identity" else c_meta
        assert config.pop("head_origins") == "half_shift"
        if key == "identity":
            c_meta["model_config"] = config
        assert b_meta == c_meta

    evaluations = {n: read(n + "_eval_chunked") for n in ("a", "b32", "c32", "b64", "c64")}
    a = evaluations["a"]
    cases = [(r["id"], r["lr_sha256"], r["hr_sha256"]) for r in a["rows"]]
    assert len(cases) == 8 and len({c[0] for c in cases}) == 8
    manifest = b[1][0]["identity"]["dataset_manifest_sha256"]
    for name, report in evaluations.items():
        assert report["dataset_manifest_sha256"] == manifest
        assert report["complete"] and report["self_ensemble"]["mode"] == "single"
        assert report["environment"]["conv_backend"] == "matmul_chunked"
        assert report["protocol"] == a["protocol"] and report["split"] == "div2k-valid"
        assert [(r["id"], r["lr_sha256"], r["hr_sha256"]) for r in report["rows"]] == cases
        if name != "a":
            trained = groups[name[0]][1][int(name[1:]) // 32 - 1]
            assert report["checkpoint"]["checkpoint_sha256"] == trained["ema"]["checkpoint_sha256"]
            assert report["checkpoint"]["config"] == trained["identity"]["model_config"]
    assert a["checkpoint"]["checkpoint_sha256"] == b[1][0]["identity"]["pretrained_sha256"]

    def deltas(lhs, rhs):
        pairs = list(zip(evaluations[lhs]["rows"], evaluations[rhs]["rows"], strict=True))
        psnr = [row["psnr"] - ref["psnr"] for row, ref in pairs]
        ssim = [row["ssim"] - ref["ssim"] for row, ref in pairs]
        return {"mean_psnr_db": statistics.mean(psnr), "improved_images": sum(x > 0 for x in psnr),
                "mean_ssim": statistics.mean(ssim)}

    out = {"paired_batch_count": 64, "dataset_manifest_sha256": manifest, "training": {},
           "evaluations": {n: {**r["average"], "loop_seconds": r["evaluation_wall_seconds"],
                              "process_seconds": wall(n + "_eval_chunked"),
                              "peak_bytes": r["allocator_peak_bytes"],
                              "reserved_bytes": r["pool_peak_reserved_bytes"]}
                           for n, r in evaluations.items()},
           "psnr_deltas": {f"{l}-{r}": deltas(l, r) for l, r in
                           (("c32", "b32"), ("c32", "a"), ("c64", "b64"), ("c64", "a"))},
           "benchmarks": {}, "capacity_estimates": {}}
    for side, (steps, segments) in groups.items():
        warm = [row for key, row in steps.items() if key not in (1, 33)]
        out["training"][side] = {
            "warm_updates": len(warm),
            "mean_warm_step_seconds": statistics.mean(r["step_wall_seconds"] for r in warm),
            "samples_per_second": 1 / statistics.mean(r["step_wall_seconds"] for r in warm),
            "first_update_seconds": [r["first_update_seconds"] for r in segments],
            "process_seconds": [wall(side + str(n)) for n in (32, 64)],
            "median_warm_step_seconds": statistics.median(r["step_wall_seconds"] for r in warm),
            "median_warm_update_seconds": statistics.median(r["audited_update_seconds"] for r in warm),
            "peak_bytes": max(r["training_allocator_peak_bytes"] for r in segments),
            "reserved_bytes": max(r["training_pool_peak_reserved_bytes"] for r in segments),
            "save_seconds": [r["save_seconds"] for r in segments],
            "ema_export_seconds": [r["ema_export_seconds"] for r in segments],
            "restore_seconds": segments[1]["restore_seconds"],
            "checkpoint_bytes": max(r["checkpoint_bytes"] for r in segments),
            "ema_bytes": max(r["ema_bytes"] for r in segments),
            "resumed_segment_overhead_seconds": wall(side + "64") - sum(
                steps[key]["step_wall_seconds"] for key in range(34, 65)),
        }
        for size in (64, 256):
            name = f"{side}_bench_{size}"
            benchmark = read(name)
            assert benchmark["input_shape"] == [1, 3, size, size]
            assert benchmark["checkpoint"]["checkpoint_sha256"] == segments[1]["ema"]["checkpoint_sha256"]
            assert benchmark["environment"]["conv_backend"] == "matmul_chunked"
            assert benchmark["parameter_elements"] == 27580719 and len(benchmark["samples_ms"]) == 20
            out["benchmarks"][name] = {k: benchmark[k] for k in (
                "p50_ms", "p95_ms", "allocator_peak_bytes", "pool_peak_reserved_bytes", "input_sha256")}
    for size in (64, 256):
        assert out["benchmarks"][f"b_bench_{size}"]["input_sha256"] == out["benchmarks"][f"c_bench_{size}"]["input_sha256"]
    out["backend_parity"] = {}
    for name in ("a", "b32"):
        old = read(name + "_eval")
        current = evaluations[name]
        assert old["complete"] and old["environment"]["conv_backend"] == "matmul"
        assert old["checkpoint"]["checkpoint_sha256"] == current["checkpoint"]["checkpoint_sha256"]
        assert [(r["id"], r["lr_sha256"], r["hr_sha256"]) for r in old["rows"]] == cases
        out["backend_parity"][name] = {f"max_abs_{key}": max(abs(l[key] - r[key]) for l, r in
                zip(old["rows"], current["rows"], strict=True)) for key in ("psnr", "ssim")}
    oom = read("c32_eval")
    assert not oom["complete"] and oom["rows"] == []
    out["matmul_c32_eval"] = {"complete": False, "images_scored": len(oom["rows"]), "process_seconds": wall("c32_eval")}
    out["historical_yuan_per_card_hour"] = 20.828
    out["capacity_assumptions"] = {"interval": 1000, "training_state_files_per_run": 2,
        "keep_all_validation_ema": True, "ema_per_interval": 1, "include_one_official_eval": True}
    for n in (5000, 10000, 20000):
        intervals = math.ceil(n / 1000)
        pair_seconds = sum(n * t["mean_warm_step_seconds"] + intervals * (
            t["resumed_segment_overhead_seconds"] + out["evaluations"][s + "64"]["process_seconds"])
            for s, t in out["training"].items())
        pair_bytes = sum(2 * t["checkpoint_bytes"] + intervals * t["ema_bytes"] for t in out["training"].values())
        for seeds in (1, 2):
            hours = (seeds * pair_seconds + out["evaluations"]["a"]["process_seconds"]) / 3600
            out["capacity_estimates"][f"{n}x2x{seeds}"] = {"card_hours": hours,
                "compute_yuan_at_historical_rate": hours * 20.828,
                "checkpoint_gib": seeds * pair_bytes / 2**30}
    runs = ["b32", "b64", "c32", "c64", *(n + "_eval_chunked" for n in evaluations), *out["benchmarks"], "a_eval", "b32_eval", "c32_eval"]
    out["measured_process_seconds_total"] = sum(wall(n) for n in runs)
    (root / "summary.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
