"""Summarize the prefetch curve and isolated kernel probes against both Batch 4 anchors."""

import argparse
from pathlib import Path

from tools.cloud_guard import require_cloud_workspace
from tools.experiment import read_json, write_json
from tools.summarize_fiper_training_benchmark import collect, costs, write_csv


def main():
    require_cloud_workspace()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--historical", type=Path, required=True)
    parser.add_argument("--price", type=float, default=20.828)
    args = parser.parse_args()

    root = args.root
    batches = (2, 4, 8, 16, 32)
    rows = [dict(collect(root / f"batch-{b}"), variant="prefetch") for b in batches
            if (root / f"batch-{b}" / "result.json").exists()]
    reference = next(row for row in rows if row["batch"] == 4)
    original = dict(collect(args.historical), variant="historical-prefetch")
    peak = max(rows, key=lambda row: row["patches_per_second"])
    knee = min((row for row in rows if row["patches_per_second"] >= 0.95 * peak["patches_per_second"]),
               key=lambda row: row["batch"])
    kernels = root / "kernels"
    flags = read_json(kernels / "parity.json") if (kernels / "parity.json").exists() else {}
    candidates = []
    for name in ("control", "sampler", "graph", "fp16-dense", "bf16-dense"):
        if (kernels / name / "result.json").exists():
            row = dict(collect(kernels / name), variant=name, parity_passed=flags.get(name, {}).get("parity_passed"))
            candidates.append(row)
    confirmation = root / "sampler-confirm"
    if (confirmation / "parity.json").exists():
        confirmed = read_json(confirmation / "parity.json")["sampler"].get("parity_passed")
        for mode in ("control", "sampler"):
            directory = confirmation / mode
            if (directory / "result.json").exists():
                row = dict(collect(directory), variant=mode, parity_passed=confirmed if mode == "sampler" else None)
                candidates.append(row)
    projections = []
    for row in (original, *rows, *(r for r in candidates if r["parity_passed"] is True)):
        for estimate in costs(row, args.price):
            speedup = (row["patches_per_second"] / reference["patches_per_second"]
                       if estimate["basis"] == "samples_at_stage_a_batch4"
                       else reference["step_mean_seconds"] / row["step_mean_seconds"])
            speedup_old = (row["patches_per_second"] / original["patches_per_second"]
                           if estimate["basis"] == "samples_at_stage_a_batch4"
                           else original["step_mean_seconds"] / row["step_mean_seconds"])
            projections.append({**estimate, "speedup_vs_current_same_round": speedup,
                                "cost_saving_pct_vs_current_same_round": 100 * (1 - 1 / speedup),
                                "speedup_vs_historical_prefetch": speedup_old,
                                "cost_saving_pct_vs_historical_prefetch": 100 * (1 - 1 / speedup_old)})
    write_csv(root / "prefetch-summary.csv", rows)
    write_csv(root / "cost-projection.csv", projections)
    if candidates:
        write_csv(root / "kernel-summary.csv", candidates)
    write_json(root / "summary.json", {"hourly_reference_cny": args.price,
                                       "historical_reference": original, "same_round_reference": reference,
                                       "best_prefetch_batch": peak["batch"], "within_five_percent_batch": knee["batch"],
                                       "prefetch": rows, "kernels": candidates})


if __name__ == "__main__":
    main()
