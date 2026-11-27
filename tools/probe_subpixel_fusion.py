"""Cloud-only, image-disjoint pilot for phase-dependent D4 errors on training crops."""

import argparse
from itertools import combinations
import json
from pathlib import Path
from time import perf_counter

from tools.cloud_guard import require_cloud_workspace
from tools.experiment import (DATASET, OFFICIAL, PLAN, ROOT, batch_hash, create_output, div2k_dataset,
                              environment, load_model, read_json, source_hashes, write_json)

BACKEND = "matmul_chunked"
CROPS_PER_IMAGE = 4
MIN_GAIN_DB = 0.01


def native_phase(row, col, view):
    transpose, axes = view
    if transpose:
        row, col = col, row
    return (3 - row if 2 in axes else row) * 4 + (3 - col if 3 in axes else col)


def fit_weights(gram):
    """Minimize the empirical squared error over convex averages of up to eight views."""
    import numpy as np

    n = len(gram)
    best = np.ones(n) / n
    for size in range(1, n + 1):
        for support in combinations(range(n), size):
            idx = list(support)
            system = np.ones((size + 1, size + 1))
            system[:-1, :-1] = gram[np.ix_(idx, idx)]
            system[-1, -1] = 0
            rhs = np.zeros(size + 1)
            rhs[-1] = 1
            coeff = np.linalg.lstsq(system, rhs, rcond=None)[0][:-1]
            if coeff.min() < -1e-9 or abs(coeff.sum() - 1) > 1e-8:
                continue
            w = np.zeros(n)
            w[idx] = np.maximum(coeff, 0)
            w /= w.sum()
            if w @ gram @ w < best @ gram @ best:
                best = w
    return best


def score_images(by_image, ids, weights):
    import numpy as np

    rows = []
    for image_id in ids:
        stats = by_image[image_id]
        uniform = stats["global"].mean() / CROPS_PER_IMAGE
        global_weights = weights["global"]
        global_mse = global_weights @ stats["global"] @ global_weights / CROPS_PER_IMAGE
        phase_mse = sum(w @ stats[k] @ w for k, w in weights.items() if k != "global") / CROPS_PER_IMAGE
        # Equal-weight D4 has the same MSE in both representations.
        np.testing.assert_allclose(sum(g.mean() for k, g in stats.items() if k != "global") / CROPS_PER_IMAGE,
                                   uniform, rtol=1e-10, atol=1e-10)
        rows.append({"id": image_id, "d4_y_mse": float(uniform), "global_y_mse": float(global_mse),
                     "phase_y_mse": float(phase_mse),
                     "global_vs_d4_db": float(10 * np.log10(uniform / global_mse)),
                     "phase_vs_d4_db": float(10 * np.log10(uniform / phase_mse))})
    return rows


def verify_phase_layout(ms, views, phase_layout):
    import numpy as np
    from drct_ms.self_ensemble import oriented_forward
    from mindspore import ops

    marker = ms.Tensor(np.arange(16, dtype=np.float32).reshape(1, 1, 4, 4))
    lr = ops.zeros((1, 1, 2, 3), ms.float32)

    def native_grid(value):
        return ops.tile(marker, (1, 1, value.shape[2], value.shape[3]))

    for index, view in enumerate(views):
        aligned = oriented_forward(native_grid, lr, view).asnumpy()[0, 0]
        np.testing.assert_array_equal(aligned, np.tile(phase_layout[:, index].reshape(4, 4), (2, 3)))


def main():
    require_cloud_workspace()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import numpy as np
    from drct_ms.checkpoint import sha256
    from drct_ms.self_ensemble import ENSEMBLE_VIEWS, oriented_forward

    output = create_output(args.output)
    plan = read_json(PLAN)
    dataset = div2k_dataset(DATASET, plan)
    config = plan["training"]
    if len(dataset.train_ids) != 32 or config["batch_size"] != 1 or config["lr_patch_size"] != 64:
        raise ValueError("The pilot requires the fixed 32-image selection and one LR64 crop per batch")
    ms, model, info = load_model(OFFICIAL, "pynative", config["seed"], BACKEND)
    views = ENSEMBLE_VIEWS["d4"]
    phase_layout = np.array([[native_phase(row, col, view) for view in views]
                             for row in range(4) for col in range(4)])
    orbits = [tuple(sorted(set(phases))) for phases in phase_layout.tolist()]
    verify_phase_layout(ms, views, phase_layout)
    print("All eight phase maps match the aligned rectangular pixel marker", flush=True)
    rgb_to_y = np.array([65.481, 128.553, 24.966], dtype=np.float64)
    # Each orbit uses the same native-phase coefficients at every transformed coordinate.
    by_image = {}
    batches = []
    total_crops = CROPS_PER_IMAGE * len(dataset.train_ids)
    ms.runtime.synchronize()
    ms.runtime.reset_peak_memory_stats()
    started = perf_counter()
    for step in range(total_crops):
        lr, hr, samples = dataset.batch(step, config)
        batches.append({**samples[0], "batch_sha256": batch_hash((lr, hr))})
        image_id = samples[0]["id"]
        stats = by_image.setdefault(image_id, {})
        x = ms.Tensor(lr)
        errors = []
        for view in views:
            rgb_error = oriented_forward(model, x, view).asnumpy()[0] - hr[0]
            errors.append(np.einsum("c,chw->hw", rgb_to_y, rgb_error)[4:-4, 4:-4])
        errors = np.stack(errors, axis=-1)
        flat = errors.reshape(-1, len(views))
        stats["global"] = stats.get("global", 0) + flat.T @ flat / len(flat)
        for position, (phases, orbit) in enumerate(zip(phase_layout, orbits, strict=True)):
            row, col = divmod(position, 4)
            values = errors[row::4, col::4].reshape(-1, len(views))
            grouped = np.stack([values[:, phases == phase].mean(axis=1) for phase in orbit], axis=1)
            stats[orbit] = stats.get(orbit, 0) + grouped.T @ grouped / len(flat)
        if (step + 1) % 16 == 0:
            print(f"Accumulated D4 residuals on {step + 1}/{total_crops} crops", flush=True)

    fit_ids, holdout = dataset.train_ids[::2], dataset.train_ids[1::2]
    if any(sum(batch["id"] == image_id for batch in batches) != CROPS_PER_IMAGE for image_id in dataset.train_ids):
        raise ValueError("Every image must contribute four crops")
    weights = {key: fit_weights(sum(by_image[i][key] for i in fit_ids) / (CROPS_PER_IMAGE * len(fit_ids)))
               for key in by_image[fit_ids[0]]}
    rows = score_images(by_image, holdout, weights)
    phase_gain = float(np.mean([r["phase_vs_d4_db"] for r in rows]))
    global_gain = float(np.mean([r["global_vs_d4_db"] for r in rows]))
    wins = sum(r["phase_vs_d4_db"] > 0 for r in rows)
    checks = {"minimum_phase_gain": phase_gain >= MIN_GAIN_DB, "beats_global_weights": phase_gain > global_gain,
              "improves_majority": wins > len(rows) / 2}
    write_json(output / "samples.json", batches)
    report = {
        "scope": "DIV2K training crops, unclipped floating-point Y/shave4, four crops pooled per image",
        "environment": environment(ms, "pynative", BACKEND), "checkpoint": info["checkpoint_sha256"],
        "dataset": dataset.manifest_sha256, "sources": source_hashes(), "probe_sha256": sha256(Path(__file__)),
        "sampler_config": config, "plan_sha256": sha256(PLAN),
        "selection_sha256": sha256(ROOT / plan["dataset_selection"]),
        "samples_sha256": sha256(output / "samples.json"), "crop_count": total_crops,
        "forward_count": total_crops * len(views), "crops_per_image": CROPS_PER_IMAGE,
        "views": [{"transpose_hw": transpose, "flip_axes_nchw": list(axes)} for transpose, axes in views],
        "native_phase_layout": phase_layout.tolist(), "rectangular_phase_check": True,
        "weights": {"global": weights["global"].tolist(), "phase_groups": [
            {"native_phases": list(group), "weights": weights[group].tolist()}
            for group in sorted(weights.keys() - {"global"})]},
        "fit_ids": fit_ids, "holdout_ids": holdout, "fit": score_images(by_image, fit_ids, weights),
        "holdout": rows, "mean_phase_gain_db": phase_gain, "mean_global_gain_db": global_gain,
        "phase_improved_images": wins, "minimum_phase_gain_db": MIN_GAIN_DB, "checks": checks,
        "advance_to_full_images": all(checks.values()), "wall_seconds": perf_counter() - started,
        "allocator_peak_bytes": ms.runtime.max_memory_allocated(),
        "pool_peak_reserved_bytes": ms.runtime.max_memory_reserved(),
    }
    write_json(output / "report.json", report)
    print(json.dumps({"mean_phase_gain_db": phase_gain, "mean_global_gain_db": global_gain,
                      "phase_improved_images": wins, "advance_to_full_images": all(checks.values())}), flush=True)


if __name__ == "__main__":
    main()
