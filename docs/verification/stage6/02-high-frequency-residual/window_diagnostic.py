"""Compare errors at identical image sites when the DRCT window grid changes phase."""

import argparse
from pathlib import Path
import statistics

from tools.cloud_guard import require_cloud_workspace


def examine(args):
    import numpy as np

    from drct_ms.evaluation import input_from_bgr, to_bgr_uint8, to_y_channel
    from drct_ms.phase_ensemble import reflect_pad_from_origin
    from tools.experiment import (OFFICIAL, environment, evaluation_inputs, load_model, read_json, write_json)

    plan = read_json(args.plan)
    pairs, manifest_sha256, read_pair = evaluation_inputs("div2k-valid", args.dataset, plan)
    ms, model, checkpoint = load_model(OFFICIAL, "pynative", 0, "matmul_chunked")
    window = checkpoint["config"]["window_size"]
    scale, quarter = 4, window // 4
    period = window // 2 * scale
    margin = window * scale
    origins = ((0, 0), (0, quarter), (quarter, 0))

    def error_map(lr, target_y, top, left):
        height, width = lr.shape[2:]
        padded = reflect_pad_from_origin(lr, window, top, left)
        prediction = model(ms.Tensor(padded)).asnumpy()
        view = prediction[:, :, top * scale:(top + height) * scale, left * scale:(left + width) * scale]
        return (to_y_channel(to_bgr_uint8(view))[..., 0].astype(np.float64) - target_y) ** 2

    def measure(first, shifted, axis):
        yy, xx = np.ogrid[:first.shape[0], :first.shape[1]]
        interior = ((yy >= margin) & (yy < first.shape[0] - margin)
                    & (xx >= margin) & (xx < first.shape[1] - margin))
        coordinate = xx if axis == "x" else yy

        def distance(offset):
            residue = (coordinate + 0.5 + offset) % period
            return np.minimum(residue, period - residue)

        base_distance, moved_distance = distance(0), distance(quarter * scale)
        near_base = interior & (base_distance <= scale) & (moved_distance >= 3 * scale)
        near_moved = interior & (moved_distance <= scale) & (base_distance >= 3 * scale)
        for mask in (near_base, near_moved):
            if not np.any(mask):
                raise ValueError("Diagnostic image has no matched interior sites")
        base_near_delta = (first[near_base] - shifted[near_base]).mean()
        moved_near_delta = (shifted[near_moved] - first[near_moved]).mean()
        near_mse = float((first[near_base].mean() + shifted[near_moved].mean()) / 2)
        far_mse = float((shifted[near_base].mean() + first[near_moved].mean()) / 2)
        return {"near_mse": near_mse, "far_mse": far_mse,
                "mse_delta": (near_mse - far_mse), "near_base_delta": float(base_near_delta),
                "near_moved_delta": float(moved_near_delta),
                "near_base_pixels": int(near_base.sum()), "near_moved_pixels": int(near_moved.sum())}

    rows = []
    for pair in pairs:
        lr, hr, _ = read_pair(pair["id"])
        lr = input_from_bgr(lr)
        target_y = to_y_channel(hr)[..., 0].astype(np.float64)
        height, width = lr.shape[2:]
        largest_first = sorted(origins, key=lambda origin: (
            ((height + origin[0] + window - 1) // window) * ((width + origin[1] + window - 1) // window)
        ), reverse=True)
        errors = {origin: error_map(lr, target_y, *origin) for origin in largest_first}
        rows.append({"id": pair["id"], "lr_sha256": pair["lr"]["sha256"], "hr_sha256": pair["hr"]["sha256"],
                     "x": measure(errors[(0, 0)], errors[(0, quarter)], "x"),
                     "y": measure(errors[(0, 0)], errors[(quarter, 0)], "y")})
        print(pair["id"], flush=True)

    rows.sort(key=lambda row: row["id"])
    summary = {}
    for axis in ("x", "y"):
        near = statistics.mean(row[axis]["near_mse"] for row in rows)
        far = statistics.mean(row[axis]["far_mse"] for row in rows)
        summary[axis] = {"near_mse": near, "far_mse": far, "mse_delta": near - far,
                         "near_relative_mse_change": near / far - 1,
                         "near_worse_images": sum(row[axis]["mse_delta"] > 0 for row in rows)}
    report = {"dataset_manifest_sha256": manifest_sha256, "official_ema_sha256": checkpoint["checkpoint_sha256"],
              "environment": environment(ms, "pynative", "matmul_chunked"),
              "window_lr": window, "phase_offset_lr": quarter, "excluded_outer_margin_lr": window,
              "near_within_lr": 1, "far_at_least_lr": 3, "origins_top_left_lr": origins,
              "protocol": "paired pixels, uint8 BT.601 Y error before cross-site averaging",
              "summary": summary, "rows": rows}
    write_json(args.output, report)


def main():
    require_cloud_workspace()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    examine(parser.parse_args())


if __name__ == "__main__":
    main()
