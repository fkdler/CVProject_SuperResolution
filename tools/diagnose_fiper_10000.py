"""Locate full-image errors in the Stage C teacher-trained factorized EMA."""

import argparse
import csv
import hashlib
from pathlib import Path
import time

from tools.cloud_guard import require_cloud_workspace
from tools.experiment import create_output, div2k_dataset, environment, load_model, read_json, write_json
from tools.study_fiper_direct import BACKEND, PLAN, build_head
from tools.study_fiper_projection import VALID_IMAGES, frozen_targets, new_projection


SCALE = 4
WINDOW = 16
ALTERNATE_ROWS = 37
FIXTURE_RGB_TOLERANCE = 3e-7
ROW_RGB_MAX = 1e-6
ROW_RGB_MEAN = 5e-8


def box_slice(box):
    top, left, bottom, right = box
    return (..., slice(top, bottom), slice(left, right))


def hr_box(box):
    return tuple(value * SCALE for value in box)


def rgb_difference(value, reference):
    import numpy as np

    absolute = np.abs(value - reference)
    return {"rgb_max_abs": float(absolute.max()), "rgb_mean_abs": float(absolute.mean(dtype=np.float64))}


def evaluate(value, official, target):
    from drct_ms.evaluation import metrics, to_bgr_uint8

    return {**metrics(to_bgr_uint8(value), target), "teacher_l1": rgb_difference(value, official)["rgb_mean_abs"]}


def store_error(path, error):
    import cv2
    import numpy as np

    # Shared scale across all images and settings, with white at 0.05 RGB L1.
    if not cv2.imwrite(str(path), np.rint(np.clip(error / 0.05, 0, 1) * 255).astype(np.uint8)):
        raise OSError(f"Could not write {path}")


def alternate_decode(head, fields, rows):
    import numpy as np

    hr, basis = fields
    height = hr.shape[2]
    return np.concatenate([
        (head.decode_rows(hr, basis, start, min(start + rows, height)) + head.mean).asnumpy()
        for start in range(0, height, rows)
    ], axis=2)


def trace_row_difference(head, fields, reference, alternate, rows, alternate_rows):
    import numpy as np
    from drct_ms.models.fiper_reconstruction import combine_features, periodic_basis, sample_basis

    _, channel, y, x = np.unravel_index(np.abs(alternate - reference).argmax(), reference.shape)
    hr, basis = fields
    h, w = hr.shape[2:]

    def trace(chunk_rows):
        start = y // chunk_rows * chunk_rows
        stop = min(start + chunk_rows, h)
        low, high = max(0, start - 1), min(stop + 1, h)
        coefficient_input = hr[:, :, low:high, :]
        coefficients = head.to_coefficients(coefficient_input)
        fine = sample_basis(basis[0], h, w, 1, low, high)
        coarse = sample_basis(basis[1], h, w, 2, low, high)
        periodic = periodic_basis((fine, coarse), head.frequencies)
        fused = combine_features(coefficients, periodic, head.product)
        projected = head.project(fused)
        activated = head.activate(projected)
        rgb = head.to_rgb(activated) + head.mean
        near = slice(max(0, y - 1) - low, min(h, y + 2) - low)
        cols = slice(max(0, x - 1), min(w, x + 2))
        values = {"coefficient_input": coefficient_input, "coefficients": coefficients, "fine_sample": fine,
                  "coarse_sample": coarse, "periodic": periodic, "product": fused,
                  "rgb_projection": projected, "rgb_conv_input": activated}
        evidence = {key: value[:, :, near, cols].asnumpy() for key, value in values.items()}
        evidence["rgb"] = rgb[:, :, y - low:y - low + 1, x:x + 1].asnumpy()
        return evidence

    first, second = trace(rows), trace(alternate_rows)
    replay = all(value.reshape(-1)[channel] == output[0, channel, y, x]
                 for value, output in ((first["rgb"], reference), (second["rgb"], alternate)))
    differences = {key: rgb_difference(second[key], value) for key, value in first.items()}
    return {"max_position_chw": [int(channel), int(y), int(x)], "rgb_reproduced": bool(replay),
            "first_differing_stage": next((key for key, value in differences.items() if value["rgb_max_abs"]), None),
            "stages": differences}


def is_row_roundoff(trace):
    return trace["rgb_reproduced"] and all(
        trace["stages"][key]["rgb_max_abs"] == 0 for key in ("coefficient_input", "fine_sample", "coarse_sample")
    )


def row_check(head, fields, reference, target, official, rows):
    import numpy as np
    from drct_ms.evaluation import to_bgr_uint8

    hr, basis = fields
    alternate = alternate_decode(head, fields, ALTERNATE_ROWS)
    strip_start = ((hr.shape[2] // 2) // rows) * rows - 16
    strip_stop = strip_start + rows + 32
    strip = (head.decode_rows(hr, basis, strip_start, strip_stop) + head.mean).asnumpy()
    boundaries = np.arange(hr.shape[2])
    at_boundary = np.isin(boundaries % rows, (0, rows - 1)) | np.isin(
        boundaries % ALTERNATE_ROWS, (0, ALTERNATE_ROWS - 1)
    )
    alt_unpadded = alternate[:, :, :target.shape[0], :target.shape[1]]
    ref_unpadded = reference[:, :, :target.shape[0], :target.shape[1]]
    row_stats = rgb_difference(alternate, reference)
    strip_stats = rgb_difference(strip, reference[:, :, strip_start:strip_stop, :])
    changed = int(np.count_nonzero(to_bgr_uint8(alt_unpadded) != to_bgr_uint8(ref_unpadded)))
    alternate_metrics = evaluate(alt_unpadded, official, target)
    reference_metrics = evaluate(ref_unpadded, official, target)
    max_abs = max(row_stats["rgb_max_abs"], strip_stats["rgb_max_abs"])
    trace = (trace_row_difference(head, fields, reference, alternate, rows, ALTERNATE_ROWS)
             if row_stats["rgb_max_abs"] > FIXTURE_RGB_TOLERANCE else None)
    passed = (max_abs <= ROW_RGB_MAX and row_stats["rgb_mean_abs"] <= ROW_RGB_MEAN
              and strip_stats["rgb_mean_abs"] <= ROW_RGB_MEAN and (trace is None or is_row_roundoff(trace))
              and changed / alt_unpadded.size <= 1e-5
              and abs(alternate_metrics["psnr"] - reference_metrics["psnr"]) <= 1e-4
              and abs(alternate_metrics["ssim"] - reference_metrics["ssim"]) <= 1e-5)
    return {
        "reference_rows": rows,
        "alternate_rows": ALTERNATE_ROWS,
        "rgb_halo_rows": 1,
        "alternate": row_stats,
        "boundary": rgb_difference(alternate[:, :, at_boundary, :], reference[:, :, at_boundary, :]),
        "single_full_width_strip": {"hr_rows": [strip_start, strip_stop], **strip_stats},
        "alternate_quantized_channel_changes": changed,
        "alternate_metrics": alternate_metrics,
        "trace": trace,
        "passed": passed,
    }


def local_row_check(head, fields):
    import numpy as np
    from drct_ms.evaluation import to_bgr_uint8

    height = fields[0].shape[2]
    reference = alternate_decode(head, fields, height)
    results = {}
    for rows in (head.chunk_rows, ALTERNATE_ROWS):
        prediction = alternate_decode(head, fields, rows)
        stats = rgb_difference(prediction, reference)
        trace = (trace_row_difference(head, fields, reference, prediction, height, rows)
                 if stats["rgb_max_abs"] > FIXTURE_RGB_TOLERANCE else None)
        changed = int(np.count_nonzero(to_bgr_uint8(reference) != to_bgr_uint8(prediction)))
        if (stats["rgb_max_abs"] > ROW_RGB_MAX or stats["rgb_mean_abs"] > ROW_RGB_MEAN
                or (trace is not None and not is_row_roundoff(trace)) or changed / reference.size > 1e-4):
            raise AssertionError(f"LR64 strip parity failed for {rows} rows: {stats}, {changed} changes, {trace}")
        results[str(rows)] = {**stats, "quantized_channel_changes": changed, "trace": trace}
    return results


def render_coarse_probe(head, global_fields, local_fields, origin, core, use_local_coarse):
    """Keep the global coefficient/features and swap only the sampled second basis."""
    from drct_ms.models.fiper_reconstruction import combine_features, periodic_basis, sample_basis

    top, left, bottom, right = core
    y0, x0, y1, x1 = top - 1, left - 1, bottom + 1, right + 1
    hr, basis = global_fields
    h, w = hr.shape[2:]
    fine = sample_basis(basis[0], h, w, 1, y0, y1)[:, :, :, x0:x1]
    if use_local_coarse:
        ly, lx = origin
        local_hr, local_basis = local_fields
        lh, lw = local_hr.shape[2:]
        coarse = sample_basis(local_basis[1], lh, lw, 2, y0 - ly, y1 - ly)[:, :, :, x0 - lx:x1 - lx]
    else:
        coarse = sample_basis(basis[1], h, w, 2, y0, y1)[:, :, :, x0:x1]
    coefficients = head.to_coefficients(hr[:, :, y0:y1, x0:x1])
    features = combine_features(coefficients, periodic_basis((fine, coarse), head.frequencies), head.product)
    return (head.to_rgb(head.activate(head.project(features)))[:, :, 1:-1, 1:-1] + head.mean).asnumpy()


def window_checks(head, features, fields, reference, official, target, image_dir, support_origin, prefix):
    import numpy as np

    # LR16 leaves at least 16 LR pixels of context in both LR64 positions.
    support = 16
    y, x = support_origin
    core = hr_box((y, x, y + support, x + support))
    top, left, bottom, right = core
    ref = reference[box_slice(core)]
    e0 = official[box_slice(core)]
    truth = target[top:bottom, left:right]
    original = evaluate(ref, e0, truth)
    print(f"  fixed-backbone windows ({prefix})", flush=True)
    windows = []
    small_rows = None
    for size in (64, 128):
        for shift in (0, 16):
            margin = (size - support) // 2 - 8
            iy, ix = y - margin - shift, x - margin - shift
            origin = (SCALE * iy, SCALE * ix)
            local_box = (top - origin[0], left - origin[1], bottom - origin[0], right - origin[1])
            local_fields = head.fields(features[:, :, iy:iy + size, ix:ix + size])
            if size == 64 and shift == 0 and prefix == "center":
                small_rows = local_row_check(head, local_fields)
            ltop, lleft, lbottom, lright = local_box
            local = (head.decode_rows(*local_fields, ltop, lbottom) + head.mean).asnumpy()[:, :, :, lleft:lright]
            control = render_coarse_probe(head, fields, local_fields, origin, core, False)
            control_difference = rgb_difference(control, ref)
            if control_difference["rgb_max_abs"] > ROW_RGB_MAX or control_difference["rgb_mean_abs"] > ROW_RGB_MEAN:
                raise AssertionError(f"Global-only coarse probe disagrees with row decoder: {control_difference}")
            hybrid = render_coarse_probe(head, fields, local_fields, origin, core, True)
            for name, prediction in (("local", local), ("coarse_only", hybrid)):
                store_error(image_dir / f"window-{prefix}-{size}-{shift}-{name}-vs-full.png",
                            np.abs(prediction - ref).mean(axis=(0, 1)))
            windows.append({
                "size_lr": size, "offset_lr": shift, "origin_lr": [iy, ix],
                "box_lr": [iy, ix, iy + size, ix + size], "local_support_hr": list(local_box),
                "local_basis_hw": [list(value.shape[2:]) for value in local_fields[1]],
                "global_only_control": control_difference,
                "local": {**evaluate(local, e0, truth), **rgb_difference(local, ref)},
                "coarse_only": {**evaluate(hybrid, e0, truth), **rgb_difference(hybrid, ref)},
            })
    return {"support_hr": list(core), "full": original, "lr64_vs_unchunked": small_rows, "windows": windows}


def interior_origins(student, official, padded_hw):
    import numpy as np

    # Both LR128 placements fit 64 LR pixels before and 80 after the
    # support origin. Keep the alternate probe inside the unpadded image.
    h, w = padded_hw
    y = ((h - 16) // (2 * WINDOW)) * WINDOW
    x = ((w - 16) // (2 * WINDOW)) * WINDOW
    error = np.abs(student - official).mean(axis=(0, 1))
    limit_y, limit_x = min(h, error.shape[0] // SCALE), min(w, error.shape[1] // SCALE)
    block = WINDOW * SCALE
    highest = max(
        ((i, j) for i in range(64, limit_y - 80 + 1, WINDOW) for j in range(64, limit_x - 80 + 1, WINDOW)
         if (i, j) != (y, x)),
        key=lambda point: error[point[0] * SCALE:(point[0] * SCALE + block),
                                point[1] * SCALE:(point[1] * SCALE + block)].mean(),
    )
    return {"center": (y, x), "high_teacher_error": highest}


def region_metrics(prediction, teacher, truth, mask):
    import numpy as np
    from drct_ms.evaluation import to_bgr_uint8, to_y_channel

    y = to_y_channel(to_bgr_uint8(prediction)[mask])[..., 0]
    difference = y.astype(np.float64) - truth[mask]
    mse = float(np.mean(difference ** 2))
    delta = np.abs(prediction[0, :, mask] - teacher[0, :, mask])
    return {"pixels": int(mask.sum()), "psnr": float(20 * np.log10(255 / np.sqrt(mse))),
            "teacher_l1": float(delta.mean(dtype=np.float64))}


def tile_check(ms, teacher, projection, head, padded, official, student, target, image_dir):
    import numpy as np
    from drct_ms.evaluation import to_y_channel

    # 96 LR core plus 16 LR context per interior side. Final cores retain the
    # global reflect padding, and every input tile stays on the same 16 LR grid.
    step, halo, seam_half_width = 96, 16, 16
    h, w = padded.shape[2:]
    outputs = [np.empty((1, 3, h * SCALE, w * SCALE), dtype=np.float32) for _ in range(2)]
    tiles = []
    print("  independent E0 and student tiles", flush=True)
    for y in range(0, h, step):
        for x in range(0, w, step):
            y1, x1 = min(h, y + step), min(w, x + step)
            a, b, c, d = max(0, y - halo), max(0, x - halo), min(h, y1 + halo), min(w, x1 + halo)
            tile_box = (a, b, c, d)
            dst = (y, x, y1, x1)
            crop = (y - a, x - b, y1 - a, x1 - b)
            features, rgb = frozen_targets(ms, teacher, padded[box_slice(tile_box)])
            for canvas, tensor in zip(outputs, (rgb, head(projection(features))), strict=True):
                canvas[box_slice(hr_box(dst))] = tensor.asnumpy()[box_slice(hr_box(crop))]
            tiles.append({"input_lr": list(tile_box), "output_hr": list(hr_box(dst)),
                          "crop_in_tile_hr": list(hr_box(crop)), "local_pad_lr": [0, 0]})
    th, tw = target.shape[:2]
    e0_tiles, student_tiles = (value[:, :, :th, :tw] for value in outputs)
    seam = np.zeros((th, tw), dtype=bool)
    for y in range(step * SCALE, th, step * SCALE):
        seam[y - seam_half_width:y + seam_half_width, :] = True
    for x in range(step * SCALE, tw, step * SCALE):
        seam[:, x - seam_half_width:x + seam_half_width] = True
    valid = np.zeros_like(seam)
    valid[4:-4, 4:-4] = True
    truth_y = to_y_channel(target)[..., 0]
    regions = {}
    for label, (prediction, comparison) in {
        "e0_full": (official, official), "e0_tiled": (e0_tiles, official),
        "student_full": (student, official), "student_tiled_vs_full_e0": (student_tiles, official),
        "student_tiled_vs_tiled_e0": (student_tiles, e0_tiles),
    }.items():
        regions[label] = {
            "whole": evaluate(prediction, comparison, target),
            "seam": region_metrics(prediction, comparison, truth_y, valid & seam),
            "interior": region_metrics(prediction, comparison, truth_y, valid & ~seam),
        }
        if label != "e0_full":
            store_error(image_dir / f"{label}-rgb-l1.png", np.abs(prediction - comparison).mean(axis=(0, 1)))
    return {"core_lr": step, "halo_lr": halo, "seam_half_width_hr": seam_half_width,
            "outer_shave_hr": 4, "tiles": tiles, "metrics": regions}


def write_table(path, rows):
    table = []
    for row in rows:
        image = row["id"]
        for name, values in row.get("tile_check", {}).get("metrics", {}).items():
            for region, stats in values.items():
                table.append({"id": image, "probe": name, "region": region,
                              **{key: stats.get(key, "") for key in ("psnr", "ssim", "teacher_l1")}})
        for region, head in row.get("window_checks", {}).items():
            table.append({"id": image, "probe": "head_full", "region": region, **head["full"]})
            for window in head["windows"]:
                for label in ("local", "coarse_only"):
                    table.append({"id": image, "probe": f"{label}_{window['size_lr']}_{window['offset_lr']}",
                                  "region": region, **{key: window[label][key]
                                  for key in ("psnr", "ssim", "teacher_l1")}})
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, ("id", "probe", "region", "psnr", "ssim", "teacher_l1"))
        writer.writeheader()
        writer.writerows(table)


def main():
    require_cloud_workspace()
    import numpy as np
    from drct_ms.checkpoint import load_checkpoint_strict, sha256
    from drct_ms.evaluation import input_from_bgr, reflect_pad_to_window, to_bgr_uint8, unpad_output

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "pretrained", "checkpoint", "baseline", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--images", nargs="+", choices=VALID_IMAGES, default=("0892", "0879"))
    args = parser.parse_args()
    if len(set(args.images)) != len(args.images):
        parser.error("Image IDs must be distinct")
    began = time.perf_counter()
    plan = read_json(PLAN)
    baseline = read_json(args.baseline)
    parent = read_json(args.checkpoint / "report.json")
    label = "factorized_ema_10000"
    dataset = div2k_dataset(args.dataset, plan)
    if (not baseline["complete"] or not baseline["official_exact"] or parent["completed_steps"] != 10000
            or parent["identity"] != baseline["identity"]
            or parent["identity"]["supervision"] != "official_teacher_rgb_l1"
            or tuple(row["id"] for row in baseline["rows"]) != VALID_IMAGES
            or tuple(pair["id"] for pair in dataset.valid_pairs) != VALID_IMAGES
            or dataset.manifest_sha256 != parent["identity"]["fork"]["dataset_manifest_sha256"]):
        raise ValueError("Expected the historical eight and audited Stage C teacher checkpoint")
    ms, teacher, info = load_model(args.pretrained, "pynative", plan["training"]["seed"], BACKEND)
    if info["checkpoint_sha256"] != parent["identity"]["fork"]["base_sha256"] or ms.__version__ != "2.7.2":
        raise ValueError("Official weights or MindSpore version differs from Stage C")
    head = build_head(plan, "factorized", plan["capacity"]["eval_chunk_rows"])
    projection = new_projection(ms, teacher.conv_before_upsample)
    paths = {name: args.checkpoint / f"factorized_{name}_ema.ckpt" for name in ("head", "projection")}
    digests = {name: sha256(path) for name, path in paths.items()}
    if baseline["checkpoints"][label] != digests or digests != {
        name: parent["artifacts"]["factorized"][name]["ema_sha256"] for name in paths
    }:
        raise ValueError("Head or projection checkpoint differs from the historical EMA")
    for name, model in (("head", head), ("projection", projection)):
        load_checkpoint_strict(model, paths[name])
        model.set_train(False)
    output = create_output(args.output)
    expected = {row["id"]: row for row in baseline["rows"]}
    pairs = {pair["id"]: pair for pair in dataset.valid_pairs}
    report = {"complete": False, "environment": environment(ms, "pynative", BACKEND), "rows": [],
              "dataset_sha256": dataset.manifest_sha256, "official_sha256": info["checkpoint_sha256"],
              "baseline_report_sha256": sha256(args.baseline), "parent_report_sha256": sha256(
                  args.checkpoint / "report.json"), "checkpoint_sha256": digests,
              "code_sha256": sha256(__file__), "protocol": baseline["protocol"],
              "map_white_rgb_l1": 0.05, "fixture_rgb_tolerance": FIXTURE_RGB_TOLERANCE,
              "trained_row_rgb_max": ROW_RGB_MAX, "trained_row_rgb_mean_max": ROW_RGB_MEAN,
              "swin_windows_lr": {"body": [16, 8], "basis": [head.window, head.window // 2]}}
    ms.runtime.reset_peak_memory_stats()
    for key in args.images:
        started = time.perf_counter()
        print(f"{key} full image", flush=True)
        image_dir = output / key
        image_dir.mkdir()
        lr, target, trim = dataset.read_pair(key)
        padded, layout = reflect_pad_to_window(input_from_bgr(lr), WINDOW)
        x, rgb = frozen_targets(ms, teacher, padded)
        official = unpad_output(rgb.asnumpy(), layout)
        e0_bgr = to_bgr_uint8(official)
        e0_hash = hashlib.sha256(e0_bgr.tobytes()).hexdigest()
        features = projection(x)
        fields = head.fields(features)
        reference = alternate_decode(head, fields, head.chunk_rows)
        student = unpad_output(reference, layout)
        official_stats = evaluate(official, official, target)
        student_stats = evaluate(student, official, target)
        prior = expected[key]
        pair = pairs[key]
        for role in ("lr", "hr"):
            if prior[f"{role}_sha256"] != pair[role]["sha256"]:
                raise AssertionError(f"Input identity changed for {key}/{role}")
        if e0_hash != prior["official"]["prediction_sha256"] or any(
            abs(stats[metric] - previous[metric]) > 1e-9
            for stats, previous, metric_names in (
                (official_stats, prior["official"], ("psnr", "ssim")),
                (student_stats, prior[label], ("psnr", "ssim", "teacher_l1")),
            ) for metric in metric_names
        ):
            raise AssertionError(f"Historical full-image prediction differs on {key}")
        padding = [padded.shape[2] - layout[0], padded.shape[3] - layout[1]]
        row = {"id": key, "input_hashes": {role: pair[role]["sha256"] for role in ("lr", "hr")}, **trim,
               "lr_original_hw": list(layout), "lr_padded_hw": list(padded.shape[2:]), "lr_reflect_bottom_right": padding,
               "hr_padded_hw": list(reference.shape[2:]), "hr_unpad_box": [0, 0, *target.shape[:2]],
               "hr_metric_box": [4, 4, target.shape[0] - 4, target.shape[1] - 4],
               "basis_hw": [list(value.shape[2:]) for value in fields[1]],
               "e0_prediction_sha256": e0_hash, "full_e0": official_stats, "full_student": student_stats}
        store_error(image_dir / "full-student-vs-e0.png", np.abs(student - official).mean(axis=(0, 1)))
        print(f"  E0 {official_stats['psnr']:.5f}, student {student_stats['psnr']:.5f}, checking rows", flush=True)
        row["row_check"] = row_check(head, fields, reference, target, official, head.chunk_rows)
        report["rows"].append(row)
        write_json(output / "report.json", report)
        if not row["row_check"]["passed"]:
            raise AssertionError(f"HR row parity failed on {key}")
        row["window_checks"] = {
            name: window_checks(head, features, fields, reference, official, target, image_dir, origin, name)
            for name, origin in interior_origins(student, official, padded.shape[2:]).items()
        }
        del fields, features, x, rgb, reference
        row["tile_check"] = tile_check(ms, teacher, projection, head, padded, official, student, target, image_dir)
        row["wall_seconds"] = time.perf_counter() - started
        print(f"  finished {key} in {row['wall_seconds']:.1f}s", flush=True)
        write_json(output / "report.json", report)
    if any(sha256(path) != digests[name] for name, path in paths.items()):
        raise AssertionError("The Stage C checkpoint changed during inference")
    report.update(complete=True, wall_seconds=time.perf_counter() - began, peak_bytes={
        "allocated": ms.runtime.max_memory_allocated(), "reserved": ms.runtime.max_memory_reserved()
    })
    write_table(output / "per-image.csv", report["rows"])
    write_json(output / "report.json", report)


if __name__ == "__main__":
    main()
