"""Run the selected O3 and O4 studies on the locked final benchmark inputs."""

import argparse
import csv
import hashlib
from pathlib import Path
import shutil
from statistics import mean
import tarfile

from tools.cloud_guard import require_cloud_workspace

require_cloud_workspace()

from drct_ms.evaluation import (PROTOCOLS, file_sha256, input_from_bgr, metrics, read_bgr,
                                reflect_pad_to_window, to_bgr_uint8, to_y_channel, unpad_output)
from tools.evaluate_final_benchmarks import LOCK, read_pair, verified_datasets, verified_weights, work_path
from tools.experiment import OFFICIAL, environment, load_model, parameter_digest, read_json, source_hashes, write_json
from tools.final_benchmark_shards import SLICE1_AUDIT, exclusive_lock, pair_key, row_key, verified_baseline, verified_visuals
from tools.final_benchmark_visuals import render_roi, save_image


FIPER_SHA = "276a969654dbb10e9f36acf084e98fa98d19763cf516d9677dc3043d45a78d3c"
BACKEND = "matmul_chunked"
ORIGINS = ((0, 0), (0, 4), (4, 0))
PROTOCOL = PROTOCOLS["y_shave4"]


def resumable(path, identity, pairs, evaluate, artifacts=None):
    report = read_json(path) if path.is_file() else {"identity": identity, "rows": []}
    rows = report["rows"]
    if (report["identity"] != identity or len(rows) > len(pairs)
            or list(map(row_key, rows)) != list(map(pair_key, pairs[:len(rows)]))):
        raise ValueError(f"Cannot resume a different input prefix: {path}")
    for row in rows:
        if artifacts is not None:
            artifacts(row)
    for pair in pairs[len(rows):]:
        image_id, lr_sha, hr_sha = pair_key(pair)
        rows.append({"id": image_id, "lr_sha256": lr_sha, "hr_sha256": hr_sha, **evaluate(pair)})
        write_json(path, report)
        print(f"{path.parent.name} {len(rows)}/{len(pairs)} {image_id}", flush=True)
    return report


def finish(directory, report, records, summary):
    part = directory / "per-image.csv.part"
    with part.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    part.replace(directory / "per-image.csv")
    write_json(directory / "report.json", {**report, "complete": True, "summary": summary})


def paired_error(first, shifted, axis, period_lr):
    """Round 19's paired sites and equal weighting of both near-phase groups."""
    import numpy as np

    height, width = first.shape
    period, scale, margin = period_lr * 4, 4, 64
    yy, xx = np.ogrid[:height, :width]
    interior = (yy >= margin) & (yy < height - margin) & (xx >= margin) & (xx < width - margin)
    coordinate = xx if axis == "x" else yy

    def distance(offset):
        residue = (coordinate + 0.5 + offset) % period
        return np.minimum(residue, period - residue)

    base_dist, moved_dist = distance(0), distance(16)
    near_base = interior & (base_dist <= scale) & (moved_dist >= 3 * scale)
    near_moved = interior & (moved_dist <= scale) & (base_dist >= 3 * scale)
    if not near_base.any() or not near_moved.any():
        raise ValueError("No matched sites for the fixed margins")
    first_near, first_far = first[near_base], first[near_moved]
    shifted_near, shifted_far = shifted[near_moved], shifted[near_base]
    near = float((first_near.mean() + shifted_near.mean()) / 2)
    far = float((shifted_far.mean() + first_far.mean()) / 2)
    return {"near_mse": near, "far_mse": far, "mse_delta": near - far,
            "near_base_delta": float((first_near - shifted_far).mean()),
            "near_moved_delta": float((shifted_near - first_far).mean()),
            "near_base_pixels": int(near_base.sum()), "near_moved_pixels": int(near_moved.sum())}


def diagnose(args, datasets, provenance):
    import numpy as np
    from drct_ms.phase_ensemble import reflect_pad_from_origin

    ms, model, official = load_model(OFFICIAL, "pynative", 0, BACKEND)
    if model.window_size != 16:
        raise ValueError("Expected the frozen 16 LR window")
    for name in ("Set14", "Urban100"):
        dataset = datasets[name]
        directory = args.output / "o3" / name
        directory.mkdir(parents=True, exist_ok=True)
        identity = {**provenance, "dataset": name, "manifest_sha256": dataset["audit"]["manifest_sha256"],
                    "weight_sha256": official["checkpoint_sha256"], "environment": environment(ms, "pynative", BACKEND),
                    "window_lr": 16, "excluded_margin_lr": 16, "phase_offset_lr": 4, "origins": [list(o) for o in ORIGINS],
                    "grid_periods_lr": {"round19": 8, "unshifted_grid": 16}, "near_lr": 1, "far_lr": 3}

        def evaluate(pair):
            lr, hr = read_pair(dataset["directory"], pair)
            value = input_from_bgr(lr)
            h, w = lr.shape[:2]
            target = to_y_channel(hr)[..., 0].astype(np.float64)
            origins = sorted(ORIGINS, key=lambda o: ((h + o[0] + 15) // 16) * ((w + o[1] + 15) // 16), reverse=True)
            errors = {}
            for top, left in origins:
                packed = reflect_pad_from_origin(value, 16, top, left)
                rgb = model(ms.Tensor(packed)).asnumpy()
                view = rgb[:, :, top * 4:(top + h) * 4, left * 4:(left + w) * 4]
                errors[top, left] = (to_y_channel(to_bgr_uint8(view))[..., 0].astype(np.float64) - target) ** 2
            return {label: {axis: paired_error(errors[0, 0], errors[offset], axis, period)
                            for axis, offset in (("x", (0, 4)), ("y", (4, 0)))}
                    for label, period in identity["grid_periods_lr"].items()}

        report = resumable(directory / "report.json", identity, dataset["pairs"], evaluate)
        summary, records = {}, []
        for label in identity["grid_periods_lr"]:
            summary[label] = {}
            for axis in ("x", "y"):
                rows = report["rows"]
                stats = [row[label][axis] for row in rows]
                near, far = (mean(row[key] for row in stats) for key in ("near_mse", "far_mse"))
                summary[label][axis] = {"near_mse": near, "far_mse": far, "increase_percent": (near / far - 1) * 100,
                                        "near_worse_images": sum(row["mse_delta"] > 0 for row in stats), "images": len(rows)}
                records.extend({"id": row["id"], "lr_sha256": row["lr_sha256"], "hr_sha256": row["hr_sha256"],
                                "grid": label, "axis": axis, **row[label][axis]} for row in rows)
        finish(directory, report, records, summary)


def fiper_inputs(archive_path, directory):
    if file_sha256(archive_path) != FIPER_SHA:
        raise ValueError("FIPER archive SHA differs")
    directory.mkdir(parents=True, exist_ok=True)
    names = ("report.json", "factorized_projection_ema.ckpt", "factorized_head_ema.ckpt")
    with tarfile.open(archive_path) as bundle:
        for name in names:
            member = bundle.getmember("step11000/" + name)
            path = directory / name
            if not member.isfile():
                raise ValueError(f"Expected regular FIPER archive member: {name}")
            part = path.with_suffix(".part")
            with bundle.extractfile(member) as source, part.open("wb") as destination:
                shutil.copyfileobj(source, destination)
            part.replace(path)
    return read_json(directory / names[0])


def evaluate_fiper(args, dataset, baseline, previews, provenance):
    from drct_ms.checkpoint import load_checkpoint_strict
    from tools.study_fiper_direct import PLAN, build_head, load_backbones
    from tools.study_fiper_projection import new_projection, projection_input

    directory = args.output / "o4" / "Set14"
    weight_dir = args.output / "o4" / "step11000"
    original = fiper_inputs(args.fiper_archive, weight_dir)
    if original["completed_steps"] != 11000:
        raise ValueError("FIPER archive step mismatch")
    ms, _, backbone, inherited = load_backbones(OFFICIAL, 0, with_teacher=False)
    plan = read_json(PLAN)
    if inherited["inherited_tensor_count"] != 910:
        raise ValueError("Expected 910 official tensors on the headless backbone")
    projection = new_projection(ms, backbone.conv_before_upsample)
    head = build_head(plan, "factorized", plan["capacity"]["eval_chunk_rows"])
    state = {}
    for label, model, expected in (("projection", projection, 2), ("head", head, 72)):
        path = weight_dir / f"factorized_{label}_ema.ckpt"
        digest = file_sha256(path)
        if digest != original["artifacts"]["factorized"][label]["ema_sha256"]:
            raise ValueError(f"FIPER {label} EMA checkpoint SHA-256 differs")
        load_checkpoint_strict(model, path)
        model.set_train(False)
        params = model.parameters_dict()
        supplied = ms.load_checkpoint(str(path))
        if len(params) != expected or any(value.asnumpy().tobytes() != supplied[key].asnumpy().tobytes()
                                          for key, value in params.items()):
            raise ValueError(f"FIPER {label} parameter count or byte readback differs")
        state[label] = {"sha256": digest, "tensors": expected, "tensor_sha256": parameter_digest(model)}
    identity = {**provenance, "dataset": "Set14", "manifest_sha256": dataset["audit"]["manifest_sha256"],
                "fiper_archive_sha256": FIPER_SHA, "checkpoint_step": 11000, "backbone": inherited, "weights": state,
                "chunk_rows": plan["capacity"]["eval_chunk_rows"], "protocol": PROTOCOL,
                "environment": environment(ms, "pynative", BACKEND)}
    directory.mkdir(parents=True, exist_ok=True)

    def visual_path(image_id):
        return args.output / "visuals" / "Set14" / image_id

    def evaluate(pair):
        image_id = pair["id"]
        lr, hr = read_pair(dataset["directory"], pair)
        packed, original_size = reflect_pad_to_window(input_from_bgr(lr), 16)
        features = projection_input(backbone, ms.Tensor(packed, ms.float32))
        image = to_bgr_uint8(unpad_output(head(projection(features)).asnumpy(), original_size))
        scores = metrics(image, hr)
        row = {**scores, **{f"delta_{key}": scores[key] - baseline[image_id][key] for key in ("psnr", "ssim")},
               "rgb_sha256": hashlib.sha256(image.tobytes()).hexdigest()}
        if image_id in previews:
            out = visual_path(image_id)
            out.mkdir(parents=True, exist_ok=True)
            labels = {"bicubic": "Bicubic x4", "fiper_11000": "DRCT-L-F-Small 11k", "single": "Official DRCT-L", "gt": "GT"}
            paths = {key: out / f"{key}.png" for key in labels}
            for key in ("bicubic", "single", "gt"):
                shutil.copyfile(args.baseline / "visuals/Set14" / image_id / paths[key].name, paths[key])
            save_image(paths["fiper_11000"], image)
            render_roi(out, labels, paths, read_bgr(paths["gt"]))
            row["visual_sha256"] = {path.name: file_sha256(path) for path in sorted(out.iterdir()) if path.is_file()}
        return row

    def check_visual(row):
        if row["id"] in previews and any(file_sha256(visual_path(row["id"]) / name) != digest
                                         for name, digest in row["visual_sha256"].items()):
            raise ValueError(f"Corrupt FIPER visual for {row['id']}")

    report = resumable(directory / "report.json", identity, dataset["pairs"], evaluate, check_visual)
    rows = report["rows"]
    keys = ("psnr", "ssim", "delta_psnr", "delta_ssim")
    summary = {**{key: mean(row[key] for row in rows) for key in keys},
               "official_psnr": mean(row["psnr"] for row in baseline.values()),
               "official_ssim": mean(row["ssim"] for row in baseline.values())}
    records = [{key: row[key] for key in ("id", "lr_sha256", "hr_sha256", *keys, "rgb_sha256")} for row in rows]
    finish(directory, report, records, summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("o3", "o4"), required=True)
    for name in ("data", "baseline", "output", "fiper-archive"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    args.data, args.baseline, args.output, args.fiper_archive = map(
        work_path, (args.data, args.baseline, args.output, args.fiper_archive))
    config = read_json(LOCK)
    datasets = verified_datasets(args.data, config["datasets"], decode=False)
    official = config["weights"]["official"]
    verified_weights({"official": official})
    baselines = {name: verified_baseline(args.baseline, SLICE1_AUDIT, name, dataset,
                                        official["checkpoint_sha256"], PROTOCOL) for name, dataset in datasets.items()}
    identity = {"source": source_hashes(), "entry_sha256": file_sha256(Path(__file__)),
                "slice1_audit_sha256": file_sha256(SLICE1_AUDIT)}
    with exclusive_lock(args.output / ".slice4.lock"):
        if args.task == "o3":
            diagnose(args, datasets, identity)
        else:
            verified_visuals(args.baseline, config["visuals"])
            evaluate_fiper(args, datasets["Set14"], baselines["Set14"], config["visuals"]["Set14"], identity)


if __name__ == "__main__":
    main()
