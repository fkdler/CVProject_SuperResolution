"""Preflight or run a frozen final DRCT-L ×4 benchmark slice on ModelArts."""

import argparse
from contextlib import ExitStack
import csv
import fcntl
import json
import os
from pathlib import Path
import shutil
import statistics
import tempfile
import time

from tools.cloud_guard import require_cloud_workspace

require_cloud_workspace()

from drct_ms.evaluation import (PROTOCOLS, file_sha256, input_from_bgr, metrics, read_bgr,
                                reflect_pad_to_window, to_bgr_uint8, unpad_output)
from tools.experiment import (NETWORK, OFFICIAL, ROOT, WORK, environment, load_model, read_json,
                              source_hashes, write_json)
from tools.fetch_set14 import png_header
from tools.final_benchmark_visuals import save_image, save_references, render_if_complete
from tools.final_benchmark_shards import (FOUR_ORIGINS, HISTORICAL_SET14, REFERENCES, SLICE1_AUDIT, build_plan,
                                         exclusive_lock, launch_shards, row_key, shard_path, validate_checkpoint,
                                         verified_baseline, verified_visuals)
from tools.study_d4_early_exit import GROUPS as ROUND11
from tools.study_d4_view_budget import CONTROLS, shared_view_predictions
from tools.study_multi_origin_fusion import BACKEND, MARGIN, RAMP, four_origin_prediction


LOCK = ROOT / "configs/final_benchmarks_x4.json"
VIEWS = {name: CONTROLS[name] for name in ("single", "hflip", "rotations4", "d4")}
VIEWS = {"single": VIEWS["single"], "hflip": VIEWS["hflip"],
         "rotations3": ROUND11["opposite_plus_counterclockwise3"],
         "rotations4": VIEWS["rotations4"], "d4": VIEWS["d4"]}
SLICES = {2: ("Set5", "BSD100", "DIV2K-24", "Set14"), 3: ("Urban100",)}


def work_path(path):
    path = path.resolve()
    if path == WORK or not path.is_relative_to(WORK):
        raise ValueError("Use dedicated input/output directories below the ModelArts work volume")
    return path


def check_hash(path, expected):
    actual = file_sha256(path)
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {path}: {actual}")
    return actual


def read_pair(directory, pair):
    lr = read_bgr(directory / pair["lr"]["file"])
    hr = read_bgr(directory / pair["hr"]["file"])
    h, w = lr.shape[:2]
    # Official DIV2K LR uses modcrop; retain the archived HR bytes and crop only for evaluation.
    return lr, hr[:4 * h, :4 * w]


def verified_datasets(data, locked, *, decode=True):
    datasets = {}
    for name, spec in locked.items():
        directory = data / name
        manifest = directory / "manifest.json"
        check_hash(manifest, spec["manifest_sha256"])
        document = read_json(manifest)
        pairs = document["pairs"]
        ids = [p["id"] for p in pairs]
        if len(ids) != spec["pairs"] or ids != sorted(set(ids)):
            raise ValueError(f"Invalid dataset pair IDs: {name}")
        seen, shapes, cropped = set(), {}, []
        for pair in pairs:
            dimensions = {}
            for role in ("lr", "hr"):
                meta = pair[role]
                path = directory / meta["file"]
                if (not path.resolve().is_relative_to(directory) or path in seen
                        or path.stat().st_size != meta["bytes"]):
                    raise ValueError(f"Invalid PNG path or byte count: {path}")
                seen.add(path)
                check_hash(path, meta["sha256"])
                header = png_header(path)
                if header["bit_depth"] != 8 or ("png" in meta and meta["png"] != header):
                    raise ValueError(f"Invalid PNG header: {path}")
                dimensions[role] = (header["height"], header["width"])
                if decode and read_bgr(path).shape[:2] != dimensions[role]:
                    raise ValueError(f"Decoded geometry differs from the PNG header: {path}")
            lr_hw, hr_hw = dimensions["lr"], dimensions["hr"]
            surplus = tuple(hr - 4 * lr for hr, lr in zip(hr_hw, lr_hw, strict=True))
            if not all(0 <= n <= (3 if name == "DIV2K-24" else 0) for n in surplus):
                raise ValueError(f"×4 geometry mismatch: {name}/{pair['id']}: {dimensions}")
            if any(surplus):
                cropped.append(pair["id"])
            shapes[pair["id"]] = lr_hw
        if seen != set(directory.rglob("*.png")):
            raise ValueError(f"Unexpected PNG files: {name}")
        datasets[name] = {"directory": directory, "pairs": pairs, "lr_shapes": shapes, "audit": {
            "pairs": len(pairs), "verified_pngs": len(seen), "manifest_sha256": spec["manifest_sha256"],
            "largest_lr_by_area_hw": max(shapes.values(), key=lambda hw: hw[0] * hw[1]), "modcrop_ids": cropped,
            "source": document["source"],
        }}
    return datasets


def verified_weights(locked):
    expected_network = read_json(NETWORK)["network_g"]
    paths = {}
    for label, item in locked.items():
        path = OFFICIAL.with_name(item["stem"] + ".ckpt")
        check_hash(path, item["checkpoint_sha256"])
        sidecar = path.with_suffix(".json")
        check_hash(sidecar, item["sidecar_sha256"])
        meta = read_json(sidecar)
        if meta["checkpoint_sha256"] != item["checkpoint_sha256"] or meta["config"] != expected_network:
            raise ValueError(f"Wrong checkpoint provenance: {label}")
        if label != "official" and (meta["kind"] != "stage5_26_inference_export" or meta["step"] != 512
                or meta["arm"] != label[-1].upper() or meta["branch"] != "model" or meta["alpha"] != 1.0
                or meta["parameter_tensors"] != 916 or meta["readback_bitwise_tensors"] != 916
                or meta["weights_sha256"] != meta["evaluation_alpha1_weights_sha256"]
                or meta["official_weight_sha256"] != locked["official"]["checkpoint_sha256"]):
            raise ValueError(f"Wrong round 26 inference provenance: {label}")
        paths[label] = path
    return paths


def predictions(ms, model, lr, group):
    from drct_ms.self_ensemble import ENSEMBLE_VIEWS

    image = input_from_bgr(lr)
    if group == "four_normalized":
        result, times = four_origin_prediction(ms, model, image)
        yield group, to_bgr_uint8(result.asnumpy()), sum(times.values())
        return
    padded, size = reflect_pad_to_window(image, model.window_size)
    value = ms.Tensor(padded, ms.float32)
    groups = VIEWS if group == "official" else {group: (0,)}
    sums, seconds = shared_view_predictions(ms, model, value, ENSEMBLE_VIEWS["d4"], groups)
    for name, views in groups.items():
        total = sums.pop(name)
        result = total if len(views) == 1 else total / len(views)
        yield name, to_bgr_uint8(unpad_output(result.asnumpy(), size)), seconds[name]


def evaluate_pair(ms, model, directory, pair, group, visual, *, render=True):
    lr, hr = read_pair(directory, pair)
    if visual and group == "official":
        save_references(visual, lr, hr)
    scores = {}
    for method, image, seconds in predictions(ms, model, lr, group):
        if visual and method in ("single", "d4", "r26_b", "four_normalized"):
            save_image(visual / f"{method}.png", image)
            if render:
                render_if_complete(visual)
        scores[method] = {**metrics(image, hr), "view_seconds": seconds}
    return {"id": pair["id"], "lr_sha256": pair["lr"]["sha256"], "hr_sha256": pair["hr"]["sha256"],
            "scores": scores}


def report_identity(name, dataset, group, identity, previews_only):
    return {"scope": "visuals_only" if previews_only else "full_dataset", "dataset": name, "group": group,
            "protocol": PROTOCOLS["y_shave4"], "dataset_manifest_sha256": dataset["audit"]["manifest_sha256"],
            **identity}


def evaluate_dataset(ms, model, output, name, dataset, variants, group, identity, previews_only):
    visual_ids = variants.get(name, [])
    pairs = [p for p in dataset["pairs"] if not previews_only or p["id"] in visual_ids]
    directory = output / "reports" / name / (group + ("-visuals" if previews_only else ""))
    directory.mkdir(parents=True, exist_ok=True)
    report_path = directory / "report.json"
    expected = report_identity(name, dataset, group, identity, previews_only)
    report = read_json(report_path) if report_path.exists() else {"identity": expected, "rows": []}
    rows = report["rows"]
    if report["identity"] != expected or len(rows) > len(pairs) or any(
            (row["id"], row["lr_sha256"], row["hr_sha256"]) != (p["id"], p["lr"]["sha256"], p["hr"]["sha256"])
            for row, p in zip(rows, pairs)):
        raise ValueError(f"Cannot resume from a different run or input prefix: {report_path}")
    if report.get("complete"):
        if len(rows) != len(pairs):
            raise ValueError(f"Incomplete row count for {report_path}")
        return
    for pair in pairs[len(rows):]:
        image_id = pair["id"]
        visual = output / "visuals" / name / image_id if image_id in visual_ids else None
        rows.append(evaluate_pair(ms, model, dataset["directory"], pair, group, visual))
        write_json(report_path, report)
        print(f"{name} {group} {len(rows)}/{len(pairs)} {image_id}", flush=True)

    baseline_path = output / "reports" / name / "official" / "report.json"
    baseline = {row["id"]: row["scores"]["single"] for row in rows} if group == "official" else {}
    if group == "four_normalized" and baseline_path.is_file():
        baseline = verified_baseline(output, SLICE1_AUDIT, name, dataset, expected["official_sha256"],
                                     expected["protocol"])
    elif not baseline and baseline_path.is_file():
        reference = read_json(baseline_path)
        reference_identity = reference["identity"]
        if (reference_identity["dataset_manifest_sha256"] != expected["dataset_manifest_sha256"]
                or reference_identity["source_sha256"] != expected["source_sha256"]
                or reference_identity["weights"] != {"official": expected["official_sha256"]}):
            raise ValueError(f"Official baseline identity differs: {baseline_path}")
        baseline = {row["id"]: row["scores"]["single"] for row in reference["rows"]}

    write_dataset_result(directory, report, baseline)


def write_dataset_result(directory, report, baseline):
    directory.mkdir(parents=True, exist_ok=True)
    rows = report["rows"]
    records = []
    for row in rows:
        for method, score in row["scores"].items():
            reference = baseline.get(row["id"])
            records.append({"id": row["id"], "method": method, "lr_sha256": row["lr_sha256"],
                            "hr_sha256": row["hr_sha256"], **score,
                            "delta_psnr": score["psnr"] - reference["psnr"] if reference else None,
                            "delta_ssim": score["ssim"] - reference["ssim"] if reference else None})
    summary = {}
    for method in rows[0]["scores"]:
        matched = [r for r in records if r["method"] == method]
        summary[method] = {k: statistics.mean(r[k] for r in matched)
                           for k in ("psnr", "ssim", "delta_psnr", "delta_ssim")
                           if all(r[k] is not None for r in matched)}
        summary[method]["view_seconds_total"] = sum(r["view_seconds"] for r in matched)
    temporary_csv = directory / "per_image.csv.part"
    with temporary_csv.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    temporary_csv.replace(directory / "per_image.csv")
    write_json(directory / "report.json", {**report, "complete": True, "summary": summary})


def load_soup(ms, model, paths):
    a, b = (ms.load_checkpoint(str(paths[key])) for key in ("r26_a", "r26_b"))
    for values in (a, b):
        if values.keys() != model.parameters_dict().keys() or any(
                values[key].shape != target.shape or values[key].dtype != target.dtype
                for key, target in model.parameters_dict().items()):
            raise ValueError("Soup inputs differ from model geometry")
    values = {key: ms.Parameter(a[key] * 0.5 + b[key] * 0.5, name=key) for key in a}
    missing, extra = ms.load_param_into_net(model, values, strict_load=True)
    if missing or extra:
        raise ValueError(f"Strict soup load failed: {missing}, {extra}")


def benchmark_inputs(args, *, decode=True):
    config = read_json(LOCK)
    datasets = verified_datasets(args.data, config["datasets"], decode=decode)
    for name, ids in config["visuals"].items():
        if not ids or not set(ids) <= {p["id"] for p in datasets[name]["pairs"]}:
            raise ValueError(f"Visual whitelist does not match {name}")
    return config, datasets


def benchmark_identity(official_sha):
    files = (Path(__file__), ROOT / "tools/final_benchmark_visuals.py", ROOT / "tools/study_d4_view_budget.py",
             ROOT / "tools/study_d4_early_exit.py", ROOT / "tools/study_multi_origin_fusion.py",
             ROOT / "tools/final_benchmark_shards.py")
    return {"lock_sha256": file_sha256(LOCK),
                "official_sha256": official_sha, "source_sha256": {**source_hashes(), **{
                    p.relative_to(ROOT).as_posix(): file_sha256(p) for p in files}},
                "views": {key: list(indices) for key, indices in VIEWS.items()}, "taper_hr": [MARGIN, RAMP]}


def run(args):
    from drct_ms.checkpoint import load_checkpoint_strict

    config, datasets = benchmark_inputs(args)
    weights = config["weights"]
    locked = weights if args.slice in (0, 1) else {"official": weights["official"]}
    paths = verified_weights(locked)
    ms, model, _ = load_model(paths["official"], "pynative", 0, BACKEND)
    hashes = {key: value["checkpoint_sha256"] for key, value in locked.items()}
    identity = {"environment": environment(ms, "pynative", BACKEND), **benchmark_identity(hashes["official"])}
    if args.slice == 0:
        started = time.time()
        for name in ("r26_a", "r26_b"):
            load_checkpoint_strict(model, paths[name])
        report = {"slice": 0, "forward_calls": 0, "elapsed_weight_checks_seconds": time.time() - started,
                  "strict_parameter_tensors_each": len(model.parameters_dict()), "weights": config["weights"],
                  "datasets": {name: dataset["audit"] for name, dataset in datasets.items()}, **identity}
        write_json(args.output / "slice0-preflight.json", report)
        print(json.dumps(report, indent=2), flush=True)
        return

    groups = ["official", "r26_a", "r26_b"] if args.slice == 1 else ["four_normalized"]
    if args.soup:
        groups.append("r26_soup")
    for group in groups:
        keys = ("r26_a", "r26_b") if group == "r26_soup" else (
            "official" if group == "four_normalized" else group,)
        if group == "r26_soup":
            load_soup(ms, model, paths)
        elif keys != ("official",):
            load_checkpoint_strict(model, paths[keys[0]])
        run_identity = {**identity, "weights": {name: hashes[name] for name in keys}}
        for name in datasets if args.slice == 1 else SLICES[args.slice]:
            evaluate_dataset(ms, model, args.output, name, datasets[name], config["visuals"], group,
                             run_identity, args.slice == 2 and name == "Set14")


def shard_identity(index, plan, common, visuals):
    return {"index": index, "num_shards": len(plan), "benchmark": common, "tasks": plan[index],
            "visuals": [[name, image_id] for name, ids in visuals.items() for image_id in ids]}


def run_shard(args, root, datasets, plan, visuals, weights, common, pairs):
    index = args.shard_index
    if os.getenv("ASCEND_RT_VISIBLE_DEVICES") != str(index):
        raise ValueError(f"Shard {index} requires ASCEND_RT_VISIBLE_DEVICES={index} before Python starts")
    directory = shard_path(root, index)
    with exclusive_lock(directory / ".evaluation.lock"):
        import mindspore as ms

        expected = shard_identity(index, plan, {**common, "environment": environment(ms, "pynative", BACKEND)}, visuals)
        checkpoint = directory / "progress.json"
        state = read_json(checkpoint) if checkpoint.is_file() else {"identity": expected, "entries": [], "complete": False}
        validate_checkpoint(state, expected, pairs, directory)
        if state["complete"]:
            print(f"Shard {index} is complete", flush=True)
            return
        paths = verified_weights({"official": weights})
        ms, model, _ = load_model(paths["official"], "pynative", 0, BACKEND)
        tasks, entries = plan[index], state["entries"]
        for task in tasks[len(entries):]:
            name, image_id = task["dataset"], task["id"]
            visual = directory / "visuals" / name / image_id if image_id in visuals.get(name, ()) else None
            row = evaluate_pair(ms, model, datasets[name]["directory"], pairs[name][image_id], FOUR_ORIGINS,
                                visual, render=False)
            item = {"dataset": name, "row": row}
            if visual:
                item["visual_sha256"] = file_sha256(visual / (FOUR_ORIGINS + ".png"))
            entries.append(item)
            state["complete"] = len(entries) == len(tasks)
            write_json(checkpoint, state)
            print(f"shard {index}: {len(entries)}/{len(tasks)} {name}/{image_id}", flush=True)


def check_historical_set14(report):
    history = read_json(HISTORICAL_SET14)
    identity = report["identity"]
    if (not history["complete"] or history["identity"]["official_sha256"] != identity["official_sha256"]
            or history["dataset_manifest_sha256"] != identity["dataset_manifest_sha256"]
            or history["protocol"] != identity["protocol"] or history["identity"]["taper_hr"] != identity["taper_hr"]):
        raise ValueError("Historical Set14 four-origin report has different provenance")
    historical = {row["id"]: row for row in history["rows"]}
    for row in report["rows"]:
        old = historical[row["id"]]
        current = row["scores"][FOUR_ORIGINS]
        if row_key(row) != row_key(old) or any(current[key] != old["scores"][FOUR_ORIGINS][key]
                                              for key in ("psnr", "ssim")):
            raise ValueError(f"Historical Set14 four-origin metric differs on {row['id']}")
    return len(report["rows"])


def merge_shards(args, root, datasets, plan, visuals, common, pairs):
    output = args.output
    with ExitStack() as locks:
        for index in range(len(plan)):
            locks.enter_context(exclusive_lock(shard_path(root, index) / ".evaluation.lock"))
        states = [read_json(shard_path(root, index) / "progress.json") for index in range(len(plan))]
        common = {**common, "environment": states[0]["identity"]["benchmark"]["environment"]}
        grouped, pictures = {name: {} for name in datasets}, {}
        for index, state in enumerate(states):
            directory = shard_path(root, index)
            expected = shard_identity(index, plan, common, visuals)
            validate_checkpoint(state, expected, pairs, directory)
            if not state["complete"]:
                raise ValueError(f"Shard {index} is still incomplete")
            for entry in state["entries"]:
                name, row = entry["dataset"], entry["row"]
                image_id = row["id"]
                if image_id in grouped[name]:
                    raise ValueError(f"Duplicate merged result: {name}/{image_id}")
                grouped[name][image_id] = row
                if "visual_sha256" in entry:
                    pictures[name, image_id] = directory / "visuals" / name / image_id / (FOUR_ORIGINS + ".png")

        verified_visuals(args.baseline, visuals)
        with tempfile.TemporaryDirectory(prefix="slice23-merge-", dir=output) as temporary:
            staging = Path(temporary)
            set14_matches = 0
            for name, dataset in datasets.items():
                preview = name == "Set14"
                rows = [grouped[name][p["id"]] for p in dataset["pairs"] if not preview or p["id"] in visuals[name]]
                relative = Path("reports") / name / (FOUR_ORIGINS + ("-visuals" if preview else ""))
                identity = report_identity(name, dataset, FOUR_ORIGINS, common, preview)
                report = {"identity": identity, "rows": rows}
                prior = output / relative / "report.json"
                if prior.is_file():
                    old = read_json(prior)
                    if old["identity"] != identity or old["rows"] != rows[:len(old["rows"])]:
                        raise ValueError(f"Existing result differs: {prior}")
                baseline = verified_baseline(args.baseline, SLICE1_AUDIT, name, dataset, common["official_sha256"],
                                             identity["protocol"])
                write_dataset_result(staging / relative, report, baseline)
                if preview:
                    set14_matches = check_historical_set14(report)
            for (name, image_id), prediction in pictures.items():
                rel = Path("visuals") / name / image_id
                visual = staging / rel
                visual.mkdir(parents=True)
                for label in REFERENCES:
                    shutil.copyfile(args.baseline / rel / f"{label}.png", visual / f"{label}.png")
                shutil.copyfile(prediction, visual / prediction.name)
                render_if_complete(visual)
            hashes = {}
            for path in sorted(staging.rglob("*")):
                if path.is_file():
                    rel = path.relative_to(staging)
                    hashes[rel.as_posix()] = file_sha256(path)
                    destination = output / rel
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    path.replace(destination)
        write_json(output / "slice23-merge.json", {"images": 232, "num_shards": len(plan),
            "shard_images": [len(tasks) for tasks in plan], "shard_lr_area": [sum(t["lr_area"] for t in tasks) for tasks in plan],
            "historical_set14_exact_psnr_ssim_images": set14_matches, "baseline_audit_sha256": file_sha256(SLICE1_AUDIT),
            "files": hashes})


def run_slice23(args):
    config, datasets = benchmark_inputs(args, decode=False)
    visuals, weights = config["visuals"], config["weights"]["official"]
    root = args.output / "shards" / f"slice23-n{args.num_shards}"
    plan = build_plan(datasets, visuals, args.num_shards)
    if args.launch_shards:
        verified_weights({"official": weights})
        for name, dataset in datasets.items():
            verified_baseline(args.baseline, SLICE1_AUDIT, name, dataset, weights["checkpoint_sha256"],
                              PROTOCOLS["y_shave4"])
        verified_visuals(args.baseline, visuals)
        launch_shards(args, root, plan)
        return
    common = {**benchmark_identity(weights["checkpoint_sha256"]), "weights": {"official": weights["checkpoint_sha256"]}}
    pairs = {name: {p["id"]: p for p in dataset["pairs"]} for name, dataset in datasets.items()}
    if args.merge_shards:
        with exclusive_lock(args.output / ".evaluation.lock"):
            merge_shards(args, root, datasets, plan, visuals, common, pairs)
    else:
        run_shard(args, root, datasets, plan, visuals, weights, common, pairs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slice", type=int, choices=(*range(4), 23), required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--soup", action="store_true")
    parser.add_argument("--num-shards", type=int)
    operation = parser.add_mutually_exclusive_group()
    operation.add_argument("--shard-index", type=int)
    operation.add_argument("--launch-shards", action="store_true")
    operation.add_argument("--merge-shards", action="store_true")
    parser.add_argument("--baseline", type=Path, help="Slice 1 results root for launching and merging; defaults to --output")
    args = parser.parse_args()
    if args.soup and args.slice != 1:
        parser.error("--soup applies to slice 1")
    args.data, args.output = work_path(args.data), work_path(args.output)
    args.output.mkdir(parents=True, exist_ok=True)
    action = args.shard_index is not None or args.launch_shards or args.merge_shards
    if args.slice == 23:
        if args.num_shards is None or not 1 <= args.num_shards <= 232 or not action:
            parser.error("slice 23 requires --num-shards 1..232 and exactly one shard action")
        if args.shard_index is not None and not 0 <= args.shard_index < args.num_shards:
            parser.error("--shard-index must be in [0, num-shards)")
        if args.baseline is not None and args.shard_index is not None:
            parser.error("--baseline is used with --launch-shards or --merge-shards")
        args.baseline = work_path(args.baseline) if args.baseline is not None else args.output
        run_slice23(args)
        return
    if action or args.num_shards is not None or args.baseline is not None:
        parser.error("shard options require --slice 23")
    with (args.output / ".evaluation.lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


if __name__ == "__main__":
    main()
