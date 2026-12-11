"""Preflight or run a frozen final DRCT-L ×4 benchmark slice on ModelArts."""

import argparse
import csv
import fcntl
import json
from pathlib import Path
import statistics
import time

from tools.cloud_guard import require_cloud_workspace

require_cloud_workspace()

from drct_ms.checkpoint import load_checkpoint_strict
from drct_ms.evaluation import (PROTOCOLS, file_sha256, input_from_bgr, metrics, read_bgr,
                                reflect_pad_to_window, to_bgr_uint8, unpad_output)
from drct_ms.self_ensemble import ENSEMBLE_VIEWS
from tools.experiment import (NETWORK, OFFICIAL, ROOT, WORK, environment, load_model, read_json,
                              source_hashes, write_json)
from tools.fetch_set14 import png_header
from tools.final_benchmark_visuals import save_image, save_references, render_if_complete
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


def verified_datasets(data, locked):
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
        seen, shapes, cropped = set(), [], []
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
                if read_bgr(path).shape[:2] != dimensions[role]:
                    raise ValueError(f"Decoded geometry differs from the PNG header: {path}")
            lr_hw, hr_hw = dimensions["lr"], dimensions["hr"]
            surplus = tuple(hr - 4 * lr for hr, lr in zip(hr_hw, lr_hw, strict=True))
            if not all(0 <= n <= (3 if name == "DIV2K-24" else 0) for n in surplus):
                raise ValueError(f"×4 geometry mismatch: {name}/{pair['id']}: {dimensions}")
            if any(surplus):
                cropped.append(pair["id"])
            shapes.append(lr_hw)
        if seen != set(directory.rglob("*.png")):
            raise ValueError(f"Unexpected PNG files: {name}")
        datasets[name] = {"directory": directory, "pairs": pairs, "audit": {
            "pairs": len(pairs), "verified_pngs": len(seen), "manifest_sha256": spec["manifest_sha256"],
            "largest_lr_by_area_hw": max(shapes, key=lambda hw: hw[0] * hw[1]), "modcrop_ids": cropped,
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


def evaluate_dataset(ms, model, output, name, dataset, variants, group, identity, previews_only):
    visual_ids = variants.get(name, [])
    pairs = [p for p in dataset["pairs"] if not previews_only or p["id"] in visual_ids]
    scope = "visuals_only" if previews_only else "full_dataset"
    directory = output / "reports" / name / (group + ("-visuals" if previews_only else ""))
    directory.mkdir(parents=True, exist_ok=True)
    report_path = directory / "report.json"
    expected = {"scope": scope, "dataset": name, "group": group, "protocol": PROTOCOLS["y_shave4"],
                "dataset_manifest_sha256": dataset["audit"]["manifest_sha256"], **identity}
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
        lr, hr = read_pair(dataset["directory"], pair)
        visual = output / "visuals" / name / image_id if image_id in visual_ids else None
        if visual and group == "official":
            save_references(visual, lr, hr)
        scores = {}
        for method, image, seconds in predictions(ms, model, lr, group):
            if visual and method in ("single", "d4", "r26_b", "four_normalized"):
                save_image(visual / f"{method}.png", image)
                render_if_complete(visual)
            scores[method] = {**metrics(image, hr), "view_seconds": seconds}
        rows.append({"id": image_id, "lr_sha256": pair["lr"]["sha256"], "hr_sha256": pair["hr"]["sha256"],
                     "scores": scores})
        write_json(report_path, report)
        print(f"{name} {group} {len(rows)}/{len(pairs)} {image_id}", flush=True)

    baseline_path = output / "reports" / name / "official" / "report.json"
    baseline = {row["id"]: row["scores"]["single"] for row in rows} if group == "official" else {}
    if not baseline and baseline_path.is_file():
        reference = read_json(baseline_path)
        reference_identity = reference["identity"]
        if (reference_identity["dataset_manifest_sha256"] != expected["dataset_manifest_sha256"]
                or reference_identity["source_sha256"] != expected["source_sha256"]
                or reference_identity["weights"] != {"official": expected["official_sha256"]}):
            raise ValueError(f"Official baseline identity differs: {baseline_path}")
        baseline = {row["id"]: row["scores"]["single"] for row in reference["rows"]}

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
    write_json(report_path, {**report, "complete": True, "summary": summary})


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


def run(args):
    config = read_json(LOCK)
    datasets = verified_datasets(args.data, config["datasets"])
    for name, ids in config["visuals"].items():
        if not ids or not set(ids) <= {p["id"] for p in datasets[name]["pairs"]}:
            raise ValueError(f"Visual whitelist does not match {name}")
    paths = verified_weights(config["weights"])
    ms, model, _ = load_model(paths["official"], "pynative", 0, BACKEND)
    hashes = {key: value["checkpoint_sha256"] for key, value in config["weights"].items()}
    files = (Path(__file__), ROOT / "tools/final_benchmark_visuals.py", ROOT / "tools/study_d4_view_budget.py",
             ROOT / "tools/study_d4_early_exit.py", ROOT / "tools/study_multi_origin_fusion.py")
    identity = {"environment": environment(ms, "pynative", BACKEND), "lock_sha256": file_sha256(LOCK),
                "official_sha256": hashes["official"], "source_sha256": {**source_hashes(), **{
                    p.relative_to(ROOT).as_posix(): file_sha256(p) for p in files}},
                "views": {key: list(indices) for key, indices in VIEWS.items()}, "taper_hr": [MARGIN, RAMP]}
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slice", type=int, choices=range(4), required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--soup", action="store_true")
    args = parser.parse_args()
    if args.soup and args.slice != 1:
        parser.error("--soup applies to slice 1")
    args.data, args.output = work_path(args.data), work_path(args.output)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".evaluation.lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


if __name__ == "__main__":
    main()
