"""Lock one extension weight on DIV2K-8 before opening the final five benchmarks."""

import argparse
import hashlib
import math
from pathlib import Path
from statistics import mean

from tools.cloud_guard import require_cloud_workspace

require_cloud_workspace()

from drct_ms.checkpoint import load_checkpoint_strict
from drct_ms.evaluation import input_from_bgr, metrics, read_bgr, reflect_pad_to_window, to_bgr_uint8, unpad_output
from tools.evaluate_final_benchmarks import LOCK, read_pair, verified_datasets, verified_weights
from tools.evaluate_final_slice4 import BACKEND, PROTOCOL, finish, resumable
from tools.evaluate_full_image_distillation_probe import install_weights
from tools.experiment import OFFICIAL, environment, evaluation_inputs, load_model, parameter_digest, read_json, write_json
from tools.final_benchmark_shards import (SLICE1_AUDIT, digest, exclusive_lock, pair_key, row_key, verified_baseline,
                                          verified_visuals)
from tools.final_benchmark_visuals import heatmap, save_image
from tools.stage5_26_lsdir_data import work_path
from tools.stage5_26_lsdir_probe import PARAMETER_TENSORS
from tools.study_full_image_distillation import SELECTION
from tools.train_stage5_26_extension import BASE_SHA, ENDS, audit_updates, training_identity
from tools.train_stage5_26_third_slice import checked_state, state_file


ORIGINAL_REPORT_SHA = "ebdc2c14a5ef841b8c0ec2dd8fa01101752ba8f0118fbdf995afb5bfc193f96b"
OFFICIAL_REPORT_SHA = "ac71ee05b0a10ac9b312b04924fdb02b92decd459688051c6e7b7d9ca43ee1f2"
HISTORICAL = "step512-A-alpha1.json"
CANDIDATES = (("model", 0.6), ("model", 0.8), ("model", 1.0), ("ema", 1.0))
VISUALS = {"Set14": ("img_001", "img_005", "img_014"), "Urban100": ("img_001", "img_010", "img_076")}
RULE = {"scope": "historical DIV2K-8 only", "min_psnr_improved_images_vs_official": 6,
        "priority": "positive paired PSNR mean versus A-512 on all eight and the seven excluding 0892",
        "fallback": "if all candidates have nonpositive seven-image paired mean versus A-512, qualify by official improvement count",
        "maximize": "mean PSNR across all eight images among eligible candidates",
        "tie_break": "first candidate in fixed ascending step and listed branch/alpha order"}


def score(ms, model, lr, hr):
    packed, original = reflect_pad_to_window(input_from_bgr(lr), model.window_size)
    image = to_bgr_uint8(unpad_output(model(ms.Tensor(packed, ms.float32)).asnumpy(), original))
    return image, {**metrics(image, hr), "prediction_sha256": hashlib.sha256(image.tobytes()).hexdigest()}


def historic_inputs(args):
    path = args.incoming / HISTORICAL
    official_path = args.incoming / "official.json"
    if digest(path) != ORIGINAL_REPORT_SHA or digest(official_path) != OFFICIAL_REPORT_SHA:
        raise ValueError("Historical A-512 or official validation report SHA-256 differs")
    old, official = read_json(path), read_json(official_path)
    _, _, train = training_identity(args.dataset, args.incoming)
    pairs, manifest, read = evaluation_inputs("div2k-valid", args.dataset, SELECTION)
    baseline = {row["id"]: row for row in old["rows"]}
    static = {row["id"]: row for row in official["rows"]}
    identity = old["identity"]
    official_identity = official["identity"]
    pair_keys = {pair_key(pair) for pair in pairs}
    if (len(pairs) != 8 or len(baseline) != 8 or "0892" not in baseline
            or identity["training_state_sha256"] != BASE_SHA or identity["dataset_manifest_sha256"] != manifest
            or train["dataset_manifest_sha256"] != manifest or train["official_ema_sha256"] != identity["official_sha256"]
            or official_identity["dataset_manifest_sha256"] != manifest or official_identity["branch"] != "official"
            or any(official_identity[key] != identity[key] for key in ("official_sha256", "conv_backend", "protocol"))
            or pair_keys != {row_key(row) for row in baseline.values()}
            or pair_keys != {row_key(row) for row in static.values()}):
        raise ValueError("Expected the original eight DIV2K images and A-512 weights")
    return pairs, read, baseline, static, train


def register(args):
    path = args.output / "selection-rule.json"
    rule = {**RULE, "official_report_sha256": OFFICIAL_REPORT_SHA, "a512_report_sha256": ORIGINAL_REPORT_SHA,
            "pool": [{"step": step, "branch": branch, "alpha": alpha} for step in ENDS for branch, alpha in CANDIDATES]}
    if path.exists():
        if read_json(path) != rule:
            raise ValueError("Pre-registered selection rule differs")
    else:
        write_json(path, rule)
    return path


def historic(args):
    pairs, read, baseline, static, train = historic_inputs(args)
    rule_path = register(args)
    state_root = args.output / "training"
    step = args.step
    receipt = checked_state(state_root, step, train)
    audit_updates(state_root, step, receipt)
    ms, model, official_info = load_model(OFFICIAL, "pynative", 0, BACKEND)
    parameters = model.parameters_dict()
    official = {key: value.asnumpy().copy() for key, value in parameters.items()}
    if len(parameters) != PARAMETER_TENSORS:
        raise ValueError("Expected complete DRCT-L evaluation model")
    state = ms.load_checkpoint(str(state_file(state_root, step)))
    for branch, alpha in CANDIDATES:
        name = f"step{step}-{branch}-{alpha:g}"
        directory = args.output / "historical" / name
        directory.mkdir(parents=True, exist_ok=True)
        identity = {"step": step, "branch": branch, "alpha": alpha, "training_state_sha256": receipt["checkpoint"]["checkpoint_sha256"],
                    "official_sha256": official_info["checkpoint_sha256"], "dataset_manifest_sha256": train["dataset_manifest_sha256"],
                    "baseline_sha256": ORIGINAL_REPORT_SHA, "official_report_sha256": OFFICIAL_REPORT_SHA,
                    "selection_rule_sha256": digest(rule_path),
                    "weights_sha256": install_weights(ms, parameters, official, state, branch, alpha),
                    "source_sha256": digest(Path(__file__)), "protocol": PROTOCOL, "environment": environment(ms, "pynative", BACKEND)}

        def evaluate(pair):
            image_id = pair["id"]
            lr, hr, _ = read(image_id)
            _, result = score(ms, model, lr, hr)
            return {**result, **{f"delta_{key}": result[key] - baseline[image_id][key] for key in ("psnr", "ssim")},
                    **{f"delta_{key}_vs_official": result[key] - static[image_id][key] for key in ("psnr", "ssim")}}

        report = resumable(directory / "report.json", identity, pairs, evaluate)
        rows = sorted(report["rows"], key=lambda row: row["id"])
        stats = {**{key: mean(row[key] for row in rows) for key in ("psnr", "ssim", "delta_psnr", "delta_ssim")},
                 "delta_psnr_without_0892": mean(row["delta_psnr"] for row in rows if row["id"] != "0892"),
                 "psnr_improved_images_vs_a512": sum(row["delta_psnr"] > 0 for row in rows),
                 "delta_psnr_vs_official": mean(row["delta_psnr_vs_official"] for row in rows),
                 "psnr_improved_images_vs_official": sum(row["delta_psnr_vs_official"] > 0 for row in rows)}
        finish(directory, report, rows, stats)
        print(f"{name} {stats}", flush=True)


def select(args):
    root = args.output
    locked = root / "selection.json"
    rule_path = register(args)
    rule = read_json(rule_path)
    if locked.exists():
        receipt = read_json(locked)
        if (receipt["selection_rule_sha256"] != digest(rule_path)
                or digest(root / "r26_a_ext.ckpt") != receipt["export"]["sha256"]):
            raise ValueError("Locked selection or its exported checkpoint differs")
        return
    pairs, _, baseline, static, train = historic_inputs(args)
    rows = []
    for step in ENDS:
        for branch, alpha in CANDIDATES:
            path = root / "historical" / f"step{step}-{branch}-{alpha:g}" / "report.json"
            report = read_json(path)
            info, stats = report["identity"], report["summary"]
            records = report["rows"]
            paired_keys = list(map(pair_key, pairs))
            deltas = [row["psnr"] - baseline[row["id"]]["psnr"] for row in records]
            overall = mean(deltas)
            seven = mean(delta for row, delta in zip(records, deltas, strict=True) if row["id"] != "0892")
            gains = sum(row["psnr"] > static[row["id"]]["psnr"] for row in records)
            if (not report["complete"] or list(map(row_key, records)) != paired_keys
                    or (info["step"], info["branch"], info["alpha"]) != (step, branch, alpha)
                    or info["source_sha256"] != digest(Path(__file__)) or info["baseline_sha256"] != ORIGINAL_REPORT_SHA
                    or info["official_report_sha256"] != OFFICIAL_REPORT_SHA or info["selection_rule_sha256"] != digest(rule_path)
                    or not math.isclose(stats["psnr"], mean(row["psnr"] for row in records), abs_tol=1e-12)
                    or not math.isclose(stats["delta_psnr_without_0892"], seven, abs_tol=1e-12)
                    or not math.isclose(stats["delta_psnr"], overall, abs_tol=1e-12)
                    or stats["psnr_improved_images_vs_official"] != gains):
                raise ValueError(f"Candidate evidence mismatch: {path}")
            rows.append({**info, **stats, "report_sha256": digest(path),
                         "official_count_pass": gains >= RULE["min_psnr_improved_images_vs_official"],
                         "positive_vs_a512_on_eight": overall > 0, "positive_vs_a512_on_seven": seven > 0})
    fallback = not any(row["positive_vs_a512_on_seven"] for row in rows)
    eligible = [row for row in rows if row["official_count_pass"]
                and (fallback or (row["positive_vs_a512_on_eight"] and row["positive_vs_a512_on_seven"]))]
    winner = max(eligible, key=lambda row: row["psnr"], default=None)
    receipt = {"rule": rule, "selection_rule_sha256": digest(rule_path), "baseline_report_sha256": ORIGINAL_REPORT_SHA,
               "official_psnr": mean(row["psnr"] for row in static.values()),
               "baseline_psnr": mean(row["psnr"] for row in baseline.values()), "candidates": rows, "winner": winner,
               "selection_path": "saturation_fallback" if fallback else "priority",
               "status": "locked" if winner else "no_candidate_passed"}
    if winner:
        state_root = root / "training"
        checkpoint = checked_state(state_root, winner["step"], train)["checkpoint"]
        if checkpoint["checkpoint_sha256"] != winner["training_state_sha256"]:
            raise ValueError("Selected checkpoint changed after historical evaluation")
        ms, model, _ = load_model(OFFICIAL, "pynative", 0, BACKEND)
        parameters = model.parameters_dict()
        original = {key: parameter.asnumpy().copy() for key, parameter in parameters.items()}
        state = ms.load_checkpoint(str(state_file(state_root, winner["step"])))
        installed = install_weights(ms, parameters, original, state, winner["branch"], winner["alpha"])
        if installed != winner["weights_sha256"]:
            raise ValueError("Exact selected weights changed")
        target = root / "r26_a_ext.ckpt"
        part = target.with_suffix(".part.ckpt")
        ms.save_checkpoint([{"name": key, "data": value} for key, value in parameters.items()], str(part))
        saved = ms.load_checkpoint(str(part))
        if saved.keys() != parameters.keys() or len(saved) != PARAMETER_TENSORS or any(
            value.dtype != saved[key].dtype or value.shape != saved[key].shape
            or value.asnumpy().tobytes() != saved[key].asnumpy().tobytes() for key, value in parameters.items()
        ):
            raise ValueError("Pure inference weight checkpoint byte readback failed")
        part.replace(target)
        receipt["export"] = {"file": target.name, "sha256": digest(target), "bytes": target.stat().st_size,
                             "tensors_read_back_bitwise": len(saved), "tensor_sha256": installed}
    if not winner:
        write_json(root / "selection-pending.json", receipt)
        raise ValueError("No candidate satisfies the pre-registered eligibility rules")
    write_json(locked, receipt)
    print(f"Historical selection phase: {receipt['status']}", flush=True)


def verified_original_a(root, name, dataset, specification, official_sha):
    target = root / "reports" / name / "r26_a/report.json"
    expected = specification["datasets"][name]["reports"]["r26_a"]
    if digest(target) != expected["sha256"]:
        raise ValueError(f"Original arm A report SHA differs: {name}")
    report = read_json(target)
    identity, rows = report["identity"], report["rows"]
    if (not report["complete"] or identity["group"] != "r26_a" or identity["scope"] != "full_dataset"
            or identity["dataset"] != name or identity["dataset_manifest_sha256"] != dataset["audit"]["manifest_sha256"]
            or identity["protocol"] != PROTOCOL or identity["official_sha256"] != official_sha
            or identity["weights"] != {"r26_a": specification["weights"]["r26_a"]["checkpoint_sha256"]}
            or list(map(row_key, rows)) != list(map(pair_key, dataset["pairs"]))):
        raise ValueError(f"Original A-512 does not match inputs or protocol: {name}")
    return {row["id"]: row["scores"]["r26_a"] for row in rows}


def summarize(rows, label):
    result = {}
    for metric in ("psnr", "ssim"):
        key = f"delta_{metric}_vs_{label}"
        top = max(rows, key=lambda row: row[key])
        result[f"delta_{metric}"] = mean(row[key] for row in rows)
        result[f"{metric}_improved_images"] = sum(row[key] > 0 for row in rows)
        result[f"largest_{metric}_gain_id"] = top["id"]
        result[f"delta_{metric}_without_largest"] = mean(row[key] for row in rows if row["id"] != top["id"])
    return result


def final(args):
    root = args.output
    selection_path = root / "selection.json"
    selection = read_json(selection_path)
    export = root / "r26_a_ext.ckpt"
    if (selection["status"] != "locked" or selection["selection_rule_sha256"] != digest(register(args))
            or digest(export) != selection["export"]["sha256"]):
        raise ValueError("Final evaluation requires the immutable eligible weight lock")
    config = read_json(LOCK)
    datasets = verified_datasets(args.final_data, config["datasets"], decode=False)
    official = config["weights"]["official"]
    official_sha = official["checkpoint_sha256"]
    verified_weights({"official": official})
    verified_visuals(args.final_baseline, VISUALS)
    audit = read_json(SLICE1_AUDIT)
    ms, model, _ = load_model(OFFICIAL, "pynative", 0, BACKEND)
    load_checkpoint_strict(model, export)
    if len(model.parameters_dict()) != PARAMETER_TENSORS or parameter_digest(model) != selection["export"]["tensor_sha256"]:
        raise ValueError("Final model tensors differ from the lock")
    for name, dataset in datasets.items():
        directory = root / "final" / name
        directory.mkdir(parents=True, exist_ok=True)
        single = verified_baseline(args.final_baseline, SLICE1_AUDIT, name, dataset, official_sha, PROTOCOL)
        arm_a = verified_original_a(args.final_baseline, name, dataset, audit, official_sha)
        identity = {"selection_sha256": digest(selection_path), "weights_sha256": selection["export"]["sha256"],
                    "source_sha256": digest(Path(__file__)), "slice1_audit_sha256": digest(SLICE1_AUDIT),
                    "manifest_sha256": dataset["audit"]["manifest_sha256"], "protocol": PROTOCOL,
                    "environment": environment(ms, "pynative", BACKEND), "inference": "single"}

        def evaluate(pair):
            image_id = pair["id"]
            lr, hr = read_pair(dataset["directory"], pair)
            image, result = score(ms, model, lr, hr)
            for label, values in (("official", single), ("a512", arm_a)):
                for metric in ("psnr", "ssim"):
                    result[f"{metric}_{label}"] = values[image_id][metric]
                    result[f"delta_{metric}_vs_{label}"] = result[metric] - values[image_id][metric]
            if image_id in VISUALS.get(name, ()):
                reference = read_bgr(args.final_baseline / "visuals" / name / image_id / "single.png")
                out = root / "visuals" / name / image_id
                paths = (out / "r26_a_ext.png", out / "heatmap_r26_a_ext.png")
                save_image(paths[0], image)
                save_image(paths[1], heatmap(reference, image, hr, False))
                result["visual_sha256"] = {path.name: digest(path) for path in paths}
            return result

        def verify_visual(row):
            if row["id"] in VISUALS.get(name, ()):
                out = root / "visuals" / name / row["id"]
                if any(digest(out / file) != sha for file, sha in row["visual_sha256"].items()):
                    raise ValueError(f"Incorrect visual hashes: {out}")

        report = resumable(directory / "report.json", identity, dataset["pairs"], evaluate, verify_visual)
        rows = report["rows"]
        stats = {**{metric: mean(row[metric] for row in rows) for metric in ("psnr", "ssim")},
                 "official": summarize(rows, "official"), "a512": summarize(rows, "a512"), "images": len(rows)}
        finish(directory, report, [{key: value for key, value in row.items() if key != "visual_sha256"} for row in rows], stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("register", "historical", "select", "final"), required=True)
    for name in ("dataset", "incoming", "output", "final-data", "final-baseline"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--step", type=int, choices=ENDS)
    args = parser.parse_args()
    for name in ("dataset", "incoming", "output", "final_data", "final_baseline"):
        setattr(args, name, work_path(getattr(args, name)))
    with exclusive_lock(args.output / ".evaluation.lock"):
        {"register": register, "historical": historic, "select": select, "final": final}[args.task](args)


if __name__ == "__main__":
    main()
