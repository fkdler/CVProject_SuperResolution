"""Train paired LR96 models with identical center targets and different surrounding pixels."""

import argparse
import json
from pathlib import Path
import statistics
import time

from tools.cloud_guard import ROOT, require_cloud_workspace
from tools.experiment import (
    OFFICIAL, WORK, batch_hash, create_output, environment, evaluation_inputs,
    export_ema, load_model, read_json, write_json,
)
from tools.study_d4_distillation import (
    EVAL_BACKEND, GROUPS, TRAIN_BACKEND, paired_delta, settings, training_data,
)
from tools.study_d4_view_budget import full_images


ARMS = ("reflect", "real")
MARGIN_LR = 16
INPUT_LR = 96
TARGET_HR = 256
PAIR_KEYS = ("id", "lr_sha256", "hr_sha256")


def study_settings():
    from drct_ms.evaluation import file_sha256

    plan, config, shared = settings()
    if plan["total_steps"] != 128 or config["lr_patch_size"] != INPUT_LR - 2 * MARGIN_LR:
        raise ValueError("Expected the 128-step Stage5 LR64 reference plan")
    config = {**config, "lr_patch_size": INPUT_LR}
    identity = {**shared, "study_source_sha256": file_sha256(__file__), "training": config,
                "input_lr": INPUT_LR, "margin_lr": MARGIN_LR, "target_hr": TARGET_HR,
                "total_steps": plan["total_steps"], "loss": "center RGB L1", "drop_path_rate": 0.0,
                "train_backend": TRAIN_BACKEND, "eval_backend": EVAL_BACKEND}
    return plan, config, identity


def train(run, arm):
    import numpy as np
    from mindspore import ops
    from drct_ms.models.drct import DropPath
    from drct_ms.training import Trainer

    plan, config, common = study_settings()
    dataset = training_data(plan, common)
    ms, model, pretrained = load_model(OFFICIAL, config["mode"], config["seed"], TRAIN_BACKEND)
    if model.window_size != MARGIN_LR or model.upscale * (INPUT_LR - 2 * MARGIN_LR) != TARGET_HR:
        raise ValueError("Crop margin must preserve the window phase and center target size")
    for _, cell in model.cells_and_names():
        if isinstance(cell, DropPath):
            cell.drop_prob = 0.0
    trainer = Trainer(model, config)
    pad_hr = MARGIN_LR * model.upscale
    padding = ((0, 0), (0, 0), (MARGIN_LR, MARGIN_LR), (MARGIN_LR, MARGIN_LR))

    def loss(lr, hr):
        pred = model(lr)[:, :, pad_hr:-pad_hr, pad_hr:-pad_hr]
        return ops.mean(ops.abs(pred - hr))

    trainer.grad_fn = ms.value_and_grad(loss, grad_position=None, weights=trainer.optimizer.parameters)
    identity = {**common, "arm": arm}
    output = create_output(run / f"train_{arm}")
    count = plan["total_steps"]
    if arm == "real":
        reference = read_json(run / "train_reflect/report.json")
        if reference["identity"] != {**common, "arm": "reflect"} or reference["completed_steps"] != count:
            raise ValueError("Expected the complete reflect arm before running the real arm")
        paired = reference["batches"]
    trainable = model.trainable_params()
    if (len(trainable), sum(p.size for p in trainable)) != (916, 27_580_719):
        raise ValueError("Expected all DRCT-L trainable tensors")
    rows, batches = [], []
    ms.runtime.synchronize()
    ms.runtime.reset_peak_memory_stats()
    started = time.perf_counter()
    with (output / "train.jsonl").open("w", encoding="utf-8") as log:
        for index in range(count):
            real, full_hr, samples = dataset.batch(index, config)
            core = real[:, :, MARGIN_LR:-MARGIN_LR, MARGIN_LR:-MARGIN_LR]
            hr = np.ascontiguousarray(full_hr[:, :, pad_hr:-pad_hr, pad_hr:-pad_hr])
            reflect = np.pad(core, padding, mode="reflect")
            if (real.shape != reflect.shape or hr.shape[-2:] != (TARGET_HR, TARGET_HR)
                    or not np.array_equal(reflect[:, :, MARGIN_LR:-MARGIN_LR, MARGIN_LR:-MARGIN_LR], core)):
                raise ValueError(f"Paired center or size mismatch at update {index + 1}")
            batch = {"sample": samples[0], "core_and_target_sha256": batch_hash((core, hr)),
                     "reflect_sha256": batch_hash((reflect, hr)), "real_sha256": batch_hash((real, hr))}
            if arm == "real" and batch != paired[index]:
                raise ValueError(f"Paired sample mismatch at update {index + 1}")
            row = trainer.update(real if arm == "real" else reflect, hr)
            batches.append(batch)
            rows.append(row)
            log.write(json.dumps({**row, **batch}, allow_nan=False) + "\n")
            log.flush()
            if row["step"] == 1 or row["step"] % 8 == 0:
                print(f'{arm} {row["step"]}/{count} loss={row["loss_l1"]:.7f}', flush=True)
    wall = time.perf_counter() - started
    finite = sum(row["all_gradients_finite"] and row["gradient_tensors"] == len(trainable) for row in rows)
    if trainer.step != count or finite != count:
        raise ValueError("Incomplete finite-gradient training")
    saved = trainer.save(output / f"step_{count:06d}.ckpt", identity)
    path = output / "ema.ckpt"
    exported = export_ema(ms, trainer, path, saved, pretrained, identity)
    reloaded = ms.load_checkpoint(str(path))
    if set(reloaded) != set(trainer.ema) or any(
        not np.array_equal(reloaded[name].asnumpy(), value.asnumpy()) for name, value in trainer.ema.items()
    ):
        raise ValueError("EMA differs after reread")
    write_json(output / "report.json", {
        "identity": identity, "environment": environment(ms, config["mode"], TRAIN_BACKEND),
        "completed_steps": count, "finite_steps": finite, "trainable_tensors": len(trainable),
        "trainable_elements": sum(p.size for p in trainable), "exact_ema_reload": True, "batches": batches,
        "wall_seconds": wall, "steady_update_median_seconds": statistics.median(
            row["audited_update_seconds"] for row in rows[1:]),
        "allocator_peak_bytes": max(row["peak_allocated_bytes"] for row in rows),
        "pool_peak_reserved_bytes": max(row["peak_reserved_bytes"] for row in rows),
        "saved_checkpoint": saved, "ema": exported,
    })


def checkpoint_path(run, arm):
    return run / f"train_{arm}/ema.ckpt"


def evaluate(run, arm, split):
    from drct_ms.evaluation import file_sha256
    from drct_ms.self_ensemble import ENSEMBLE_VIEWS

    plan, config, identity = study_settings()
    path = checkpoint_path(run, arm)
    ms, model, info = load_model(path, config["mode"], config["seed"], EVAL_BACKEND)
    if (info["kind"] != "experiment_ema" or info["step"] != plan["total_steps"]
            or info["identity"] != {**identity, "arm": arm}):
        raise ValueError("Unexpected trained checkpoint")
    valid = split == "div2k-valid"
    if not valid:
        frozen = read_json(run / "freeze.json")
        if (frozen["identity"] != identity or frozen["checkpoints"][arm] != info["checkpoint_sha256"]
                or frozen["validation_sha256"] != file_sha256(run / "div2k-valid.json")):
            raise ValueError("Set14 requires frozen DIV2K reports and checkpoints")
    pairs, digest, read_pair = evaluation_inputs(split, None, plan)
    reference = ROOT / ("docs/verification/experiment_baseline/acceptance.json" if valid else
                        "docs/verification/stage3/evaluation_parity.json")
    if digest != read_json(reference)["dataset_manifest_sha256"] or len(pairs) != (8 if valid else 14):
        raise ValueError("Expected the audited full-image dataset")
    full_images(ms, model, pairs, read_pair, model.window_size, ENSEMBLE_VIEWS["d4"], GROUPS,
                run / f"{split}_{arm}", {"split": split, "arm": arm, "identity": identity,
                                        "checkpoint_sha256": info["checkpoint_sha256"], "dataset_manifest_sha256": digest,
                                        "environment": environment(ms, config["mode"], EVAL_BACKEND)})


def audit(run, reference, round14, split):
    from drct_ms.evaluation import PROTOCOLS, file_sha256

    plan, _, identity = study_settings()
    count = plan["total_steps"]
    training_paths = {arm: run / f"train_{arm}/report.json" for arm in ARMS}
    training = {arm: read_json(path) for arm, path in training_paths.items()}
    checkpoints = {arm: file_sha256(checkpoint_path(run, arm)) for arm in ARMS}
    for arm, report in training.items():
        if (report["identity"] != {**identity, "arm": arm} or len(report["batches"]) != count
                or report["completed_steps"] != count or report["finite_steps"] != count
                or not report["exact_ema_reload"] or report["ema"]["checkpoint_sha256"] != checkpoints[arm]):
            raise ValueError(f"Invalid training audit for {arm}")
    batches = training["real"]["batches"]
    differing = sum(row["real_sha256"] != row["reflect_sha256"] for row in batches)
    if batches != training["reflect"]["batches"] or differing == 0:
        raise ValueError("Paired training data failed audit")

    paths = {arm: run / f"{split}_{arm}/report.json" for arm in ARMS}
    paths["official"] = reference / f"{split}_official/report.json"
    reports = {arm: read_json(path) for arm, path in paths.items()}
    prior_r14 = round14 / split / "report.json"
    old = read_json(prior_r14)
    official = reports["official"]
    dataset_sha = official["dataset_manifest_sha256"]
    pairs = [tuple(row[key] for key in PAIR_KEYS) for row in official["rows"]]
    views = {name: list(indices) for name, indices in GROUPS.items()}
    for arm, report in reports.items():
        expected_sha = checkpoints.get(arm, identity["pretrained_sha256"])
        if (not report["complete"] or report["split"] != split or report["arm"] != arm
                or report["checkpoint_sha256"] != expected_sha or report["dataset_manifest_sha256"] != dataset_sha
                or report["protocol"] != PROTOCOLS["y_shave4"] or report["views_by_mode"] != views
                or [tuple(row[key] for key in PAIR_KEYS) for row in report["rows"]] != pairs
                or (arm in ARMS and report["identity"] != identity)):
            raise ValueError(f"Unpaired benchmark for {arm}")
    if (not old["complete"] or old["split"] != split or old["dataset_manifest_sha256"] != dataset_sha
            or old["protocol"] != official["protocol"] or len(pairs) != (8 if split == "div2k-valid" else 14)
            or [tuple(row[key] for key in PAIR_KEYS) for row in old["rows"]] != pairs
            or any(any(a["scores"]["official_d4"][key] != b["scores"]["d4"][key] for key in ("psnr", "ssim"))
                   for a, b in zip(old["rows"], official["rows"], strict=True))):
        raise ValueError("Round 14 absolute references do not match the audited benchmark")

    averages = {arm: {mode: report["modes"][mode]["average"] for mode in GROUPS} for arm, report in reports.items()}
    comparisons = {mode: {name: paired_delta([row["scores"][mode] for row in reports[a]["rows"]],
                                             [row["scores"][mode] for row in reports[b]["rows"]])
                          for name, a, b in (("real_vs_reflect", "real", "reflect"),
                                             ("real_vs_official", "real", "official"),
                                             ("reflect_vs_official", "reflect", "official"))} for mode in GROUPS}
    absolute = {metric: old["modes"][name][metric] for metric, name in
                (("psnr", "four_normalized"), ("ssim", "hr_four_normalized"))}
    best_d4_delta = {arm: {key: averages[arm]["d4"][key] - value for key, value in absolute.items()} for arm in ARMS}
    training_summary = {arm: {key: report[key] for key in ("completed_steps", "finite_steps", "trainable_tensors",
                                                          "exact_ema_reload", "wall_seconds", "steady_update_median_seconds",
                                                          "allocator_peak_bytes", "pool_peak_reserved_bytes")}
                        for arm, report in training.items()}
    out = run / f"{split}.json"
    write_json(out, {"identity": identity, "split": split, "dataset_manifest_sha256": dataset_sha,
                     "protocol": official["protocol"], "training": training_summary, "paired_batches": count,
                     "different_context_batches": differing, "checkpoints": checkpoints,
                     "training_report_sha256": {arm: file_sha256(path) for arm, path in training_paths.items()},
                     "evaluation_report_sha256": {arm: file_sha256(path) for arm, path in paths.items()},
                     "averages": averages, "paired": comparisons, "round14_absolute_best": absolute,
                     "d4_delta_vs_round14_best": best_d4_delta, "round14_report_sha256": file_sha256(prior_r14)})
    if split == "div2k-valid":
        write_json(run / "freeze.json", {"identity": identity, "checkpoints": checkpoints,
                                        "validation_sha256": file_sha256(out), "arms": list(ARMS), "modes": list(GROUPS)})
    print(json.dumps({"averages": averages, "paired": comparisons}, indent=2))


def main():
    require_cloud_workspace()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    subcommands = parser.add_subparsers(required=True, dest="command")
    subcommands.add_parser("train").add_argument("--arm", choices=ARMS, required=True)
    evaluation = subcommands.add_parser("evaluate")
    evaluation.add_argument("--arm", choices=ARMS, required=True)
    comparison = subcommands.add_parser("audit")
    comparison.add_argument("--reference-run", type=Path, required=True)
    comparison.add_argument("--round14-run", type=Path, required=True)
    for command in (evaluation, comparison):
        command.add_argument("--split", choices=("div2k-valid", "set14"), required=True)
    args = parser.parse_args()
    run = args.run.resolve()
    if not run.is_dir() or not run.is_relative_to(WORK) or run == WORK:
        raise ValueError("Use a dedicated ModelArts persistent run directory")
    if args.command == "train":
        train(run, args.arm)
    elif args.command == "evaluate":
        evaluate(run, args.arm, args.split)
    else:
        audit(run, args.reference_run.resolve(), args.round14_run.resolve(), args.split)


if __name__ == "__main__":
    main()
