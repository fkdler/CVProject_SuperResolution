"""Run a paired full-model continuation pilot with frozen D4 supervision."""

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import time

from tools.cloud_guard import ROOT, require_cloud_workspace
from tools.experiment import (
    DATASET, OFFICIAL, WORK, batch_hash, checkpoint_info, create_output, div2k_dataset, environment,
    evaluation_inputs, export_ema, load_model, read_json, source_hashes, write_json,
)
from tools.study_d4_view_budget import CONTROLS, full_images


PLAN = ROOT / "configs/stage5_12_d4_distillation.json"
TRAIN_ARMS = ("hr", "distilled")
EVAL_ARMS = ("official", *TRAIN_ARMS)
TRAIN_BACKEND = "matmul"
EVAL_BACKEND = "matmul_chunked"
GROUPS = {name: CONTROLS[name] for name in ("single", "d4")}


def settings():
    from drct_ms.evaluation import file_sha256
    from tools.experiment import NETWORK

    plan = read_json(PLAN)
    config = plan["training"]
    network = read_json(NETWORK)["network_g"]
    if (config["mode"] != "pynative" or config["batch_size"] != 1 or config["lr_patch_size"] != 64
            or network["drop_rate"] != 0 or network["attn_drop_rate"] != 0
            or type(plan["total_steps"]) is not int or plan["total_steps"] < 2 or not 0 < plan["teacher_weight"] < 1):
        raise ValueError("Expected the paired FP32 LR64 plan with dropout disabled and positive teacher weight")
    checkpoint = checkpoint_info(OFFICIAL, network)
    expected_div2k = read_json(ROOT / "docs/verification/experiment_baseline/acceptance.json")["dataset_manifest_sha256"]
    identity = {
        "pretrained_sha256": checkpoint["checkpoint_sha256"],
        "dataset_manifest_sha256": expected_div2k,
        "plan_sha256": file_sha256(PLAN),
        "source_sha256": {
            **source_hashes(), "tools/study_d4_distillation.py": file_sha256(__file__),
            "tools/study_d4_view_budget.py": file_sha256(Path(__file__).with_name("study_d4_view_budget.py")),
        },
    }
    return plan, config, identity


def training_data(plan, identity):
    dataset = div2k_dataset(DATASET, plan)
    if dataset.manifest_sha256 != identity["dataset_manifest_sha256"] or len(dataset.train_ids) != 32:
        raise ValueError("Expected the pinned 32-image DIV2K training split")
    return dataset


def teacher(run):
    import numpy as np
    from drct_ms.evaluation import file_sha256
    from drct_ms.self_ensemble import ENSEMBLE_VIEWS, ensemble_forward

    plan, config, identity = settings()
    dataset = training_data(plan, identity)
    ms, model, _ = load_model(OFFICIAL, config["mode"], config["seed"], EVAL_BACKEND)
    output = create_output(run / "teacher")
    count = plan["total_steps"]
    patch = config["lr_patch_size"] * model.upscale
    temporary = output / "targets.partial.npy"
    cache = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.float32, shape=(count, 1, 3, patch, patch))
    rows = []
    started = time.perf_counter()
    for index in range(count):
        lr, hr, sample = dataset.batch(index, config)
        target = ensemble_forward(model, ms.Tensor(lr, ms.float32), "d4").asnumpy()
        if target.shape != hr.shape or target.dtype != np.float32 or not np.isfinite(target).all():
            raise ValueError(f"Invalid teacher output for update {index + 1}")
        cache[index] = target
        rows.append({"step": index + 1, "sample": sample[0], "batch_sha256": batch_hash((lr, hr)),
                     "target_sha256": hashlib.sha256(target.tobytes()).hexdigest()})
        if (index + 1) % 16 == 0:
            print(f"D4 targets: {index + 1}/{count}", flush=True)
    cache.flush()
    del cache
    path = temporary.replace(output / "targets.npy")
    write_json(output / "manifest.json", {
        "identity": identity, "environment": environment(ms, config["mode"], EVAL_BACKEND),
        "views": [{"transpose_hw": transpose, "flip_axes_nchw": list(axes)}
                  for transpose, axes in ENSEMBLE_VIEWS["d4"]],
        "forward_count": count * len(ENSEMBLE_VIEWS["d4"]),
        "cache_sha256": file_sha256(path), "training_ids": dataset.train_ids,
        "wall_seconds": time.perf_counter() - started, "rows": rows,
    })


def train(run, arm):
    import numpy as np
    from mindspore import ops
    from drct_ms.evaluation import file_sha256
    from drct_ms.models.drct import DropPath
    from drct_ms.training import Trainer

    plan, config, common = settings()
    dataset = training_data(plan, common)
    teacher_dir = run / "teacher"
    manifest_path = teacher_dir / "manifest.json"
    manifest = read_json(manifest_path)
    count = plan["total_steps"]
    if (manifest["identity"] != common or manifest["training_ids"] != dataset.train_ids
            or len(manifest["rows"]) != count):
        raise ValueError("Expected the complete paired teacher cache for this data, plan and source")
    ms, model, checkpoint = load_model(OFFICIAL, config["mode"], config["seed"], TRAIN_BACKEND)
    for _, cell in model.cells_and_names():
        if isinstance(cell, DropPath):
            cell.drop_prob = 0.0
    trainer = Trainer(model, config)
    weight = plan["teacher_weight"] if arm == "distilled" else 0.0
    targets = None
    if arm == "distilled":
        path = teacher_dir / "targets.npy"
        if file_sha256(path) != manifest["cache_sha256"]:
            raise ValueError("Teacher cache SHA-256 mismatch")
        targets = np.load(path, mmap_mode="r", allow_pickle=False)
        patch = config["lr_patch_size"] * model.upscale
        if targets.shape != (count, 1, 3, patch, patch) or targets.dtype != np.float32:
            raise ValueError("Teacher tensor layout mismatch")

        def loss(lr, supervision):
            prediction = model(lr)
            return (ops.mean(ops.abs(prediction - supervision[0]))
                    + weight * ops.mean(ops.abs(prediction - supervision[1])))

        trainer.grad_fn = ms.value_and_grad(loss, grad_position=None, weights=trainer.optimizer.parameters)

    identity = {**common, "arm": arm, "teacher_weight": weight, "teacher_manifest_sha256": file_sha256(manifest_path),
                "drop_path_rate_during_training": 0.0, "train_conv_backend": TRAIN_BACKEND}
    output = create_output(run / f"train_{arm}")
    parameter_count = len(model.trainable_params())
    rows = []
    ms.runtime.synchronize()
    ms.runtime.reset_peak_memory_stats()
    started = time.perf_counter()
    with (output / "train.jsonl").open("w", encoding="utf-8") as log:
        for index, expected in enumerate(manifest["rows"]):
            lr, hr, sample = dataset.batch(index, config)
            digest = batch_hash((lr, hr))
            if (expected["step"], expected["sample"], expected["batch_sha256"]) != (index + 1, sample[0], digest):
                raise ValueError(f"Paired sampler differs at step {index + 1}")
            target = hr
            if targets is not None:
                soft = targets[index]
                if hashlib.sha256(soft.tobytes()).hexdigest() != expected["target_sha256"]:
                    raise ValueError(f"Teacher target differs at step {index + 1}")
                target = np.stack((hr, soft))
            row = trainer.update(lr, target)
            row["objective"] = row.pop("loss_l1")
            row["batch_sha256"] = digest
            rows.append(row)
            log.write(json.dumps(row, allow_nan=False) + "\n")
            log.flush()
            if row["step"] % 8 == 0 or row["step"] == 1:
                print(f'{arm}: {row["step"]}/{count}, objective={row["objective"]:.7f}', flush=True)
    wall = time.perf_counter() - started
    saved = trainer.save(output / f"step_{trainer.step:06d}.ckpt", identity)
    ema_path = output / "ema.ckpt"
    exported = export_ema(ms, trainer, ema_path, saved, checkpoint, identity)
    reloaded = ms.load_checkpoint(str(ema_path))
    if set(reloaded) != set(trainer.ema) or any(
        not np.array_equal(reloaded[name].asnumpy(), value.asnumpy()) for name, value in trainer.ema.items()
    ):
        raise ValueError("EMA checkpoint differs after exact reload")
    write_json(output / "report.json", {
        "identity": identity, "environment": environment(ms, config["mode"], TRAIN_BACKEND),
        "training": config, "completed_steps": trainer.step, "trainable_tensors": parameter_count,
        "trainable_elements": sum(p.size for p in model.trainable_params()), "exact_ema_reload": True,
        "batch_sha256": [row["batch_sha256"] for row in rows], "finite_update_count": sum(
            row["all_gradients_finite"] and row["gradient_tensors"] == parameter_count for row in rows
        ),
        "first_objective": rows[0]["objective"], "last_objective": rows[-1]["objective"],
        "wall_seconds": wall, "first_update_seconds": rows[0]["audited_update_seconds"],
        "steady_update_median_seconds": statistics.median(row["audited_update_seconds"] for row in rows[1:]),
        "allocator_peak_bytes": max(row["peak_allocated_bytes"] for row in rows),
        "pool_peak_reserved_bytes": max(row["peak_reserved_bytes"] for row in rows),
        "saved_checkpoint": saved, "ema": exported,
    })


def checkpoint_path(run, arm):
    return OFFICIAL if arm == "official" else run / f"train_{arm}/ema.ckpt"


def evaluate(run, split, arm):
    from drct_ms.evaluation import file_sha256
    from drct_ms.self_ensemble import ENSEMBLE_VIEWS

    plan, config, identity = settings()
    checkpoint = checkpoint_path(run, arm)
    if split == "set14":
        frozen = read_json(run / "freeze.json")
        if (frozen["identity"] != identity or frozen["checkpoints"][arm] != file_sha256(checkpoint)
                or frozen["validation_sha256"] != file_sha256(run / "div2k-valid.json")):
            raise ValueError("Set14 requires the checkpoints, code and protocol frozen after DIV2K evaluation")
    pairs, digest, read_pair = evaluation_inputs(split, None, plan)
    expected = (identity["dataset_manifest_sha256"] if split == "div2k-valid" else
                read_json(ROOT / "docs/verification/stage3/evaluation_parity.json")["dataset_manifest_sha256"])
    count = 8 if split == "div2k-valid" else 14
    if digest != expected or len(pairs) != count:
        raise ValueError("Unexpected benchmark identity")
    ms, model, info = load_model(checkpoint, config["mode"], config["seed"], EVAL_BACKEND)
    if arm in TRAIN_ARMS and (
            info["step"] != plan["total_steps"] or info["identity"]["arm"] != arm
            or any(info["identity"][key] != value for key, value in identity.items())):
        raise ValueError("Student checkpoint provenance differs from this study")
    full_images(ms, model, pairs, read_pair, model.window_size, ENSEMBLE_VIEWS["d4"], GROUPS,
                run / f"{split}_{arm}", {"split": split, "arm": arm, "identity": identity,
                                         "dataset_manifest_sha256": digest, "checkpoint_sha256": info["checkpoint_sha256"],
                                         "environment": environment(ms, config["mode"], EVAL_BACKEND)})


def paired_delta(left, right):
    gains = [a["psnr"] - b["psnr"] for a, b in zip(left, right, strict=True)]
    return {
        "psnr_delta_db": statistics.mean(gains),
        "ssim_delta": statistics.mean(a["ssim"] - b["ssim"] for a, b in zip(left, right, strict=True)),
        "psnr_improved_images": sum(value > 0 for value in gains),
        "range_db": [min(gains), max(gains)],
    }


def audit(run, split):
    from drct_ms.evaluation import PROTOCOLS, file_sha256

    plan, _, identity = settings()
    step_count = plan["total_steps"]
    teacher_dir = run / "teacher"
    teacher_report = read_json(teacher_dir / "manifest.json")
    teacher_hash = file_sha256(teacher_dir / "manifest.json")
    order = [row["batch_sha256"] for row in teacher_report["rows"]]
    if teacher_report["identity"] != identity or len(order) != step_count or len(set(order)) != len(order):
        raise ValueError("Teacher sample manifest does not cover the fixed paired training plan")
    training = {arm: read_json(run / f"train_{arm}/report.json") for arm in TRAIN_ARMS}
    for arm, report in training.items():
        metadata = report["identity"]
        if (metadata["arm"] != arm or any(metadata[key] != value for key, value in identity.items())
                or metadata["teacher_manifest_sha256"] != teacher_hash
                or metadata["teacher_weight"] != (plan["teacher_weight"] if arm == "distilled" else 0.0)
                or report["training"] != plan["training"] or report["batch_sha256"] != order
                or report["completed_steps"] != step_count or report["finite_update_count"] != step_count
                or not report["exact_ema_reload"] or report["trainable_tensors"] != 916
                or report["trainable_elements"] != 27_580_719
                or report["ema"]["checkpoint_sha256"] != file_sha256(checkpoint_path(run, arm))):
            raise ValueError(f"Training lineage or paired update audit failed for {arm}")

    paths = {arm: run / f"{split}_{arm}/report.json" for arm in EVAL_ARMS}
    reports = {arm: read_json(path) for arm, path in paths.items()}
    reference = reports["official"]
    keys = ("id", "lr_sha256", "hr_sha256")
    pairs = [tuple(row[key] for key in keys) for row in reference["rows"]]
    count = 8 if split == "div2k-valid" else 14
    checkpoints = {arm: file_sha256(checkpoint_path(run, arm)) for arm in EVAL_ARMS}
    for arm, report in reports.items():
        if (not report["complete"] or report["split"] != split or report["arm"] != arm
                or report["protocol"] != PROTOCOLS["y_shave4"] or report["identity"] != identity
                or report["dataset_manifest_sha256"] != reference["dataset_manifest_sha256"]
                or report["checkpoint_sha256"] != checkpoints[arm] or len(report["rows"]) != count
                or report["views_by_mode"] != {key: list(indices) for key, indices in GROUPS.items()}
                or [tuple(row[key] for key in keys) for row in report["rows"]] != pairs):
            raise ValueError(f"Evaluation is incomplete or unpaired for {arm}")
    averages = {arm: {name: report["modes"][name]["average"] for name in GROUPS}
                for arm, report in reports.items()}
    comparisons = {
        name: {f"{left}_vs_{right}": paired_delta(
            [row["scores"][name] for row in reports[left]["rows"]],
            [row["scores"][name] for row in reports[right]["rows"]],
        ) for left, right in (("hr", "official"), ("distilled", "hr"), ("distilled", "official"))}
        for name in GROUPS
    }
    summary = {
        "identity": identity, "split": split, "protocol": reference["protocol"], "images": count,
        "evaluation_manifest_sha256": reference["dataset_manifest_sha256"], "checkpoints": checkpoints,
        "report_sha256": {arm: file_sha256(path) for arm, path in paths.items()},
        "averages": averages, "paired": comparisons,
        "same_sampler": True, "finite_update_count": {arm: training[arm]["finite_update_count"] for arm in TRAIN_ARMS},
        "train_wall_seconds": {arm: training[arm]["wall_seconds"] for arm in TRAIN_ARMS},
        "teacher_forward_count": teacher_report["forward_count"], "teacher_wall_seconds": teacher_report["wall_seconds"],
    }
    path = run / f"{split}.json"
    write_json(path, summary)
    if split == "div2k-valid":
        selection = max(EVAL_ARMS, key=lambda arm: (averages[arm]["d4"]["psnr"], averages[arm]["d4"]["ssim"]))
        write_json(run / "freeze.json", {"identity": identity, "checkpoints": checkpoints,
                                       "validation_sha256": file_sha256(path), "selected_by_div2k_d4": selection})
    print(json.dumps(summary, indent=2))


def main():
    require_cloud_workspace()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("teacher")
    training = commands.add_parser("train")
    training.add_argument("--arm", choices=TRAIN_ARMS, required=True)
    evaluation = commands.add_parser("evaluate")
    evaluation.add_argument("--arm", choices=EVAL_ARMS, required=True)
    for command in (evaluation, commands.add_parser("audit")):
        command.add_argument("--split", choices=("div2k-valid", "set14"), required=True)
    args = parser.parse_args()
    run = args.run.resolve()
    if not run.is_relative_to(WORK) or run == WORK or not run.is_dir():
        raise ValueError("Use a dedicated experiment directory on the cloud work volume")
    if args.command == "teacher":
        teacher(run)
    elif args.command == "train":
        train(run, args.arm)
    elif args.command == "evaluate":
        evaluate(run, args.split, args.arm)
    else:
        audit(run, args.split)


if __name__ == "__main__":
    main()
