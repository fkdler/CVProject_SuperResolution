"""Compare a metric-aligned luminance loss with the round 12 RGB-only control."""

import argparse
import json
from pathlib import Path
import statistics
import time

from tools.cloud_guard import require_cloud_workspace
from tools.experiment import (
    OFFICIAL, ROOT, WORK, batch_hash, create_output, environment, evaluation_inputs,
    export_ema, load_model, read_json, write_json,
)
from tools.study_d4_distillation import (
    EVAL_BACKEND, GROUPS, PLAN, TRAIN_BACKEND, paired_delta, settings, training_data,
)
from tools.study_d4_view_budget import full_images


ARM = "luminance"
HR_SHA256 = "de7d98b7b9807cebed05b65297739c63a34061ff15ce17bcd86a75ecfd112c6c"
Y_WEIGHT = 0.25
Y_COEFFICIENTS = [65.481, 128.553, 24.966]
SHAVE = 4
EPSILON = 1e-6


def study_settings(reference):
    from drct_ms.evaluation import file_sha256

    plan, config, shared = settings()
    prior = read_json(reference / "train_hr/report.json")
    if (prior["training"] != config or prior["completed_steps"] != plan["total_steps"]
            or prior["finite_update_count"] != plan["total_steps"] or not prior["exact_ema_reload"]
            or prior["identity"]["arm"] != "hr" or prior["ema"]["checkpoint_sha256"] != HR_SHA256
            or any(prior["identity"][key] != value for key, value in shared.items())):
        raise ValueError("Expected the audited round 12 HR control")
    identity = {**shared, "arm": ARM, "train_conv_backend": TRAIN_BACKEND, "drop_path_rate_during_training": 0.0,
                "round12_hr_sha256": HR_SHA256, "round12_hr_report_sha256": file_sha256(reference / "train_hr/report.json"),
                "study_sha256": file_sha256(__file__),
                "loss": {"y_rmse_weight": Y_WEIGHT, "y_rgb_coefficients_255": Y_COEFFICIENTS,
                         "y_shave_hr": SHAVE, "y_mse_epsilon": EPSILON}}
    return plan, config, identity, prior


def train(run, reference):
    import numpy as np
    from mindspore import ops
    from drct_ms.models.drct import DropPath
    from drct_ms.training import Trainer

    plan, config, identity, prior = study_settings(reference)
    dataset = training_data(plan, identity)
    ms, model, pretrained = load_model(OFFICIAL, config["mode"], config["seed"], TRAIN_BACKEND)
    for _, cell in model.cells_and_names():
        if isinstance(cell, DropPath):
            cell.drop_prob = 0.0
    trainer = Trainer(model, config)
    coefficients = ms.Tensor([value / 255 for value in Y_COEFFICIENTS], ms.float32).reshape((1, 3, 1, 1))

    def loss(lr, hr):
        residual = model(lr) - hr
        interior = residual[:, :, SHAVE:-SHAVE, SHAVE:-SHAVE]
        y_error = ops.sum(interior * coefficients, dim=1)
        return ops.mean(ops.abs(residual)) + Y_WEIGHT * ops.sqrt(ops.mean(y_error * y_error) + EPSILON)

    trainer.grad_fn = ms.value_and_grad(loss, grad_position=None, weights=trainer.optimizer.parameters)
    output = create_output(run / "train_luminance")
    parameter_count = len(model.trainable_params())
    element_count = sum(parameter.size for parameter in model.trainable_params())
    if (parameter_count, element_count) != (prior["trainable_tensors"], prior["trainable_elements"]):
        raise ValueError("Trainable tensors differ from the RGB loss control")
    rows = []
    ms.runtime.synchronize()
    ms.runtime.reset_peak_memory_stats()
    started = time.perf_counter()
    with (output / "train.jsonl").open("w", encoding="utf-8") as log:
        for index, expected in enumerate(prior["batch_sha256"]):
            lr, hr, _ = dataset.batch(index, config)
            digest = batch_hash((lr, hr))
            if digest != expected:
                raise ValueError(f"Paired training batch differs at update {index + 1}")
            row = trainer.update(lr, hr)
            row["objective"] = row.pop("loss_l1")
            row["batch_sha256"] = digest
            rows.append(row)
            log.write(json.dumps(row, allow_nan=False) + "\n")
            log.flush()
            if row["step"] == 1 or row["step"] % 8 == 0:
                print(f'{row["step"]}/{plan["total_steps"]} objective={row["objective"]:.7f}', flush=True)
    wall = time.perf_counter() - started
    finite = sum(row["all_gradients_finite"] and row["gradient_tensors"] == parameter_count for row in rows)
    if trainer.step != plan["total_steps"] or finite != trainer.step:
        raise ValueError("Incomplete finite-gradient training run")
    saved = trainer.save(output / f"step_{trainer.step:06d}.ckpt", identity)
    checkpoint = output / "ema.ckpt"
    exported = export_ema(ms, trainer, checkpoint, saved, pretrained, identity)
    readback = ms.load_checkpoint(str(checkpoint))
    if set(readback) != set(trainer.ema) or any(
        not np.array_equal(readback[name].asnumpy(), value.asnumpy()) for name, value in trainer.ema.items()
    ):
        raise ValueError("EMA differs after exact reload")
    write_json(output / "report.json", {
        "identity": identity, "environment": environment(ms, config["mode"], TRAIN_BACKEND),
        "training": config, "completed_steps": trainer.step, "trainable_tensors": parameter_count,
        "trainable_elements": element_count, "exact_ema_reload": True, "finite_update_count": finite,
        "batch_sha256": [row["batch_sha256"] for row in rows], "wall_seconds": wall,
        "steady_update_median_seconds": statistics.median(row["audited_update_seconds"] for row in rows[1:]),
        "allocator_peak_bytes": max(row["peak_allocated_bytes"] for row in rows),
        "saved_checkpoint": saved, "ema": exported,
    })


def evaluate(run, reference, split):
    from drct_ms.evaluation import PROTOCOLS, file_sha256
    from drct_ms.self_ensemble import ENSEMBLE_VIEWS

    plan, config, identity, _ = study_settings(reference)
    path = run / "train_luminance/ema.ckpt"
    ms, model, info = load_model(path, config["mode"], config["seed"], EVAL_BACKEND)
    if info["identity"] != identity or info["step"] != plan["total_steps"]:
        raise ValueError("Candidate checkpoint identity differs")
    valid = split == "div2k-valid"
    if not valid:
        frozen = read_json(run / "freeze.json")
        if (frozen["identity"] != identity or frozen["checkpoint_sha256"] != info["checkpoint_sha256"]
                or frozen["validation_sha256"] != file_sha256(run / "div2k-valid.json")):
            raise ValueError("Set14 requires the frozen candidate from DIV2K")
    pairs, data_sha, read_pair = evaluation_inputs(split, None, plan)
    data_reference = ROOT / ("docs/verification/experiment_baseline/acceptance.json" if valid else
                             "docs/verification/stage3/evaluation_parity.json")
    if data_sha != read_json(data_reference)["dataset_manifest_sha256"] or len(pairs) != (8 if valid else 14):
        raise ValueError("Expected the audited validation or test dataset")
    previous = {arm: read_json(reference / f"{split}_{arm}/report.json") for arm in ("official", "hr")}
    keys = ("id", "lr_sha256", "hr_sha256")
    pair_hashes = sorted((pair["id"], pair["lr"]["sha256"], pair["hr"]["sha256"]) for pair in pairs)
    for arm, report in previous.items():
        checkpoint_sha = identity["pretrained_sha256"] if arm == "official" else HR_SHA256
        if (report["dataset_manifest_sha256"] != data_sha or report["checkpoint_sha256"] != checkpoint_sha
                or report["protocol"] != PROTOCOLS["y_shave4"] or not report["complete"]
                or [tuple(row[key] for key in keys) for row in report["rows"]] != pair_hashes
                or report["views_by_mode"] != {name: list(indices) for name, indices in GROUPS.items()}):
            raise ValueError(f"Expected the paired round 12 evaluation for {split}/{arm}")
    scores = full_images(ms, model, pairs, read_pair, model.window_size, ENSEMBLE_VIEWS["d4"], GROUPS,
                         run / split, {"split": split, "arm": ARM, "identity": identity,
                                       "dataset_manifest_sha256": data_sha, "checkpoint_sha256": info["checkpoint_sha256"],
                                       "environment": environment(ms, config["mode"], EVAL_BACKEND)})
    reports = {**previous, ARM: scores}
    averages = {arm: {mode: report["modes"][mode]["average"] for mode in GROUPS} for arm, report in reports.items()}
    comparisons = {mode: {arm: paired_delta([row["scores"][mode] for row in scores["rows"]],
                                            [row["scores"][mode] for row in report["rows"]])
                          for arm, report in previous.items()} for mode in GROUPS}
    output = run / f"{split}.json"
    write_json(output, {"identity": identity, "dataset_manifest_sha256": data_sha, "averages": averages,
                        "luminance_vs_round12": comparisons, "checkpoint_sha256": info["checkpoint_sha256"],
                        "report_sha256": {arm: file_sha256(reference / f"{split}_{arm}/report.json") for arm in previous}
                        | {ARM: file_sha256(run / split / "report.json")}})
    if valid:
        write_json(run / "freeze.json", {"identity": identity, "checkpoint_sha256": info["checkpoint_sha256"],
                                        "validation_sha256": file_sha256(output), "modes": list(GROUPS)})
    print(json.dumps(averages, indent=2))


def main():
    require_cloud_workspace()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--reference-run", type=Path, required=True)
    parser.add_argument("command", choices=("train", "div2k-valid", "set14"))
    args = parser.parse_args()
    run, reference = args.run.resolve(), args.reference_run.resolve()
    if any(not path.is_dir() or not path.is_relative_to(WORK) or path == WORK for path in (run, reference)):
        raise ValueError("Use dedicated ModelArts persistent directories")
    if args.command == "train":
        train(run, reference)
    else:
        evaluate(run, reference, args.command)


if __name__ == "__main__":
    main()
