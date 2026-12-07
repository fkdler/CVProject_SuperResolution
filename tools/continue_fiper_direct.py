"""Continue the paired FIPER teacher warm-up and score only the frozen DIV2K eight."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import time

from tools.cloud_guard import require_cloud_workspace
from tools.experiment import OFFICIAL, WORK, batch_hash, create_output, environment, load_model, parameter_digest, read_json, write_json
from tools.study_fiper_direct import (BACKEND, PLAN, VARIANTS, build_head, checked_data, device_snapshot, load_backbones,
                                      paired_diagnostics, paired_heads, source_identity)


TRAINING_KERNEL = "src/drct_ms/models/fiper_training.py"


def continuation_parity(args, plan):
    from drct_ms.checkpoint import sha256

    sources = source_identity()
    kernel_digest = sources.pop(TRAINING_KERNEL)
    report = read_json(args.parity_report)
    if (report["passed"] is not True or report["plan_sha256"] != sha256(args.plan)
            or report["source_sha256"] != sources or report["architecture"] != plan["architecture"]):
        raise ValueError("The original FIPER sources or plan differ from the audited model")
    return report, sources, {TRAINING_KERNEL: kernel_digest, "tools/continue_fiper_direct.py": sha256(__file__)}


def optimized_heads(heads, plan):
    from drct_ms.models.fiper_training import FIPERStageATrainingHead

    optimized = {}
    for name, original in heads.items():
        head = FIPERStageATrainingHead(name, **plan["architecture"], chunk_rows=original.chunk_rows)
        initial = original.parameters_dict()
        for key, parameter in head.parameters_dict().items():
            parameter.set_data(initial[key].value())
        if parameter_digest(head) != parameter_digest(original):
            raise AssertionError(f"Optimized initialization differs for {name}")
        optimized[name] = head
    return optimized


def first_batch_probe(ms, trainers, features, target, output):
    import numpy as np

    features, target = ms.Tensor(features, ms.float32), ms.Tensor(target, ms.float32)
    arrays = {"teacher.features": features.asnumpy(), "teacher.rgb": target.asnumpy()}
    for name, trainer in trainers.items():
        trainer.model.set_train(True)
        arrays[f"{name}.output"] = trainer.model(features).asnumpy()
        loss, gradients = trainer.grad_fn(features, target)
        arrays[f"{name}.loss"] = loss.asnumpy()
        for parameter, gradient in zip(trainer.optimizer.parameters, gradients, strict=True):
            arrays[f"{name}.grad.{parameter.name}"] = gradient.asnumpy()
    if not all(np.isfinite(value).all() for value in arrays.values()):
        raise FloatingPointError("Nonfinite first-batch probe")
    np.savez(output / "first-batch.npz", **arrays)


def read_run(path):
    path = path.resolve()
    if not path.is_relative_to(WORK) or path == WORK:
        raise ValueError("Use a report directory under the persistent work volume")
    return read_json(path / "report.json")


def ema_snapshot(trainer):
    return {name: (weight.asnumpy().copy(), trainer.ema[name].asnumpy().copy())
            for name, weight in trainer.model.parameters_dict().items()}


def check_ema_update(trainer, before):
    import numpy as np

    decay = np.float32(trainer.config["ema_decay"])
    complement = np.float32(1.0 - trainer.config["ema_decay"])
    after = ema_snapshot(trainer)
    post_error, pre_error = 0.0, 0.0
    for name, (old_live, old_ema) in before.items():
        live, ema = after[name]
        expected = decay * old_ema + complement * live
        stale = decay * old_ema + complement * old_live
        post_error = max(post_error, float(np.max(np.abs(ema - expected))))
        pre_error = max(pre_error, float(np.max(np.abs(ema - stale))))
        if not np.isfinite(ema).all() or not np.allclose(ema, expected, rtol=2e-7, atol=1e-8):
            raise AssertionError(f"EMA recurrence failed for {name}")
    if not post_error < pre_error:
        raise AssertionError("EMA verification must distinguish the post-optimizer and pre-optimizer weights")
    return {"tensors_checked": len(after), "max_abs_error_post_optimizer": post_error,
            "max_abs_error_pre_optimizer": pre_error}


def train(args):
    import numpy as np
    from drct_ms.checkpoint import load_checkpoint_strict, sha256
    from drct_ms.training import Trainer

    plan = read_json(args.plan)
    config = plan["training"]
    parity, sources, execution_sources = continuation_parity(args, plan)
    dataset, holdout_hash = checked_data(args, plan)
    prior = read_run(args.resume)
    ms, teacher, backbone, transfer = load_backbones(args.pretrained, config["seed"])
    if transfer != parity["transfer"] or transfer != prior["transfer"]:
        raise ValueError("Continuation must use the audited partially transferred weights")
    del backbone
    heads = paired_heads(ms, plan, plan["capacity"]["train_chunk_rows"])
    identity = {"phase": "teacher_pilot", "plan_sha256": sha256(args.plan), "source_sha256": sources,
                "base_sha256": transfer["base_sha256"], "dataset_manifest_sha256": dataset.manifest_sha256,
                "holdout_manifest_sha256": holdout_hash, "fixed_batch": False,
                "initial_sha256": {name: parameter_digest(head) for name, head in heads.items()}}
    if prior["identity"] != identity or prior["training"] != config:
        raise ValueError("Resume sources, recipe or data differ from the paired capacity run")
    use_optimized = not args.reference_execution
    if use_optimized:
        heads = optimized_heads(heads, plan)
    trainers = {name: Trainer(head, config) for name, head in heads.items()}
    ema_audit = {"decay": config["ema_decay"], "initial_copy_tensors": {}, "observed_updates": {}}
    for name, trainer in trainers.items():
        initial = ema_snapshot(trainer)
        if not all(np.array_equal(live, ema) for live, ema in initial.values()):
            raise AssertionError(f"EMA was not initialized from the live weights for {name}")
        ema_audit["initial_copy_tensors"][name] = len(initial)
    restored = {name: t.restore(args.resume / f"{name}_state.ckpt", {**identity, "variant": name})
                for name, t in trainers.items()}
    start = prior["completed_steps"]
    if (not 0 < start < args.until_step
            or any(info["completed_steps"] != start or info["next_sample"] != start * config["batch_size"]
                   or info["checkpoint_sha256"] != prior["artifacts"][name]["state"]["checkpoint_sha256"]
                   for name, info in restored.items())):
        raise ValueError("Both trajectories must resume the same complete optimizer step")

    def teacher_pair(lr):
        target, features = teacher.forward_with_features(ms.Tensor(lr, ms.float32))
        return features.asnumpy(), target.asnumpy()

    fixed_lr, fixed_hr, fixed_samples = dataset.batch(0, config)
    fixed_features, fixed_teacher = teacher_pair(fixed_lr)
    ema_heads = {name: build_head(plan, name, plan["capacity"]["train_chunk_rows"]) for name in heads}

    def diagnostics():
        live, ema = {}, {}
        for name, head in heads.items():
            head.set_train(False)
            live[name] = paired_diagnostics(ms, head, fixed_features, fixed_teacher, fixed_hr)
            averaged = ema_heads[name]
            averaged.set_train(False)
            for key, parameter in averaged.parameters_dict().items():
                parameter.set_data(ms.Tensor(trainers[name].ema[key].asnumpy(), ms.float32))
            ema[name] = paired_diagnostics(ms, averaged, fixed_features, fixed_teacher, fixed_hr)
        return live, ema

    output = create_output(args.output)
    teacher_digest = parameter_digest(teacher)
    live, ema = diagnostics()
    probes, ema_probes = {start: live}, {start: ema}
    prior_probe = prior["fixed_batch_diagnostics"][str(start)]
    for name, result in probes[start].items():
        if abs(result["teacher_l1"] - prior_probe[name]["teacher_l1"]) > 1e-7:
            raise AssertionError(f"Fixed-crop teacher loss changed after restoring {name}")
    ms.runtime.synchronize()
    ms.runtime.reset_peak_memory_stats()
    train_started = time.perf_counter()
    times = []
    worker = ThreadPoolExecutor(max_workers=1) if use_optimized else nullcontext()
    with worker as pool, (output / "train.jsonl").open("w", encoding="utf-8") as log:
        upcoming = pool.submit(dataset.batch, start, config) if pool is not None else None
        for index in range(start, args.until_step):
            started = time.perf_counter()
            if pool is None:
                lr, hr, samples = dataset.batch(index, config)
            else:
                lr, hr, samples = upcoming.result()
                if index + 1 < args.until_step:
                    upcoming = pool.submit(dataset.batch, index + 1, config)
            expected = list(range(index * config["batch_size"], (index + 1) * config["batch_size"]))
            if [item["global_sample"] for item in samples] != expected:
                raise AssertionError("The paired crop stream is discontinuous")
            features, target = teacher_pair(lr)
            if args.probe_first_batch and index == start:
                first_batch_probe(ms, trainers, features, target, output)
            step = index + 1
            observe_ema = index == start or step in (384, 768, args.until_step)
            previous_ema = {name: ema_snapshot(t) for name, t in trainers.items()} if observe_ema else {}
            updates = {name: t.update(features, target, measure_parameters=index == start)
                       for name, t in trainers.items()}
            if any(update["step"] != step for update in updates.values()):
                raise AssertionError("Paired update counters differ")
            if observe_ema:
                ema_audit["observed_updates"][step] = {name: check_ema_update(t, previous_ema[name])
                                                        for name, t in trainers.items()}
            elapsed = time.perf_counter() - started
            times.append(elapsed)
            row = {"step": index + 1, "samples": samples, "batch_sha256": batch_hash((lr, hr)),
                   "paired_seconds": elapsed, "variants": updates}
            log.write(json.dumps(row, allow_nan=False) + "\n")
            log.flush()
            if index == start or (index + 1) % 32 == 0:
                print(f"step {index + 1}  {elapsed:.3f} seconds", flush=True)
            if step in (64, 128, 192, 384, 768, args.until_step):
                probes[step], ema_probes[step] = diagnostics()
    training_seconds = time.perf_counter() - train_started
    allocated, reserved = ms.runtime.max_memory_allocated(), ms.runtime.max_memory_reserved()
    if parameter_digest(teacher) != teacher_digest or not np.array_equal(teacher_pair(fixed_lr)[1], fixed_teacher):
        raise AssertionError("Frozen teacher changed during paired distillation")
    artifacts = {}
    for name, trainer in trainers.items():
        metadata = {**identity, "variant": name}
        state_path = output / f"{name}_state.ckpt"
        record = {"state": trainer.save(state_path, metadata)}
        for kind, values in (("live", trainer.model.parameters_dict()), ("ema", trainer.ema)):
            path = output / f"{name}_{kind}.ckpt"
            temp = path.with_suffix(".part.ckpt")
            ms.save_checkpoint([{"name": k, "data": v} for k, v in values.items()], str(temp))
            temp.replace(path)
            replay = build_head(plan, name, plan["capacity"]["train_chunk_rows"])
            load_checkpoint_strict(replay, path)
            if any(not np.array_equal(p.asnumpy(), values[k].asnumpy()) for k, p in replay.parameters_dict().items()):
                raise AssertionError(f"Readback differs for {name}/{kind}")
            record[f"{kind}_sha256"] = sha256(path)
        record["verified_restore"] = Trainer(replay, config).restore(state_path, metadata)
        artifacts[name] = record
    report = {"phase": "teacher_warmup", "identity": identity, "training": config, "transfer": transfer,
              "environment": environment(ms, "pynative", BACKEND), "resumed": restored, "start_step": start,
              "completed_steps": args.until_step, "paired_batches": len(times), "paired_crops": len(times) * config["batch_size"],
              "all_gradients_finite": True, "frozen_teacher_sha256": teacher_digest, "artifacts": artifacts,
              "execution": {"prefetch_batches": int(use_optimized),
                            "training_sampler": "integer_lr64_full_crop" if use_optimized else "bicubic",
                            "source_sha256": execution_sources},
              "trainer_sha256": sha256(__file__), "fixed_samples": fixed_samples, "fixed_batch_diagnostics": probes,
              "fixed_batch_ema_diagnostics": ema_probes, "ema_audit": ema_audit,
              "first_step_seconds": times[0], "warm_pair_p50_seconds": statistics.median(times[2:] or times),
              "training_wall_seconds": training_seconds, "training_peak_allocated_bytes": allocated,
              "training_peak_reserved_bytes": reserved}
    write_json(output / "report.json", report)


def evaluate(args):
    import numpy as np
    from drct_ms.checkpoint import load_checkpoint_strict, sha256
    from drct_ms.evaluation import input_from_bgr, metrics, reflect_pad_to_window, to_bgr_uint8, unpad_output
    from tools.fetch_set14 import png_header

    plan = read_json(args.plan)
    parity, sources, execution_sources = continuation_parity(args, plan)
    dataset, holdout_hash = checked_data(args, plan)
    early = read_run(args.before)
    final = read_run(args.after)
    identity = final["identity"]
    if (early["identity"] != identity or final["start_step"] != early["completed_steps"]
            or identity["dataset_manifest_sha256"] != dataset.manifest_sha256
            or identity["holdout_manifest_sha256"] != holdout_hash or identity["source_sha256"] != sources
            or identity["base_sha256"] != parity["transfer"]["base_sha256"]):
        raise ValueError("Paired evaluation lineage differs")
    ms, teacher, info = load_model(args.pretrained, "pynative", plan["training"]["seed"], BACKEND)
    if info["kind"] != "official_conversion" or info["checkpoint_sha256"] != identity["base_sha256"]:
        raise ValueError("The evaluation teacher differs from the training teacher")
    heads, checkpoints = {}, {}
    early_kinds = ("ema", "live") if args.include_before_live else ("ema",)
    for directory, report, kinds in ((args.before, early, early_kinds), (args.after, final, ("ema", "live"))):
        for name in VARIANTS:
            for kind in kinds:
                path = directory / f"{name}_{kind}.ckpt"
                digest = sha256(path)
                if digest != report["artifacts"][name][f"{kind}_sha256"]:
                    raise ValueError(f"Checkpoint hash differs for {path}")
                label = f"{name}_{kind}_{report['completed_steps']}"
                head = build_head(plan, name, plan["capacity"]["eval_chunk_rows"])
                load_checkpoint_strict(head, path)
                head.set_train(False)
                heads[label] = head
                checkpoints[label] = {"checkpoint_sha256": digest, "step": report["completed_steps"], "weights": kind}

    def padded_area(pair):
        data = png_header(dataset.paths[pair["id"]][0])
        return ((data["height"] + 15) // 16) * ((data["width"] + 15) // 16)

    pairs = sorted(dataset.valid_pairs, key=padded_area, reverse=True)
    if [p["id"] for p in dataset.valid_pairs] != ["0801", "0814", "0827", "0840", "0853", "0866", "0879", "0892"]:
        raise AssertionError("The report is restricted to the historical DIV2K eight")
    output = create_output(args.output)
    report = {"complete": False, "split": "div2k-valid", "protocol": {"quantize": "uint8", "channel": "BT.601 Y", "crop_hr": 4},
              "teacher_protocol": "continuous RGB [0,1] scale, after unpad, no clamp or shave",
              "environment": environment(ms, "pynative", BACKEND), "dataset_manifest_sha256": dataset.manifest_sha256,
              "holdout_manifest_sha256": holdout_hash, "teacher_checkpoint_sha256": info["checkpoint_sha256"],
              "evaluator_sha256": sha256(__file__), "source_sha256": sources, "head_checkpoints": checkpoints,
              "execution_source_sha256": execution_sources,
              "evaluation_order": [p["id"] for p in pairs], "rows": []}
    ms.runtime.synchronize()
    ms.runtime.reset_peak_memory_stats()
    began = time.perf_counter()
    for pair in pairs:
        key = pair["id"]
        lr, hr, trim = dataset.read_pair(key)
        padded, layout = reflect_pad_to_window(input_from_bgr(lr), 16)
        started = time.perf_counter()
        teacher_rgb, features = teacher.forward_with_features(ms.Tensor(padded, ms.float32))
        target = unpad_output(teacher_rgb.asnumpy(), layout)
        secs = time.perf_counter() - started
        quantized = to_bgr_uint8(target)
        row = {"id": key, "lr_shape": list(lr.shape[:2]), **trim, "lr_sha256": pair["lr"]["sha256"],
               "hr_sha256": pair["hr"]["sha256"], "official": {**metrics(quantized, hr), "seconds": secs,
                   "prediction_sha256": hashlib.sha256(quantized.tobytes()).hexdigest()}}
        for name, head in heads.items():
            started = time.perf_counter()
            prediction = unpad_output(head(features).asnumpy(), layout)
            elapsed = time.perf_counter() - started
            if prediction.shape != target.shape or not np.isfinite(prediction).all():
                raise AssertionError(f"Nonfinite or misaligned output for {key}/{name}")
            delta = prediction - target
            mse = float(np.mean(delta * delta, dtype=np.float64))
            if mse <= 0:
                raise AssertionError(f"Unexpected exact reproduction of the official teacher for {key}/{name}")
            row[name] = {**metrics(to_bgr_uint8(prediction), hr), "teacher_l1": float(np.mean(np.abs(delta), dtype=np.float64)),
                         "teacher_mse": mse, "teacher_rgb_psnr": -10 * math.log10(mse), "head_seconds": elapsed}
        report["rows"].append(row)
        write_json(output / "report.json", report)
        print(f"evaluated {key}", flush=True)

    rows = sorted(report["rows"], key=lambda row: row["id"])
    reference_fields = ("psnr", "ssim")
    student_fields = (*reference_fields, "teacher_l1", "teacher_mse", "teacher_rgb_psnr")
    summary = {}
    for name in ("official", *heads):
        fields = reference_fields if name == "official" else student_fields
        summary[name] = {field: statistics.mean(row[name][field] for row in rows) for field in fields}
        if name != "official":
            gains = [row[name]["psnr"] - row["official"]["psnr"] for row in rows]
            summary[name].update({"mean_psnr_delta_to_official": statistics.mean(gains),
                                  "improved_vs_official": sum(gain > 0 for gain in gains)})
    prefix = ("id", "lr_shape", "lr_sha256", "hr_sha256")
    columns = [*prefix, *(f"official_{field}" for field in reference_fields),
               *(f"{name}_{field}" for name in heads for field in student_fields)]
    with (output / "per-image.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({**{k: row[k] for k in prefix}, **{f"official_{k}": row["official"][k] for k in reference_fields},
                             **{f"{name}_{k}": row[name][k] for name in heads for k in student_fields}})
    report.update({"complete": True, "rows": rows, "average": summary, "wall_seconds": time.perf_counter() - began,
                   "peak_allocated_bytes": ms.runtime.max_memory_allocated(),
                   "peak_reserved_bytes": ms.runtime.max_memory_reserved(), "device_after": device_snapshot()})
    write_json(output / "report.json", report)


def main():
    require_cloud_workspace()
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    for name, action in (("train", train), ("evaluate", evaluate)):
        command = commands.add_parser(name)
        command.add_argument("--plan", default=PLAN, type=Path)
        command.add_argument("--pretrained", default=OFFICIAL, type=Path)
        for flag in ("dataset", "holdout-manifest", "parity-report", "output"):
            command.add_argument(f"--{flag}", type=Path, required=True)
        command.set_defaults(action=action)
        if name == "train":
            command.add_argument("--resume", type=Path, required=True)
            command.add_argument("--until-step", type=int, required=True)
            command.add_argument("--reference-execution", action="store_true",
                                 help="Use serial loading and the original bicubic sampler for validation")
            command.add_argument("--probe-first-batch", action="store_true",
                                 help="Save first-update outputs, loss and gradients for paired validation")
        else:
            command.add_argument("--before", type=Path, required=True)
            command.add_argument("--after", type=Path, required=True)
            command.add_argument("--include-before-live", action="store_true")
    args = parser.parse_args()
    args.action(args)


if __name__ == "__main__":
    main()
