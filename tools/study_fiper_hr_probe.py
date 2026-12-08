"""Fork the paired FIPER checkpoints into a fixed-backbone HR supervision probe."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import statistics
import time

from tools.cloud_guard import require_cloud_workspace
from tools.continue_fiper_direct import (check_ema_update, continuation_parity, ema_snapshot,
                                       optimized_heads, read_run)
from tools.experiment import OFFICIAL, batch_hash, create_output, environment, parameter_digest, read_json, write_json
from tools.study_fiper_direct import (BACKEND, PLAN, VARIANTS, build_head, checked_data, load_backbones,
                                     paired_diagnostics, paired_heads)


ORIGINAL_PROBE_SHA256 = "10cd457975ec83324b6e8de397fb072ddbb2f3d7932713e4daefa752cc12eb18"
START_FOR_ENDPOINT = {5500: 5000, 6000: 5500, 7000: 6000, 8000: 7000}


def fixed_diagnostics(ms, trainers, features, teacher, hr, ema_heads):
    live, ema = {}, {}
    for name, trainer in trainers.items():
        trainer.model.set_train(False)
        live[name] = paired_diagnostics(ms, trainer.model, features, teacher, hr)
        averaged = ema_heads[name]
        averaged.set_train(False)
        for key, parameter in averaged.parameters_dict().items():
            parameter.set_data(trainer.ema[key].value())
        ema[name] = paired_diagnostics(ms, averaged, features, teacher, hr)
    return live, ema


def target_losses(ms, trainers, features, teacher, hr):
    import numpy as np

    if (hr.shape != teacher.shape or hr.dtype != np.float32 or not np.isfinite(hr).all()
            or np.min(hr) < 0 or np.max(hr) > 1 or np.array_equal(hr, teacher)):
        raise AssertionError("Expected correctly normalized, distinct ground-truth HR crops")
    audit = {
        "ground_truth_sha256": hashlib.sha256(hr.tobytes()).hexdigest(),
        "teacher_rgb_sha256": hashlib.sha256(teacher.tobytes()).hexdigest(),
        "shape": list(hr.shape), "dtype": str(hr.dtype), "heads": {},
    }
    for name, trainer in trainers.items():
        trainer.model.set_train(True)
        prediction = trainer.model(ms.Tensor(features, ms.float32)).asnumpy()
        audit["heads"][name] = {
            "expected_hr_rgb_l1": float(np.mean(np.abs(prediction - hr), dtype=np.float64)),
            "alternative_teacher_rgb_l1": float(np.mean(np.abs(prediction - teacher), dtype=np.float64)),
        }
    return audit


def save_heads(ms, plan, trainers, config, output, identity):
    import numpy as np
    from drct_ms.checkpoint import load_checkpoint_strict, sha256
    from drct_ms.training import Trainer

    artifacts = {}
    for name, trainer in trainers.items():
        metadata = {**identity, "variant": name}
        state_path = output / f"{name}_state.ckpt"
        record = {"state": trainer.save(state_path, metadata)}
        replay = build_head(plan, name, plan["capacity"]["train_chunk_rows"])
        for kind, values in (("live", trainer.model.parameters_dict()), ("ema", trainer.ema)):
            path = output / f"{name}_{kind}.ckpt"
            temp = path.with_suffix(".part.ckpt")
            ms.save_checkpoint([{"name": key, "data": value} for key, value in values.items()], str(temp))
            temp.replace(path)
            load_checkpoint_strict(replay, path)
            if any(not np.array_equal(p.asnumpy(), values[k].asnumpy()) for k, p in replay.parameters_dict().items()):
                raise AssertionError(f"Readback differs for {name}/{kind}")
            record[f"{kind}_sha256"] = sha256(path)
        record["verified_restore"] = Trainer(replay, config).restore(state_path, metadata)
        artifacts[name] = record
    return artifacts


def train(args):
    import numpy as np
    from drct_ms.checkpoint import sha256
    from drct_ms.training import Trainer

    plan = read_json(args.plan)
    config = plan["training"]
    parity, sources, execution_sources = continuation_parity(args, plan)
    dataset, holdout_hash = checked_data(args, plan)
    fork = read_run(args.fork)
    ms, teacher, backbone, transfer = load_backbones(args.pretrained, config["seed"])
    del backbone
    teacher_digest = parameter_digest(teacher)
    heads = paired_heads(ms, plan, plan["capacity"]["train_chunk_rows"])
    parent_identity = {"phase": "teacher_pilot", "plan_sha256": sha256(args.plan), "source_sha256": sources,
                       "base_sha256": transfer["base_sha256"], "dataset_manifest_sha256": dataset.manifest_sha256,
                       "holdout_manifest_sha256": holdout_hash, "fixed_batch": False,
                       "initial_sha256": {name: parameter_digest(head) for name, head in heads.items()}}
    if (fork["completed_steps"] != 5000 or fork["identity"] != parent_identity or fork["training"] != config
            or transfer != parity["transfer"] or transfer != fork["transfer"]
            or teacher_digest != fork["frozen_teacher_sha256"]
            or fork["execution"] != {"prefetch_batches": 1, "training_sampler": "integer_lr64_full_crop",
                                     "source_sha256": execution_sources}):
        raise ValueError("The B probe must fork the audited 5,000-step Stage A pair")
    resume = args.resume or args.fork
    prior = read_run(resume)
    start = prior["completed_steps"]
    trainer_sha = sha256(__file__)
    original_sha = prior["identity"].get("probe_source_sha256") if args.resume else trainer_sha
    if original_sha not in (ORIGINAL_PROBE_SHA256, trainer_sha):
        raise ValueError("The HR checkpoint was created by an unaudited probe")
    allowed_writers = (trainer_sha, ORIGINAL_PROBE_SHA256) if start <= 6000 else (trainer_sha,)
    if args.resume and prior["trainer_sha256"] not in allowed_writers:
        raise ValueError("Unexpected writer for the HR checkpoint")
    identity = {
        **parent_identity, "phase": "ground_truth_hr_probe", "supervision": "ground_truth_rgb_l1",
        "fork_step": 5000, "fork_report_sha256": sha256(args.fork / "report.json"),
        "fork_checkpoints": {name: fork["artifacts"][name]["state"]["checkpoint_sha256"] for name in VARIANTS},
        "probe_source_sha256": original_sha,
    }
    resume_identity = identity if args.resume else parent_identity
    if (start != START_FOR_ENDPOINT[args.until_step] or bool(args.resume) != (start != 5000)
            or prior["identity"] != resume_identity or prior["training"] != config):
        raise ValueError("Use the checkpoint immediately preceding the requested endpoint")
    trainers = {name: Trainer(head, config) for name, head in optimized_heads(heads, plan).items()}
    restored = {}
    for name, trainer in trainers.items():
        state = trainer.restore(resume / f"{name}_state.ckpt", {**resume_identity, "variant": name})
        if (state["state_tensors_exactly_restored"] != 291 or state["completed_steps"] != start
                or state["next_sample"] != start * config["batch_size"]
                or state["checkpoint_sha256"] != prior["artifacts"][name]["state"]["checkpoint_sha256"]):
            raise AssertionError(f"Checkpoint or sampler boundary differs for {name}")
        restored[name] = state

    fixed_lr, fixed_hr, fixed_samples = dataset.batch(0, config)
    fixed_rgb, fixed_features = teacher.forward_with_features(ms.Tensor(fixed_lr, ms.float32))
    fixed_rgb, fixed_features = fixed_rgb.asnumpy(), fixed_features.asnumpy()
    ema_heads = {name: build_head(plan, name, plan["capacity"]["train_chunk_rows"]) for name in VARIANTS}
    start_live, start_ema = fixed_diagnostics(ms, trainers, fixed_features, fixed_rgb, fixed_hr, ema_heads)
    if fixed_samples != prior["fixed_samples"]:
        raise AssertionError("Fixed diagnostic crops changed")
    for weight_type, report_key in ((start_live, "fixed_batch_diagnostics"), (start_ema, "fixed_batch_ema_diagnostics")):
        for name in VARIANTS:
            if abs(weight_type[name]["teacher_l1"] - prior[report_key][str(start)][name]["teacher_l1"]) > 1e-7:
                raise AssertionError(f"Fixed-crop diagnostic differs after restoring {name}")

    output = create_output(args.output)
    ms.runtime.synchronize()
    ms.runtime.reset_peak_memory_stats()
    started = time.perf_counter()
    elapsed = []
    target_audit = None
    ema_audit = {"decay": config["ema_decay"], "observed_updates": {}}
    with ThreadPoolExecutor(max_workers=1) as pool, (output / "train.jsonl").open("w", encoding="utf-8") as log:
        pending = pool.submit(dataset.batch, start, config)
        for index in range(start, args.until_step):
            began = time.perf_counter()
            lr, hr, samples = pending.result()
            if index + 1 < args.until_step:
                pending = pool.submit(dataset.batch, index + 1, config)
            batch = config["batch_size"]
            if [item["global_sample"] for item in samples] != list(range(index * batch, (index + 1) * batch)):
                raise AssertionError("The paired crop stream is discontinuous")
            teacher_rgb, features = teacher.forward_with_features(ms.Tensor(lr, ms.float32))
            features = features.asnumpy()
            step = index + 1
            if index == start:
                target_audit = target_losses(ms, trainers, features, teacher_rgb.asnumpy(), hr)
            observe = index == start or step == args.until_step
            previous = {name: ema_snapshot(t) for name, t in trainers.items()} if observe else {}
            updates = {name: t.update(features, hr, measure_parameters=index == start) for name, t in trainers.items()}
            if any(update["step"] != step for update in updates.values()):
                raise AssertionError("Paired optimizer update counters differ")
            if index == start:
                for name, update in updates.items():
                    check = target_audit["heads"][name]
                    loss = check["measured_loss_l1"] = update["loss_l1"]
                    if (abs(loss - check["expected_hr_rgb_l1"]) > 1e-6
                            or abs(loss - check["alternative_teacher_rgb_l1"]) < 1e-5):
                        raise AssertionError(f"The first loss for {name} must match HR supervision")
                write_json(output / "first-target.json", target_audit)
            if observe:
                ema_audit["observed_updates"][step] = {
                    name: check_ema_update(t, previous[name]) for name, t in trainers.items()
                }
            duration = time.perf_counter() - began
            elapsed.append(duration)
            row = {"step": step, "samples": samples, "batch_sha256": batch_hash((lr, hr)),
                   "paired_seconds": duration, "variants": updates}
            log.write(json.dumps(row, allow_nan=False) + "\n")
            log.flush()
            if index == start or step % 32 == 0:
                print(f"step {step}  {duration:.3f} seconds", flush=True)
    training_seconds = time.perf_counter() - started
    allocated, reserved = ms.runtime.max_memory_allocated(), ms.runtime.max_memory_reserved()
    if parameter_digest(teacher) != teacher_digest or not np.array_equal(
        teacher.forward_with_features(ms.Tensor(fixed_lr, ms.float32))[0].asnumpy(), fixed_rgb
    ):
        raise AssertionError("Frozen teacher weights or fixed RGB output changed")
    final_live, final_ema = fixed_diagnostics(ms, trainers, fixed_features, fixed_rgb, fixed_hr, ema_heads)
    artifacts = save_heads(ms, plan, trainers, config, output, identity)
    write_json(output / "report.json", {
        "phase": identity["phase"], "identity": identity, "training": config, "transfer": transfer,
        "environment": environment(ms, "pynative", BACKEND), "resumed": restored, "start_step": start,
        "completed_steps": args.until_step, "paired_batches": len(elapsed), "paired_crops": len(elapsed) * config["batch_size"],
        "all_gradients_finite": True, "frozen_teacher_sha256": teacher_digest,
        "execution": fork["execution"], "trainer_sha256": trainer_sha,
        "fixed_samples": fixed_samples, "fixed_batch_diagnostics": {start: start_live, args.until_step: final_live},
        "fixed_batch_ema_diagnostics": {start: start_ema, args.until_step: final_ema},
        "target_audit": target_audit, "ema_audit": ema_audit, "artifacts": artifacts,
        "first_step_seconds": elapsed[0], "warm_pair_p50_seconds": statistics.median(elapsed[10:]),
        "training_wall_seconds": training_seconds, "training_peak_allocated_bytes": allocated,
        "training_peak_reserved_bytes": reserved,
    })


def main():
    require_cloud_workspace()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=PLAN)
    parser.add_argument("--pretrained", type=Path, default=OFFICIAL)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--until-step", type=int, choices=START_FOR_ENDPOINT, required=True)
    for flag in ("dataset", "holdout-manifest", "parity-report", "fork", "output"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    train(parser.parse_args())


if __name__ == "__main__":
    main()
