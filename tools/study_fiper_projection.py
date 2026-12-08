"""Train and validate the Stage C FIPER projection-only adaptation on ModelArts."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import statistics
import time

from tools.cloud_guard import require_cloud_workspace
from tools.continue_fiper_direct import (
    check_ema_update, continuation_parity, ema_snapshot, optimized_heads, read_run,
)
from tools.experiment import (
    OFFICIAL, batch_hash, create_output, environment, load_model, parameter_digest, read_json, write_json,
)
from tools.study_fiper_direct import (
    BACKEND, PLAN, VARIANTS, build_head, checked_data, device_snapshot, paired_diagnostics, paired_heads,
)


FORK_STEP = 8000
SUPERVISION_FORK_STEP = 9000
ORIGINAL_PROJECTION_SHA256 = "7fdb5519bb418750e4c5a4ee9f23de86926157077950f4dd8af8587009969bbd"
SUPERVISION_FORK_SHA256 = "daf69075d75c3c9334aec7dc9d279c8ca156500cedee4f7c2eec3de4af1ead79"
PROJECTION_RATE = 1e-5
SUPERVISION = {"teacher": "official_teacher_rgb_l1", "hr": "ground_truth_rgb_l1"}
VALID_IMAGES = ("0801", "0814", "0827", "0840", "0853", "0866", "0879", "0892")
KINDS = ("live", "ema")


def projection_input(teacher, lr):
    from mindspore import ops

    if teacher.detail_residual is not None or teacher.overlap_attention is not None:
        raise ValueError("Stage C requires the plain official DRCT-L feature path")
    shallow = teacher.conv_first((lr - ops.cast(teacher.mean, lr.dtype)) * teacher.img_range)
    deep = teacher.forward_features(shallow)
    return ops.stop_gradient(teacher.conv_after_body(deep) + shallow)


def new_projection(ms, official):
    import numpy as np
    from drct_ms.models.drct import conv2d

    projection = ms.nn.SequentialCell([conv2d(180, 64, 3, BACKEND), ms.nn.LeakyReLU(alpha=0.01)])
    if len(official.parameters_dict()) != 2 or len(projection.parameters_dict()) != 2:
        raise ValueError("Expected only the official projection weight and bias")
    for key in ("weight", "bias"):
        source, parameter = getattr(official[0], key), getattr(projection[0], key)
        if source.shape != parameter.shape or source.dtype != parameter.dtype:
            raise ValueError(f"Projection layout differs for {key}")
        value = source.asnumpy()
        parameter.set_data(ms.Tensor(value, ms.float32))
        if not np.array_equal(parameter.asnumpy(), value):
            raise AssertionError(f"Official projection copy differs for {key}")
    return projection


class ProjectionPair:
    """One student with the inherited head optimizer and a fresh projection optimizer."""

    def __init__(self, ms, head, projection, config):
        from drct_ms.training import Trainer

        self.ms = ms
        self.head = Trainer(head, config)
        self.projection = Trainer(projection, {**config, "learning_rate": PROJECTION_RATE})
        self.groups = {"head": self.head, "projection": self.projection}
        self.parameters = ms.ParameterTuple((*self.head.optimizer.parameters, *self.projection.optimizer.parameters))

        def loss_fn(x, target):
            return ms.ops.mean(ms.ops.abs(head(projection(x)) - target))

        self.grad_fn = ms.value_and_grad(loss_fn, grad_position=None, weights=self.parameters)

    def update(self, x, target, observe):
        import numpy as np

        ms = self.ms
        for trainer in self.groups.values():
            trainer.model.set_train(True)
        snapshots = {name: ema_snapshot(t) for name, t in self.groups.items()} if observe else {}
        loss, gradients = self.grad_fn(x, target)
        for parameter, grad in zip(self.parameters, gradients, strict=True):
            if grad.shape != parameter.shape or grad.dtype != ms.float32:
                raise AssertionError(f"Invalid gradient layout for {parameter.name}")
        if not bool(ms.ops.all(ms.ops.stack([ms.ops.all(ms.ops.isfinite(g)) for g in gradients])).asnumpy()):
            raise FloatingPointError("Nonfinite Stage C gradient")
        value = float(loss.asnumpy())
        if not math.isfinite(value):
            raise FloatingPointError("Nonfinite Stage C loss")
        split = len(self.head.optimizer.parameters)
        audits = {}
        for (name, trainer), group_grads in zip(self.groups.items(), (gradients[:split], gradients[split:]), strict=True):
            trainer.optimizer(group_grads)
            trainer.step += 1
            if int(trainer.optimizer.global_step.asnumpy().reshape(-1)[0]) != trainer.step:
                raise AssertionError(f"{name} Adam counter differs")
            decay = trainer.config["ema_decay"]
            weights = trainer.model.parameters_dict()
            for key, parameter in weights.items():
                ms.ops.assign(trainer.ema[key], trainer.ema[key] * decay + parameter * (1 - decay))
            if not bool(ms.ops.all(ms.ops.stack([ms.ops.all(ms.ops.isfinite(p)) for p in weights.values()])).asnumpy()):
                raise FloatingPointError(f"Nonfinite {name} update")
            if observe:
                audits[name] = check_ema_update(trainer, snapshots[name])
                gradients_by_param = {
                    id(p): float(np.max(np.abs(g.asnumpy())))
                    for p, g in zip(trainer.optimizer.parameters, group_grads, strict=True)
                }
                measurements = {}
                for key, parameter in weights.items():
                    delta = float(np.max(np.abs(parameter.asnumpy() - snapshots[name][key][0])))
                    if name == "projection" and delta <= 0:
                        raise AssertionError(f"The unfrozen projection did not update: {key}")
                    measurements[key] = {"gradient_max_abs": gradients_by_param[id(parameter)], "update_max_abs": delta}
                if name == "projection" and any(m["gradient_max_abs"] <= 0 for m in measurements.values()):
                    raise AssertionError("Expected nonzero gradients for both unfrozen tensors")
                audits[name]["parameters"] = measurements
        return {"loss_l1": value, "head_step": self.head.step, "projection_step": self.projection.step,
                "gradient_tensors": len(gradients), "audit": audits}


def context(args):
    from drct_ms.checkpoint import sha256

    plan = read_json(args.plan)
    parity, sources, execution = continuation_parity(args, plan)
    dataset, holdout = checked_data(args, plan)
    report = read_run(args.fork)
    if (report["completed_steps"] != FORK_STEP or report["phase"] != "teacher_warmup"
            or report["identity"]["source_sha256"] != sources or report["identity"]["plan_sha256"] != sha256(args.plan)
            or report["transfer"] != parity["transfer"] or report["training"] != plan["training"]
            or report["identity"]["dataset_manifest_sha256"] != dataset.manifest_sha256
            or report["identity"]["holdout_manifest_sha256"] != holdout
            or not {"source_sha256": execution, "prefetch_batches": 1,
                    "training_sampler": "integer_lr64_full_crop"} == report["execution"]):
        raise ValueError("Expected the audited frozen Stage A lineage at step 8000")
    for variant in VARIANTS:
        artifacts = report["artifacts"][variant]
        for kind in (*KINDS, "state"):
            expected = artifacts["state"]["checkpoint_sha256"] if kind == "state" else artifacts[f"{kind}_sha256"]
            if expected != sha256(args.fork / f"{variant}_{kind}.ckpt"):
                raise ValueError(f"Fork checkpoint differs for {variant}/{kind}")
    identity = {"fork": report["identity"], "fork_step": FORK_STEP, "fork_report_sha256": sha256(args.fork / "report.json"),
                "fork_checkpoints": {variant: report["artifacts"][variant]["state"]["checkpoint_sha256"] for variant in VARIANTS},
                "implementation_sha256": sha256(__file__), "projection_lr": PROJECTION_RATE,
                "supervision": SUPERVISION["teacher"]}
    parent = None
    if args.branch_from is not None:
        parent = read_run(args.branch_from)
        if (sha256(args.branch_from / "report.json") != SUPERVISION_FORK_SHA256
                or parent["identity"] != original_projection_identity(identity)
                or parent["completed_steps"] != SUPERVISION_FORK_STEP or parent["training"] != plan["training"]):
            raise ValueError("The supervision branches require the audited Stage C step 9000")
        identity = {**identity, "supervision": SUPERVISION[args.supervision], "branch_step": SUPERVISION_FORK_STEP,
                    "branch_report_sha256": SUPERVISION_FORK_SHA256,
                    "branch_checkpoints": {variant: {
                        group: saved["state"]["checkpoint_sha256"]
                        for group, saved in artifacts.items()}
                        for variant, artifacts in parent["artifacts"].items()}}
    elif args.supervision != "teacher":
        raise ValueError("Real HR supervision requires the audited adapted fork")
    ms, teacher, info = load_model(args.pretrained, "pynative", plan["training"]["seed"], BACKEND)
    if (info["kind"], info["checkpoint_sha256"], ms.__version__) != (
            "official_conversion", report["identity"]["base_sha256"], "2.7.2"):
        raise ValueError("Expected the audited original teacher and MindSpore 2.7.2")
    for parameter in teacher.get_parameters():
        parameter.requires_grad = False
    return ms, teacher, plan, dataset, report, identity, parent


def original_projection_identity(identity):
    # Existing projection checkpoints retain the source identity recorded when they were created.
    return {**identity, "implementation_sha256": ORIGINAL_PROJECTION_SHA256}


def restore_pair(args, variant, pair, fork, previous, previous_path):
    if previous is None:
        restored = pair.head.restore(args.fork / f"{variant}_state.ckpt", {**fork["identity"], "variant": variant})
        if (restored["completed_steps"], restored["state_tensors_exactly_restored"], pair.projection.step) != (FORK_STEP, 291, 0):
            raise AssertionError("The original head must resume and the new optimizer must start fresh")
        return {"head": restored}

    results = {}
    for name, trainer in pair.groups.items():
        metadata = {**previous["identity"], "variant": variant, "group": name}
        result = trainer.restore(previous_path / f"{variant}_{name}_state.ckpt", metadata)
        if result["checkpoint_sha256"] != previous["artifacts"][variant][name]["state"]["checkpoint_sha256"]:
            raise ValueError("Stage C parent checkpoint hash differs")
        results[name] = result
    expected = previous["completed_steps"]
    if (pair.head.step, pair.projection.step) != (expected, expected - FORK_STEP):
        raise ValueError("Stage C head/projection counter mismatch")
    return results


def compare_targets(ms, pairs, x, rgb, hr, supervision):
    import numpy as np

    teacher = rgb.asnumpy()
    if (hr.shape != teacher.shape or hr.dtype != np.float32 or not np.isfinite(hr).all()
            or np.min(hr) < 0 or np.max(hr) > 1 or np.array_equal(hr, teacher)):
        raise AssertionError("Expected distinct normalized real HR and teacher crops")
    targets = {"teacher": teacher, "hr": hr}
    digests = {name: hashlib.sha256(value.tobytes()).hexdigest() for name, value in targets.items()}
    audit = {"supervision": supervision, "shape": list(hr.shape), "dtype": str(hr.dtype),
             "target_sha256": digests[supervision], "candidate_sha256": digests, "heads": {}}
    for name, pair in pairs.items():
        for trainer in pair.groups.values():
            trainer.model.set_train(True)
        sr = pair.head.model(pair.projection.model(x)).asnumpy()
        audit["heads"][name] = {"prediction_sha256": hashlib.sha256(sr.tobytes()).hexdigest(),
                                "rgb_l1": {key: float(np.mean(np.abs(sr - value), dtype=np.float64))
                                           for key, value in targets.items()}}
    return audit


def diagnostic_models(ms, plan, teacher, variant, pair):
    for kind in KINDS:
        projection = new_projection(ms, teacher.conv_before_upsample)
        head = build_head(plan, variant, plan["capacity"]["train_chunk_rows"])
        for model, trainer in ((projection, pair.projection), (head, pair.head)):
            values = trainer.ema if kind == "ema" else trainer.model.parameters_dict()
            for key, parameter in model.parameters_dict().items():
                parameter.set_data(ms.Tensor(values[key].asnumpy(), ms.float32))
            model.set_train(False)
        yield kind, projection, head


def frozen_targets(ms, teacher, lr):
    x = projection_input(teacher, ms.Tensor(lr, ms.float32))
    features = teacher.conv_before_upsample(x)
    return x, teacher.rgb_from_features(features, ms.float32)


def zero_check(ms, teacher, x, target, lr, pairs, plan):
    import numpy as np

    original_rgb, original_features = teacher.forward_with_features(ms.Tensor(lr, ms.float32))
    if not np.array_equal(target.asnumpy(), original_rgb.asnumpy()):
        raise AssertionError("Split frozen teacher path changed official RGB")
    evidence = {}
    for name, pair in pairs.items():
        evidence[name] = {}
        for kind, projection, head in diagnostic_models(ms, plan, teacher, name, pair):
            features = projection(x)
            rgb = head(features).asnumpy()
            if not (np.array_equal(features.asnumpy(), original_features.asnumpy())
                    and np.array_equal(rgb, head(original_features).asnumpy())):
                raise AssertionError(f"Stage C zero-step output differs for {name}/{kind}")
            evidence[name][kind] = hashlib.sha256(rgb.tobytes()).hexdigest()
    return evidence


def save_pair(ms, output, variant, pair, identity, plan, teacher):
    import numpy as np
    from drct_ms.checkpoint import load_checkpoint_strict, sha256
    from drct_ms.training import Trainer

    result = {}
    for name, trainer in pair.groups.items():
        metadata = {**identity, "variant": variant, "group": name}
        path = output / f"{variant}_{name}_state.ckpt"
        record = {"state": trainer.save(path, metadata)}
        replay = (new_projection(ms, teacher.conv_before_upsample) if name == "projection"
                  else build_head(plan, variant, plan["capacity"]["train_chunk_rows"]))
        for kind, values in (("live", trainer.model.parameters_dict()), ("ema", trainer.ema)):
            weights_path = output / f"{variant}_{name}_{kind}.ckpt"
            temporary = weights_path.with_suffix(".part.ckpt")
            ms.save_checkpoint([{"name": k, "data": v} for k, v in values.items()], str(temporary))
            temporary.replace(weights_path)
            load_checkpoint_strict(replay, weights_path)
            if not all(np.array_equal(p.asnumpy(), values[k].asnumpy()) for k, p in replay.parameters_dict().items()):
                raise AssertionError(f"Stage C {name}/{kind} export readback differs")
            record[f"{kind}_sha256"] = sha256(weights_path)
        record["verified_restore"] = Trainer(replay, trainer.config).restore(path, metadata)
        result[name] = record
    return result


def train(args):
    import numpy as np
    from drct_ms.checkpoint import sha256

    ms, teacher, plan, dataset, fork, identity, parent = context(args)
    config = plan["training"]
    if args.resume is not None:
        previous = read_run(args.resume)
        previous_path = args.resume
        if args.branch_from is None and previous["identity"] == original_projection_identity(identity):
            identity = previous["identity"]
        elif previous["identity"] != identity:
            raise ValueError("Cannot resume a different Stage C experiment")
    else:
        previous, previous_path = parent, args.branch_from
    start = previous["completed_steps"] if previous else FORK_STEP
    if args.until_step <= start:
        raise ValueError("Specify a later checkpoint")
    heads = optimized_heads(paired_heads(ms, plan, plan["capacity"]["train_chunk_rows"]), plan)
    pairs = {name: ProjectionPair(ms, head, new_projection(ms, teacher.conv_before_upsample), config)
             for name, head in heads.items()}
    restored = {name: restore_pair(args, name, pair, fork, previous, previous_path) for name, pair in pairs.items()}
    fixed_lr, fixed_hr, fixed_samples = dataset.batch(0, config)
    fixed_x, target = frozen_targets(ms, teacher, fixed_lr)
    fixed_rgb = target.asnumpy()
    frozen_digest = parameter_digest(teacher)
    if frozen_digest != fork["frozen_teacher_sha256"] or fixed_samples != fork["fixed_samples"]:
        raise AssertionError("Frozen teacher or diagnostics crops differ from Stage A")
    zero = zero_check(ms, teacher, fixed_x, target, fixed_lr, pairs, plan) if previous is None else {}

    def diagnostics():
        return {
            name: {kind: paired_diagnostics(ms, head, projection(fixed_x).asnumpy(), fixed_rgb, fixed_hr)
                   for kind, projection, head in diagnostic_models(ms, plan, teacher, name, pair)}
            for name, pair in pairs.items()
        }

    before = diagnostics()
    for name, scores in before.items():
        for kind, score in scores.items():
            expected = (previous["diagnostics_after"][name][kind]["teacher_l1"] if previous else
                        fork["fixed_batch_ema_diagnostics" if kind == "ema" else "fixed_batch_diagnostics"][str(start)][name]["teacher_l1"])
            if abs(score["teacher_l1"] - expected) > 1e-7:
                raise AssertionError(f"Fixed-crop teacher L1 differs at restore for {name}/{kind}")
    output = create_output(args.output)
    ms.runtime.synchronize()
    ms.runtime.reset_peak_memory_stats()
    times = []
    began = time.perf_counter()
    with ThreadPoolExecutor(max_workers=1) as pool, (output / "train.jsonl").open("w", encoding="utf-8") as log:
        upcoming = pool.submit(dataset.batch, start, config)
        for step in range(start + 1, args.until_step + 1):
            started = time.perf_counter()
            lr, hr, samples = upcoming.result()
            if step < args.until_step:
                upcoming = pool.submit(dataset.batch, step, config)
            batch = config["batch_size"]
            if [item["global_sample"] for item in samples] != list(range((step - 1) * batch, step * batch)):
                raise AssertionError("Stage C crop stream is discontinuous")
            x, rgb = frozen_targets(ms, teacher, lr)
            observed = step in (start + 1, args.until_step)
            if step == start + 1 and previous is None:
                expected, _ = teacher.forward_with_features(ms.Tensor(lr, ms.float32))
                if not np.array_equal(rgb.asnumpy(), expected.asnumpy()):
                    raise AssertionError("First target differs from the official teacher")
            target_audit = (compare_targets(ms, pairs, x, rgb, hr, args.supervision)
                            if step == start + 1 and parent is not None else None)
            supervision = rgb if args.supervision == "teacher" else ms.Tensor(hr, ms.float32)
            updates = {name: pair.update(x, supervision, observed) for name, pair in pairs.items()}
            if target_audit is not None:
                for name, update in updates.items():
                    expected = target_audit["heads"][name]["rgb_l1"]
                    actual = update["loss_l1"]
                    alternate = expected["hr" if args.supervision == "teacher" else "teacher"]
                    if abs(actual - expected[args.supervision]) > 1e-6 or abs(actual - alternate) < 1e-5:
                        raise AssertionError(f"Selected first-batch supervision was not verified for {name}")
            ms.runtime.synchronize()
            times.append(time.perf_counter() - started)
            row = {"step": step, "samples": samples, "batch_sha256": batch_hash((lr, hr)), "paired_seconds": times[-1],
                   "teacher_sha256": hashlib.sha256(rgb.asnumpy().tobytes()).hexdigest() if step == start + 1 else None,
                   "target_audit": target_audit, "variants": updates}
            log.write(json.dumps(row, allow_nan=False) + "\n")
            log.flush()
            if observed or step % 32 == 0:
                print(f"step {step}  {times[-1]:.3f} seconds", flush=True)
    seconds = time.perf_counter() - began
    peaks = {"allocated": ms.runtime.max_memory_allocated(), "reserved": ms.runtime.max_memory_reserved()}
    if parameter_digest(teacher) != frozen_digest or not np.array_equal(frozen_targets(ms, teacher, fixed_lr)[1].asnumpy(), fixed_rgb):
        raise AssertionError("Frozen teacher changed during Stage C")
    artifacts = {name: save_pair(ms, output, name, pair, identity, plan, teacher) for name, pair in pairs.items()}
    projection_params = sum(p.size for p in pairs[VARIANTS[0]].projection.model.get_parameters())
    write_json(output / "report.json", {
        "identity": identity, "trainer_sha256": sha256(__file__), "completed_steps": args.until_step, "start_step": start,
        "environment": environment(ms, "pynative", BACKEND), "training": config, "frozen_teacher_sha256": frozen_digest,
        "training_wall_seconds": seconds, "warm_pair_p50_seconds": statistics.median(times[2:] or times),
        "training_peak_bytes": peaks, "projection_params": projection_params, "zero_step": zero,
        "resumed": restored, "diagnostics_before": before, "diagnostics_after": diagnostics(), "artifacts": artifacts,
    })


def evaluate(args):
    import numpy as np
    from drct_ms.checkpoint import load_checkpoint_strict, sha256
    from drct_ms.evaluation import input_from_bgr, metrics, reflect_pad_to_window, to_bgr_uint8, unpad_output
    from tools.fetch_set14 import png_header

    ms, teacher, plan, dataset, _, identity, _ = context(args)
    baseline = read_json(args.fork.parent / "evaluation/report.json")
    if (not baseline["complete"] or tuple(r["id"] for r in baseline["rows"]) != VALID_IMAGES
            or [p["id"] for p in dataset.valid_pairs] != list(VALID_IMAGES)):
        raise ValueError("Stage C evaluation must use the historical eight")
    original = {row["id"]: row for row in baseline["rows"]}
    models, checkpoints = {}, {}
    evaluation_identity = None
    for directory in args.checkpoints:
        report = read_run(directory)
        accepted = (identity, original_projection_identity(identity)) if args.branch_from is None else (identity,)
        if report["identity"] not in accepted or (evaluation_identity is not None and report["identity"] != evaluation_identity):
            raise ValueError("Evaluation checkpoint identity differs from the Stage C fork")
        evaluation_identity = report["identity"]
        for variant in VARIANTS:
            for kind in KINDS:
                label = f"{variant}_{kind}_{report['completed_steps']}"
                head = build_head(plan, variant, plan["capacity"]["eval_chunk_rows"])
                projection = new_projection(ms, teacher.conv_before_upsample)
                checkpoints[label] = {}
                for name, model in (("head", head), ("projection", projection)):
                    path = directory / f"{variant}_{name}_{kind}.ckpt"
                    digest = sha256(path)
                    if digest != report["artifacts"][variant][name][f"{kind}_sha256"]:
                        raise ValueError(f"Evaluation checkpoint hash differs for {path}")
                    load_checkpoint_strict(model, path)
                    model.set_train(False)
                    checkpoints[label][name] = digest
                models[label] = (projection, head)
    output = create_output(args.output)
    rows, timings = [], []
    ms.runtime.reset_peak_memory_stats()
    began = time.perf_counter()
    def padded_area(pair):
        dims = png_header(dataset.paths[pair["id"]][0])
        return ((dims["height"] + 15) // 16) * ((dims["width"] + 15) // 16)

    for pair in sorted(dataset.valid_pairs, key=padded_area, reverse=True):
        key = pair["id"]
        if args.image and key != args.image:
            continue
        lr, hr, trim = dataset.read_pair(key)
        padded, layout = reflect_pad_to_window(input_from_bgr(lr), 16)
        started = time.perf_counter()
        x, rgb = frozen_targets(ms, teacher, padded)
        target = unpad_output(rgb.asnumpy(), layout)
        bgr = to_bgr_uint8(target)
        official = {**metrics(bgr, hr), "prediction_sha256": hashlib.sha256(bgr.tobytes()).hexdigest()}
        row = {"id": key, **trim, "lr_shape": list(lr.shape[:2]), "lr_sha256": pair["lr"]["sha256"],
               "hr_sha256": pair["hr"]["sha256"], "official": official}
        if any(original[key][name] != row[name] for name in ("lr_shape", "lr_sha256", "hr_sha256")) or any(
                original[key]["official"][name] != value for name, value in official.items()):
            raise AssertionError(f"Historical official result differs on {key}")
        for label, (projection, head) in models.items():
            begin_student = time.perf_counter()
            sr = unpad_output(head(projection(x)).asnumpy(), layout)
            elapsed = time.perf_counter() - begin_student
            if sr.shape != target.shape or not np.isfinite(sr).all():
                raise AssertionError(f"Invalid student output {key}/{label}")
            delta = sr - target
            mse = float(np.mean(delta * delta, dtype=np.float64))
            row[label] = {**metrics(to_bgr_uint8(sr), hr), "teacher_l1": float(np.mean(np.abs(delta), dtype=np.float64)),
                          "teacher_mse": mse, "teacher_rgb_psnr": -10 * math.log10(mse), "head_seconds": elapsed}
        rows.append(row)
        timings.append(time.perf_counter() - started)
        print(f"evaluated {key}  {timings[-1]:.3f} seconds", flush=True)
        write_json(output / "partial.json", {"rows": rows})
    write_json(output / "report.json", {
        "complete": True, "identity": evaluation_identity, "evaluator_sha256": sha256(__file__),
        "protocol": baseline["protocol"], "teacher_protocol": baseline["teacher_protocol"],
        "environment": environment(ms, "pynative", BACKEND), "official_exact": True, "rows": sorted(rows, key=lambda r: r["id"]),
        "checkpoints": checkpoints, "wall_seconds": time.perf_counter() - began, "image_seconds": timings,
        "peak_bytes": {"allocated": ms.runtime.max_memory_allocated(), "reserved": ms.runtime.max_memory_reserved()},
        "device_after": device_snapshot(),
    })


def main():
    require_cloud_workspace()
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    for name, action in (("train", train), ("evaluate", evaluate)):
        command = commands.add_parser(name)
        command.add_argument("--plan", type=Path, default=PLAN)
        command.add_argument("--pretrained", type=Path, default=OFFICIAL)
        for flag in ("dataset", "holdout-manifest", "parity-report", "output", "fork"):
            command.add_argument(f"--{flag}", type=Path, required=True)
        command.add_argument("--branch-from", type=Path, help="Audited Stage C step 9000 checkpoint directory")
        command.add_argument("--supervision", choices=tuple(SUPERVISION), default="teacher")
        if name == "train":
            command.add_argument("--resume", type=Path)
            command.add_argument("--until-step", type=int, required=True)
        else:
            command.add_argument("--checkpoints", type=Path, nargs="+", required=True)
            command.add_argument("--image", choices=VALID_IMAGES)
        command.set_defaults(action=action)
    args = parser.parse_args()
    args.action(args)


if __name__ == "__main__":
    main()
