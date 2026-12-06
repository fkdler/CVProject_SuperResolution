"""Stage A capacity and full-image feasibility of DRCT-L-F-Small on ModelArts."""

import argparse
import json
from pathlib import Path
import statistics
import subprocess
import time

from tools.cloud_guard import ROOT, require_cloud_workspace
from tools.experiment import (NETWORK, OFFICIAL, WORK, batch_hash, checkpoint_info, create_output, div2k_dataset,
                              environment, load_model, parameter_digest, read_json, source_hashes, write_json)
from tools.study_fiper import EXPECTED_MANIFEST


PLAN = ROOT / "configs/stage5_23_fiper_direct.json"
BACKEND = "matmul_chunked"
VARIANTS = ("concat", "factorized")
HOLDOUT_MANIFEST = "855cd59b5bd193b8e2299dd2d58883e79578f2f483e0cb33f66ef03112a85497"
REMOVED_NAMES = {
    f"{layer}.{suffix}" for layer in ("upsample.0", "upsample.2", "conv_last") for suffix in ("weight", "bias")
}


def source_identity():
    from drct_ms.evaluation import file_sha256

    files = ("tools/study_fiper_direct.py", "tools/verify_fiper_direct.py",
             "tools/reference_loader.py", "reference/manifest.json")
    return {**source_hashes(), **{path: file_sha256(ROOT / path) for path in files}}


def build_head(plan, variant, rows):
    from drct_ms.models.fiper_reconstruction import FIPERDirectHead

    return FIPERDirectHead(variant, **plan["architecture"], chunk_rows=rows)


def load_backbones(path, seed, *, with_teacher=True):
    import numpy as np
    from drct_ms.models.drct import DRCT

    if with_teacher:
        ms, teacher, info = load_model(path, "pynative", seed, BACKEND)
        original = teacher.parameters_dict()
    else:
        from drct_ms.runtime import configure_ascend

        info = checkpoint_info(path, read_json(NETWORK)["network_g"])
        ms = configure_ascend("pynative", seed)
        teacher = None
        original = ms.load_checkpoint(str(path))
    if info["kind"] != "official_conversion":
        raise ValueError("E0 and both replacement models must start from official DRCT-L EMA")
    backbone = DRCT(**info["config"], conv_backend=BACKEND, reconstruct_rgb=False)
    target = backbone.parameters_dict()
    if len(original) != 916 or original.keys() - target.keys() != REMOVED_NAMES or target.keys() - original.keys():
        raise ValueError("The only dropped official tensors must belong to the two upsamplers and RGB convolution")
    for name, parameter in target.items():
        official = original[name]
        if parameter.shape != official.shape or parameter.dtype != official.dtype:
            raise ValueError(f"Incompatible transfer tensor: {name}")
        parameter.set_data(ms.Tensor(official.asnumpy(), ms.float32))
        if not np.array_equal(parameter.asnumpy(), official.asnumpy()):
            raise AssertionError(f"Transfer differs for {name}")
    backbone.set_train(False)
    for parameter in target.values():
        parameter.requires_grad = False
    if teacher is not None:
        for parameter in original.values():
            parameter.requires_grad = False
    audit = {"base_sha256": info["checkpoint_sha256"], "inherited_tensor_count": len(target),
             "inherited_elements": sum(p.size for p in target.values()),
             "dropped": {name: list(original[name].shape) for name in sorted(REMOVED_NAMES)},
             "inherited_sha256": parameter_digest(backbone)}
    return ms, teacher, backbone, audit


def paired_heads(ms, plan, rows):
    import numpy as np

    np.random.seed(plan["training"]["seed"])
    product = build_head(plan, "factorized", rows)
    concat = build_head(plan, "concat", rows)
    target, source = concat.parameters_dict(), product.parameters_dict()
    if target.keys() != source.keys():
        raise AssertionError("Both variants must have the same parameter names")
    differences = []
    for name, parameter in target.items():
        initial = source[name].asnumpy()
        if parameter.shape == source[name].shape:
            parameter.set_data(ms.Tensor(initial, ms.float32))
            continue
        differences.append(name)
        if name != "project.weight" or target[name].shape[1] <= initial.shape[1]:
            raise AssertionError(f"Unexpected initialization difference: {name}")
        weights = parameter.asnumpy().copy()
        weights[:, :initial.shape[1]] = initial
        parameter.set_data(ms.Tensor(weights, ms.float32))
    if differences != ["project.weight"]:
        raise AssertionError("Only the input width of the fusion projection may differ")
    return {"concat": concat, "factorized": product}


def model_size(backbone, head):
    combine = list(head.parameters_dict().values())
    inherited = list(backbone.parameters_dict().values())
    return {"total_tensors": len(combine) + len(inherited), "total_elements": sum(p.size for p in inherited + combine),
            "new_tensor_names": sorted(head.parameters_dict()), "new_elements": sum(p.size for p in combine),
            "trainable_elements": sum(p.size for p in inherited + combine if p.requires_grad),
            "head_dense_macs_lr64": head.dense_macs(64, 64), "fusion_channels": head.fused_channels,
            "coefficient_channels": head.coefficient_channels}


def checked_data(args, plan):
    from drct_ms.evaluation import file_sha256

    dataset = div2k_dataset(args.dataset, plan)
    holdout_sha = file_sha256(args.holdout_manifest)
    if dataset.manifest_sha256 != EXPECTED_MANIFEST:
        raise ValueError("Use the audited full DIV2K 800/8 split")
    if holdout_sha != HOLDOUT_MANIFEST:
        raise ValueError("The 24 reserved validation pairs must remain tied to their frozen manifest")
    return dataset, holdout_sha


def device_snapshot():
    completed = subprocess.run(["npu-smi", "info"], text=True, capture_output=True, timeout=20, check=True)
    return completed.stdout


def fusion_memory_estimate(plan, variant, h, w):
    spec = plan["architecture"]
    periods = 4 * spec["basis_channels"] * len(spec["frequencies"])
    channels = 2 * spec["basis_channels"] + periods * (2 if variant == "concat" else 1)
    rows = min(plan["capacity"]["eval_chunk_rows"] + 2, 4 * h) if plan["capacity"]["eval_chunk_rows"] else 4 * h
    return {"fusion_shape_if_materialized": [1, channels, 4 * h, 4 * w],
            "fusion_fp32_full_bytes": channels * 16 * h * w * 4,
            "fusion_fp32_one_strip_bytes": channels * rows * 4 * w * 4}


def profile(args):
    import hashlib
    import numpy as np
    from drct_ms.evaluation import input_from_bgr, metrics, reflect_pad_to_window, to_bgr_uint8, unpad_output
    from drct_ms.models.fiper_reconstruction import DRCTWithFIPERHead

    plan = read_json(args.plan)
    parity = require_parity(args, plan)
    dataset, holdout_sha = checked_data(args, plan)
    seed = plan["training"]["seed"]
    if args.variant == "official":
        ms, model, info = load_model(args.pretrained, "pynative", seed, BACKEND)
        transfer, head = parity["transfer"], None
        if info["kind"] != "official_conversion" or info["checkpoint_sha256"] != transfer["base_sha256"]:
            raise ValueError("Official evaluation checkpoint differs from the verified starting point")
        size = {"total_tensors": len(model.parameters_dict()), "total_elements": sum(p.size for p in model.get_parameters()),
                "trainable_elements": 0}
    else:
        ms, _, backbone, transfer = load_backbones(args.pretrained, seed, with_teacher=False)
        if transfer != parity["transfer"]:
            raise ValueError("Profile checkpoint differs from the verified transfer")
        head = paired_heads(ms, plan, plan["capacity"]["eval_chunk_rows"])[args.variant]
        size = model_size(backbone, head)
        model = DRCTWithFIPERHead(backbone, head)
    model.set_train(False)
    image = plan["capacity"]["full_image_id"]
    lr, hr, _ = dataset.read_pair(image)
    rng = np.random.default_rng(0)
    inputs = {image: input_from_bgr(lr)}
    if head is not None:
        inputs = {image: inputs[image], **{f"lr{h}x{w}": rng.random((1, 3, h, w), dtype=np.float32)
                                         for h, w in ((64, 64), (127, 191), (255, 255))}}
    output = create_output(args.output)
    report = {"variant": args.variant, "size": size, "transfer": transfer, "input_hashes": {},
              "dataset_manifest_sha256": dataset.manifest_sha256, "holdout_manifest_sha256": holdout_sha,
              "environment": environment(ms, "pynative", BACKEND), "cases": {}}
    for name, value in inputs.items():
        padded, layout = reflect_pad_to_window(value, 16)
        tensor = ms.Tensor(padded, ms.float32)
        snapshots = {"before": device_snapshot()}
        ms.runtime.synchronize()
        ms.runtime.reset_peak_memory_stats()
        times = []
        for _ in range(2):
            started = time.perf_counter()
            prediction = model(tensor).asnumpy()
            times.append(time.perf_counter() - started)
        case = {"padded_lr": list(padded.shape), "first_seconds": times[0], "second_seconds": times[1],
                "peak_allocated_bytes": ms.runtime.max_memory_allocated(), "peak_reserved_bytes": ms.runtime.max_memory_reserved()}
        result = unpad_output(prediction, layout)
        if result.shape[2:] != tuple(4 * x for x in value.shape[2:]) or not np.isfinite(result).all():
            raise AssertionError(f"Invalid whole-image result for {name}")
        if name == image:
            case["initial_hr_metrics"] = metrics(to_bgr_uint8(result), hr)
        if head is not None:
            case.update(fusion_memory_estimate(plan, args.variant, *padded.shape[2:]))
        snapshots["after"] = device_snapshot()
        (output / f"{name}-npu.json").write_text(json.dumps(snapshots, indent=2), encoding="utf-8")
        report["input_hashes"][name] = hashlib.sha256(padded.tobytes()).hexdigest()
        report["cases"][name] = case
        write_json(output / "report.json", report)


def require_parity(args, plan):
    from drct_ms.evaluation import file_sha256

    report = read_json(args.parity_report)
    if (report["passed"] is not True or report["plan_sha256"] != file_sha256(args.plan)
            or report["source_sha256"] != source_identity() or report["architecture"] != plan["architecture"]):
        raise ValueError("Run the PyTorch and MindSpore parity check for these sources and configuration first")
    return report


def paired_diagnostics(ms, head, features, teacher, hr):
    import numpy as np
    from drct_ms.evaluation import metrics, to_bgr_uint8

    predicted = head(ms.Tensor(features, ms.float32)).asnumpy()
    error = predicted - teacher
    mse = float(np.mean(error.astype(np.float64)**2))
    hr_metrics = [metrics(to_bgr_uint8(p[None]), to_bgr_uint8(y[None])) for p, y in zip(predicted, hr, strict=True)]
    coefficient_features, bases = head.fields(ms.Tensor(features[:1], ms.float32))
    return {"teacher_l1": float(np.abs(error).mean()), "teacher_mse": mse,
            "teacher_rgb_psnr": float(-10 * np.log10(mse)) if mse else None,
            "hr_y_psnr": statistics.mean(m["psnr"] for m in hr_metrics),
            "hr_y_ssim": statistics.mean(m["ssim"] for m in hr_metrics),
            "branch_rms": {key: float(np.sqrt(np.mean(value.asnumpy()**2))) for key, value in
                           zip(("coefficient_features", "basis_full", "basis_half"), (coefficient_features, *bases), strict=True)}}


def pilot(args):
    import numpy as np
    from drct_ms.checkpoint import load_checkpoint_strict, sha256
    from drct_ms.training import Trainer

    plan = read_json(args.plan)
    parity = require_parity(args, plan)
    dataset, holdout_sha = checked_data(args, plan)
    config = {**plan["training"], "batch_size": args.batch_size or plan["training"]["batch_size"]}
    steps = plan["capacity"]["steps"]
    ms, teacher, backbone, audit = load_backbones(args.pretrained, config["seed"])
    if audit != parity["transfer"]:
        raise ValueError("Pilot checkpoint differs from the verified transfer")
    heads = paired_heads(ms, plan, plan["capacity"]["train_chunk_rows"])
    sizes = {name: model_size(backbone, head) for name, head in heads.items()}
    trainers = {name: Trainer(head, config) for name, head in heads.items()}
    identity = {"phase": "teacher_pilot", "plan_sha256": sha256(args.plan), "source_sha256": source_identity(),
                "base_sha256": audit["base_sha256"], "dataset_manifest_sha256": dataset.manifest_sha256,
                "holdout_manifest_sha256": holdout_sha, "fixed_batch": args.fixed_batch,
                "initial_sha256": {name: parameter_digest(head) for name, head in heads.items()}}
    output = create_output(args.output)
    teacher_digest = parameter_digest(teacher)
    first_lr, first_hr, first_samples = dataset.batch(0, config)

    def teacher_pair(lr):
        prediction, feature = teacher.forward_with_features(ms.Tensor(lr, ms.float32))
        return feature.asnumpy(), prediction.asnumpy()

    started = time.perf_counter()
    fixed_features, fixed_teacher = teacher_pair(first_lr)
    first_teacher_seconds = time.perf_counter() - started
    if not np.array_equal(backbone(ms.Tensor(first_lr, ms.float32)).asnumpy(), fixed_features):
        raise AssertionError("The partial backbone must reproduce the official LR features")
    del backbone
    resumed = {}
    if args.resume:
        if args.resume.is_file():
            raise ValueError("--resume must name the directory with both latest state checkpoints")
        resumed = {name: t.restore(args.resume / f"{name}_state.ckpt", {**identity, "variant": name})
                   for name, t in trainers.items()}
    start = trainers["concat"].step
    if start != trainers["factorized"].step or not 0 <= start < steps:
        raise ValueError("Resume both variants at the same step within the pilot")
    until = args.until_step if args.until_step is not None else steps
    if not start < until <= steps:
        raise ValueError("Pilot stop must be after resume and within the configured step count")

    def diagnostics():
        return {name: paired_diagnostics(ms, head, fixed_features, fixed_teacher, first_hr) for name, head in heads.items()}

    probes = {start: diagnostics()}
    times = []
    ms.runtime.synchronize()
    ms.runtime.reset_peak_memory_stats()
    training_started = time.perf_counter()
    with (output / "train.jsonl").open("w", encoding="utf-8") as log:
        for index in range(start, until):
            started = time.perf_counter()
            if args.fixed_batch or index == 0:
                lr, hr, samples = first_lr, first_hr, first_samples
                features, target = fixed_features, fixed_teacher
            else:
                lr, hr, samples = dataset.batch(index, config)
                features, target = teacher_pair(lr)
            variants = {name: trainer.update(features, target, measure_parameters=(index == start))
                        for name, trainer in trainers.items()}
            if index == start:
                branches = ("basis_embed.", "basis_full.", "basis_half.", "fold_projection.", "coef_up1.",
                            "coef_up2.", "to_coefficients.", "project.", "to_rgb.")
                for name, update in variants.items():
                    for branch in branches:
                        if not any(p.startswith(branch) and m["gradient_max_abs"] > 0 and m["update_max_abs"] > 0
                                   for p, m in update["parameter_measurements"].items()):
                            raise AssertionError(f"No active gradient and update for {name}/{branch}")
            times.append(time.perf_counter() - started)
            row = {"step": index + 1, "samples": samples, "batch_sha256": batch_hash((lr, hr)),
                   "paired_seconds": times[-1], "variants": variants}
            log.write(json.dumps(row, allow_nan=False) + "\n")
            log.flush()
            if index == start or (index + 1) % 8 == 0:
                print(f"step={index + 1} seconds={times[-1]:.3f}", flush=True)
            if index + 1 in (2, 8, 16, until):
                probes[index + 1] = diagnostics()
    training_seconds = time.perf_counter() - training_started
    allocated, reserved = ms.runtime.max_memory_allocated(), ms.runtime.max_memory_reserved()
    save_started = time.perf_counter()
    artifacts = {}
    for name, trainer in trainers.items():
        saved_identity = {**identity, "variant": name}
        state = trainer.save(output / f"{name}_state.ckpt", saved_identity)
        artifacts[name] = {"state": state}
        for kind, tensors in (("live", trainer.model.parameters_dict()), ("ema", trainer.ema)):
            path = output / f"{name}_{kind}.ckpt"
            temp = path.with_suffix(".part.ckpt")
            ms.save_checkpoint([{"name": k, "data": v} for k, v in tensors.items()], str(temp))
            temp.replace(path)
            replay = build_head(plan, name, plan["capacity"]["train_chunk_rows"])
            load_checkpoint_strict(replay, path)
            if any(not np.array_equal(value.asnumpy(), tensors[k].asnumpy())
                   for k, value in replay.parameters_dict().items()):
                raise AssertionError(f"Checkpoint readback differs for {name}/{kind}")
            artifacts[name][f"{kind}_sha256"] = sha256(path)
        replay_trainer = Trainer(replay, config)
        artifacts[name]["verified_restore"] = replay_trainer.restore(output / f"{name}_state.ckpt", saved_identity)
    if parameter_digest(teacher) != teacher_digest:
        raise AssertionError("A frozen checkpoint changed during the pilot")
    report = {"identity": identity, "transfer": audit, "model_sizes": sizes, "training": config,
              "environment": environment(ms, "pynative", BACKEND), "start_step": start, "completed_steps": until,
              "resumed": resumed, "artifacts": artifacts, "fixed_batch_diagnostics": probes, "first_seconds": times[0],
              "warm_pair_p50_seconds": statistics.median(times[2:]) if len(times) > 2 else None,
              "first_teacher_seconds": first_teacher_seconds, "training_wall_seconds": training_seconds,
              "save_and_readback_seconds": time.perf_counter() - save_started,
              "training_peak_allocated_bytes": allocated, "training_peak_reserved_bytes": reserved}
    (output / "after-npu.log").write_text(device_snapshot(), encoding="utf-8")
    write_json(output / "report.json", report)


def audit(args):
    run = args.run.resolve()
    if not run.is_relative_to(WORK) or run == WORK:
        raise ValueError("Use ModelArts work-volume reports")
    plan = read_json(args.plan)
    args.parity_report = run / "parity/parity.json"
    require_parity(args, plan)
    first, last = (read_json(run / f"{step}/report.json") for step in ("step0002", "step0032"))
    profiles = {name: read_json(run / name / "report.json") for name in ("official", *VARIANTS)}
    identity = last["identity"]
    if (first["identity"] != identity or first["completed_steps"] != 2 or last["start_step"] != 2
            or last["completed_steps"] != plan["capacity"]["steps"]
            or any(r["transfer"] != last["transfer"] or r["dataset_manifest_sha256"] != EXPECTED_MANIFEST
                   or r["holdout_manifest_sha256"] != HOLDOUT_MANIFEST for r in profiles.values())):
        raise AssertionError("Mismatched training and inference identities")
    for name in VARIANTS:
        if last["resumed"][name]["checkpoint_sha256"] != first["artifacts"][name]["state"]["checkpoint_sha256"]:
            raise AssertionError(f"Resume lineage differs for {name}")
        if profiles[name]["size"] != last["model_sizes"][name]:
            raise AssertionError(f"Train/profile model size differs for {name}")
    steps = []
    for segment in ("step0002", "step0032"):
        with (run / segment / "train.jsonl").open(encoding="utf-8") as stream:
            steps.extend(json.loads(line) for line in stream)
    count = plan["capacity"]["steps"] * last["training"]["batch_size"]
    if (identity["fixed_batch"] or [row["step"] for row in steps] != list(range(1, plan["capacity"]["steps"] + 1))
            or [sample["global_sample"] for row in steps for sample in row["samples"]] != list(range(count))
            or any(set(row["variants"]) != set(VARIANTS)
                   or not all(m["all_gradients_finite"] for m in row["variants"].values()) for row in steps)):
        raise AssertionError("Capacity steps or shared sample sequence differ")
    real = plan["capacity"]["full_image_id"]
    if len({r["input_hashes"][real] for r in profiles.values()}) != 1:
        raise AssertionError("Whole-image input differs between variants")
    write_json(run / "acceptance.json", {"engineering_passed": True, "paired_batches": len(steps), "paired_crops": count,
                                         "transfer": last["transfer"], "model_sizes": last["model_sizes"],
                                         "initial_real_image_metrics": {k: r["cases"][real]["initial_hr_metrics"]
                                                                        for k, r in profiles.items()},
                                         "stage_a_pilot_warm_pair_p50_seconds": last["warm_pair_p50_seconds"]})


def main():
    require_cloud_workspace()
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    for name, action in (("profile", profile), ("pilot", pilot)):
        cmd = commands.add_parser(name)
        cmd.add_argument("--plan", default=PLAN, type=Path)
        cmd.add_argument("--pretrained", default=OFFICIAL, type=Path)
        cmd.add_argument("--dataset", required=True, type=Path)
        cmd.add_argument("--holdout-manifest", required=True, type=Path)
        cmd.add_argument("--parity-report", required=True, type=Path)
        cmd.add_argument("--output", required=True, type=Path)
        cmd.set_defaults(action=action)
        if name == "profile":
            cmd.add_argument("--variant", choices=("official", *VARIANTS), required=True)
        else:
            cmd.add_argument("--fixed-batch", action="store_true")
            cmd.add_argument("--batch-size", type=int, choices=(1, 2, 4))
            cmd.add_argument("--until-step", type=int)
            cmd.add_argument("--resume", type=Path)
    summary = commands.add_parser("audit")
    summary.add_argument("--plan", type=Path, default=PLAN)
    summary.add_argument("--run", required=True, type=Path)
    summary.set_defaults(action=audit)
    args = parser.parse_args()
    args.action(args)


if __name__ == "__main__":
    main()
