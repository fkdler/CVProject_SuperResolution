"""Freeze DIV2K holdout data, verify FIPER geometry and train the paired heads on Ascend."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import statistics
import time

from tools.cloud_guard import ROOT, require_cloud_workspace
from tools.experiment import (OFFICIAL, WORK, batch_hash, create_output, div2k_dataset, environment,
                              load_model, parameter_digest, read_json, source_hashes, write_json)


PLAN = ROOT / "configs/stage5_23_fiper.json"
BACKEND = "matmul_chunked"
EXPECTED_MANIFEST = "d1992c960188f3ee0f9d6552438d1b8a51b9be6b26c22047c96cdee5f9c04642"


def holdout_ids(plan):
    selection = read_json(ROOT / plan["dataset_selection"])
    settings = plan["holdout"]
    available = set(range(801, 901)) - set(selection["valid"])
    ordered = sorted(available, key=lambda i: hashlib.sha256(f"{settings['seed']}:{i:04d}".encode()).digest())
    return sorted(ordered[:settings["count"]])


def read_holdout(directory, plan):
    from tools.fetch_div2k_smoke import BASE

    directory = directory.resolve()
    if not directory.is_relative_to(WORK) or directory == WORK:
        raise ValueError("Keep the holdout under the persistent work volume")
    path = directory / "manifest.json"
    report = read_json(path)
    expected = [f"{i:04d}" for i in holdout_ids(plan)]
    if (report["source"] != BASE or report["scale"] != 4 or report["selection"] != plan["holdout"]
            or [pair["id"] for pair in report["pairs"]] != expected):
        raise ValueError("Holdout selection or provenance differs from the plan")
    for pair in report["pairs"]:
        for role in ("lr", "hr"):
            record = pair[role]
            file = (directory / record["file"]).resolve()
            if not file.is_relative_to(directory) or hashlib.sha256(file.read_bytes()).hexdigest() != record["sha256"]:
                raise ValueError(f"Holdout hash mismatch for {pair['id']} {role}")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze_holdout(args):
    from tools.fetch_div2k_smoke import BASE, fetch_role

    directory = args.output.resolve()
    if not directory.is_relative_to(WORK) or directory == WORK:
        raise ValueError("Keep the holdout under the persistent work volume")
    plan = read_json(args.plan)
    path = directory / "manifest.json"
    if not path.exists():
        ids = holdout_ids(plan)
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = {role: pool.submit(fetch_role, directory, "valid", ids, role) for role in ("lr", "hr")}
            roles = {role: job.result() for role, job in futures.items()}
        pairs = [{"id": f"{i:04d}", **{role: result[1][i] for role, result in roles.items()}} for i in ids]
        write_json(path, {"source": BASE, "scale": 4, "selection": plan["holdout"], "pairs": pairs,
                          "excluded_validation_ids": read_json(ROOT / plan["dataset_selection"])["valid"],
                          "archives": [result[0] for result in roles.values()]})
    print(json.dumps({"holdout_manifest_sha256": read_holdout(directory, plan)}))


def paired_models(args, plan):
    import numpy as np
    from drct_ms.models.feature_adapter import build_feature_adapter

    config = plan["training"]
    if (plan["variants"] != ["concat", "factorized"] or plan["feature_adapter"]["kind"] != "fiper"
            or config["mode"] != "pynative"):
        raise ValueError("Use the FIPER pair and PYNATIVE mode")
    ms, backbone, info = load_model(args.pretrained, config["mode"], config["seed"], BACKEND)
    if info["kind"] != "official_conversion" or len(backbone.parameters_dict()) != 916:
        raise ValueError("Use the complete audited DRCT-L X4 EMA")
    for parameter in backbone.get_parameters():
        parameter.requires_grad = False
    np.random.seed(config["seed"])
    models = {name: build_feature_adapter(plan["feature_adapter"], name, backbone) for name in plan["variants"]}
    left, right = (model.parameters_dict() for model in models.values())
    if {k: p.shape for k, p in left.items()} != {k: p.shape for k, p in right.items()}:
        raise AssertionError("Head parameter specifications differ")
    for key, parameter in left.items():
        right[key].set_data(ms.Tensor(parameter.asnumpy(), ms.float32))
    if len({parameter_digest(model) for model in models.values()}) != 1:
        raise AssertionError("The heads must start with identical tensors")
    return ms, backbone, info, models


def verify_geometry(ms, head):
    import numpy as np
    from drct_ms.models.fiper import expand_half_grid, half_grid

    grid = np.arange(30, dtype=np.float32).reshape(2, 1, 3, 5)
    padded = np.pad(grid, ((0, 0), (0, 0), (0, 1), (0, 1)), mode="edge")
    expected_half = sum(padded[:, :, y::2, x::2] for y in range(2) for x in range(2)) / 4
    half = half_grid(ms.Tensor(grid, ms.float32))
    expanded = expand_half_grid(half, 3, 5).asnumpy()
    phases = np.arange(2 * 48 * 2 * 3, dtype=np.float32).reshape(2, 48, 2, 3)
    expected_hr = np.empty((2, 3, 8, 12), dtype=np.float32)
    for y in range(4):
        for x in range(4):
            expected_hr[:, :, y::4, x::4] = phases[:, y * 4 + x::16]
    return {
        "half_grid_average": bool(np.array_equal(half.asnumpy(), expected_half)),
        "half_grid_expansion": bool(np.array_equal(expanded, np.repeat(np.repeat(expected_half, 2, 2), 2, 3)[:, :, :3, :5])),
        "pixelshuffle_rgb_phases": bool(np.array_equal(head.shuffle(ms.Tensor(phases, ms.float32)).asnumpy(), expected_hr)),
    }


def verify(args):
    import numpy as np
    from drct_ms.evaluation import input_from_bgr, reflect_pad_to_window, unpad_output
    from drct_ms.models.feature_adapter import DRCTWithFeatureAdapter

    plan = read_json(args.plan)
    ms, backbone, info, heads = paired_models(args, plan)
    dataset = div2k_dataset(args.dataset, plan)
    controls = verify_geometry(ms, heads["concat"])
    if not all(controls.values()):
        raise AssertionError(f"FIPER geometry mismatch: {controls}")
    models = {"official": backbone, **{k: DRCTWithFeatureAdapter(backbone, h) for k, h in heads.items()}}
    for model in models.values():
        model.set_train(False)
    lr, _, _ = dataset.read_pair("0879")
    inputs = {"synthetic": np.random.default_rng(0).random((1, 3, 29, 41), dtype=np.float32),
              "0879": input_from_bgr(lr)}
    output = create_output(args.output)
    results = {}
    for name, data in inputs.items():
        padded, layout = reflect_pad_to_window(data, info["config"]["window_size"])
        results[name] = rows = {}
        reference = None
        for variant, model in models.items():
            ms.runtime.synchronize()
            ms.runtime.reset_peak_memory_stats()
            started = time.perf_counter()
            sr = model(ms.Tensor(padded, ms.float32)).asnumpy()
            elapsed = time.perf_counter() - started
            valid = unpad_output(sr, layout)
            expected_shape = (padded.shape[0], 3, 4 * padded.shape[2], 4 * padded.shape[3])
            if sr.shape != expected_shape or valid.shape[2:] != (4 * data.shape[2], 4 * data.shape[3]):
                raise AssertionError("Unexpected FIPER output geometry")
            digest = hashlib.sha256(sr.tobytes()).hexdigest()
            if reference is None:
                reference = digest
            if digest != reference or not np.isfinite(sr).all():
                raise AssertionError(f"Step-zero output mismatch for {name}/{variant}")
            rows[variant] = {"output_sha256": digest, "cropped_sha256": hashlib.sha256(valid.tobytes()).hexdigest(),
                             "padded_hr_shape": list(sr.shape), "hr_shape": list(valid.shape),
                             "inference_seconds": elapsed, "peak_allocated_bytes": ms.runtime.max_memory_allocated(),
                             "peak_reserved_bytes": ms.runtime.max_memory_reserved()}
    write_json(output / "report.json", {"geometry": controls, "bitwise_parity": results,
                                        "official_sha256": info["checkpoint_sha256"],
                                        "dataset_manifest_sha256": dataset.manifest_sha256,
                                        "environment": environment(ms, "pynative", BACKEND),
                                        "parameter_elements": {k: sum(p.size for p in h.get_parameters())
                                                               for k, h in heads.items()},
                                        "shared_initialization_sha256": parameter_digest(heads["concat"])})


def check_gradient_routing(step, variants):
    for name, row in variants.items():
        measurements = row["parameter_measurements"]
        for branch in ("to_pixels", "basis_full", "basis_half", "coefficient_full", "coefficient_half"):
            active = branch == "to_pixels" or step == 2
            weight = measurements[f"{branch}.weight"]
            if active != (weight["gradient_max_abs"] > 0 and weight["update_max_abs"] > 0):
                raise AssertionError(f"Unexpected gradient or update for {name}/{branch} at step {step}")
            if not active and any(value != 0 for param, values in measurements.items()
                                  if param.startswith(f"{branch}.") for value in values.values()):
                raise AssertionError(f"Zero readout must block the initial {name}/{branch} gradients")


def save_heads(ms, output, trainers, backbone, identity, plan):
    import numpy as np
    from drct_ms.checkpoint import load_checkpoint_strict, sha256
    from drct_ms.models.feature_adapter import build_feature_adapter

    artifacts = {}
    for name, trainer in trainers.items():
        saved = trainer.save(output / f"{name}_state.ckpt", {**identity, "variant": name})
        artifacts[name] = {}
        for kind, values in (("live", trainer.model.parameters_dict()), ("ema", trainer.ema)):
            path = output / f"{name}_{kind}.ckpt"
            temporary = path.with_suffix(".partial.ckpt")
            ms.save_checkpoint([{"name": key, "data": value} for key, value in values.items()], str(temporary))
            temporary.replace(path)
            head = build_feature_adapter(plan["feature_adapter"], name, backbone)
            load_checkpoint_strict(head, path)
            if any(not np.array_equal(p.asnumpy(), values[key].asnumpy()) for key, p in head.parameters_dict().items()):
                raise AssertionError(f"Strict checkpoint readback differs for {name}/{kind}")
            artifact = {**identity, "kind": f"feature_adapter_{kind}", "variant": name,
                        "completed_steps": trainer.step, "checkpoint_sha256": sha256(path),
                        "training_checkpoint_sha256": saved["checkpoint_sha256"],
                        "parameter_elements": sum(p.size for p in head.get_parameters())}
            write_json(path.with_suffix(".json"), artifact)
            artifacts[name][kind] = artifact
    return artifacts


def train(args):
    import numpy as np
    from drct_ms.checkpoint import sha256
    from drct_ms.training import Trainer

    plan = read_json(args.plan)
    config = plan["training"]
    if args.until_step not in plan["checkpoints"]:
        raise ValueError("Use a checkpoint step from the plan")
    holdout_hash = read_holdout(args.holdout, plan)
    dataset = div2k_dataset(args.dataset, plan)
    if dataset.manifest_sha256 != EXPECTED_MANIFEST:
        raise ValueError("FIPER training must use the audited DIV2K 800/8 manifest")
    ms, backbone, info, heads = paired_models(args, plan)
    identity = {"base_sha256": info["checkpoint_sha256"], "dataset_manifest_sha256": dataset.manifest_sha256,
                "holdout_manifest_sha256": holdout_hash, "conv_backend": BACKEND, "adapter": plan["feature_adapter"],
                "plan_sha256": sha256(args.plan), "source_sha256": source_hashes(),
                "trainer_sha256": sha256(Path(__file__)), "shared_initialization_sha256": parameter_digest(heads["concat"])}
    frozen = parameter_digest(backbone)
    trainers = {name: Trainer(head, config) for name, head in heads.items()}
    restored = {}
    if args.resume:
        restored = {name: t.restore(args.resume / f"{name}_state.ckpt", {**identity, "variant": name})
                    for name, t in trainers.items()}
    start = trainers["concat"].step
    if trainers["factorized"].step != start or start >= args.until_step:
        raise ValueError("Both heads must resume the same step before the requested stop")
    output = create_output(args.output)
    lr, hr, fixed_samples = dataset.batch(0, config)

    def inputs(lr, hr):
        base, features = backbone.forward_with_features(ms.Tensor(lr, ms.float32))
        return features.asnumpy(), (ms.Tensor(hr, ms.float32) - base).asnumpy()

    started = time.perf_counter()
    fixed_features, fixed_target = inputs(lr, hr)
    fixed_backbone_seconds = time.perf_counter() - started
    probe = ms.Tensor(fixed_features, ms.float32)

    def fixed_l1():
        return {name: float(np.abs(model(probe).asnumpy() - fixed_target).mean()) for name, model in heads.items()}

    diagnostics = {start: fixed_l1()}
    times = []
    ms.runtime.synchronize()
    ms.runtime.reset_peak_memory_stats()
    started = time.perf_counter()
    with (output / "train.jsonl").open("w", encoding="utf-8") as log:
        for index in range(start, args.until_step):
            step_started = time.perf_counter()
            lr, hr, samples = dataset.batch(index, config)
            features, target = (fixed_features, fixed_target) if index == 0 else inputs(lr, hr)
            variants = {name: t.update(features, target, measure_parameters=True) for name, t in trainers.items()}
            step = index + 1
            if step <= 2:
                check_gradient_routing(step, variants)
            if step == 2:
                diagnostics[step] = fixed_l1()
            elapsed = time.perf_counter() - step_started
            times.append(elapsed)
            row = {"step": step, "batch_sha256": batch_hash((lr, hr)), "samples": samples,
                   "variants": variants, "paired_step_seconds": elapsed}
            log.write(json.dumps(row, allow_nan=False) + "\n")
            log.flush()
            if step <= 2 or step % 16 == 0:
                print(f"step={step} paired_seconds={elapsed:.3f} l1=" +
                      str({name: item["loss_l1"] for name, item in variants.items()}), flush=True)
    training_seconds = time.perf_counter() - started
    diagnostics[args.until_step] = fixed_l1()
    allocated, reserved = ms.runtime.max_memory_allocated(), ms.runtime.max_memory_reserved()
    if parameter_digest(backbone) != frozen:
        raise AssertionError("Frozen EMA backbone was modified")
    started = time.perf_counter()
    artifacts = save_heads(ms, output, trainers, backbone, identity, plan)
    write_json(output / "report.json",
               {"plan": plan, "environment": environment(ms, "pynative", BACKEND), "start_step": start,
                "completed_steps": args.until_step, "restored": restored, "artifacts": artifacts,
                "fixed_samples": fixed_samples, "fixed_train_patch_l1": diagnostics,
                "frozen_backbone_sha256": frozen, "frozen_backbone_unchanged": True,
                "fixed_batch_backbone_seconds": fixed_backbone_seconds,
                "first_update_pair_seconds": times[0], "warm_pair_step_p50_seconds": statistics.median(times[2:]),
                "training_seconds": training_seconds, "save_and_readback_seconds": time.perf_counter() - started,
                "peak_allocated_bytes": allocated, "peak_reserved_bytes": reserved})


def main():
    require_cloud_workspace()
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="phase", required=True)
    for phase, action in (("freeze-holdout", freeze_holdout), ("verify", verify), ("train", train)):
        command = commands.add_parser(phase)
        command.add_argument("--plan", type=Path, default=PLAN)
        command.add_argument("--output", type=Path, required=True)
        command.set_defaults(action=action)
        if phase != "freeze-holdout":
            command.add_argument("--dataset", type=Path, required=True)
            command.add_argument("--pretrained", type=Path, default=OFFICIAL)
        if phase == "train":
            command.add_argument("--holdout", type=Path, required=True)
            command.add_argument("--until-step", type=int, required=True)
            command.add_argument("--resume", type=Path)
    args = parser.parse_args()
    args.action(args)


if __name__ == "__main__":
    main()
