"""Verify and screen the official DRCT-L continuation with periodic HR modulation."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median
import time

from tools.cloud_guard import ROOT, require_cloud_workspace
from tools.continue_fiper_direct import check_ema_update, ema_snapshot, read_run
from tools.experiment import OFFICIAL, batch_hash, create_output, environment, load_model, parameter_digest, read_json, write_json
from tools.study_fiper_direct import BACKEND, PLAN, checked_data
from tools.study_fiper_projection import KINDS, VALID_IMAGES, projection_input


ARMS = ("official", "modulated")
STEPS = {"pilot": (2, 32), "formal": (500, 1000, 2000)}
RATES = {"inherited": 1e-5, "added": 1e-4}
END_FRACTION = 0.2
BASELINE_SHA = "c66e91b8ffdaf08f3c8d0cebb2c7a907d03830e81e9adf71e6847f12b00ab949"


def digest(value):
    return hashlib.sha256(value.tobytes()).hexdigest()


def setup(args):
    import numpy as np
    from drct_ms.checkpoint import sha256

    plan = read_json(args.plan)
    dataset, holdout = checked_data(args, plan)
    baseline = read_json(args.baseline)
    if (sha256(args.baseline) != BASELINE_SHA or not baseline["complete"]
            or not baseline["official_exact"] or tuple(row["id"] for row in baseline["rows"]) != VALID_IMAGES
            or tuple(pair["id"] for pair in dataset.valid_pairs) != VALID_IMAGES):
        raise ValueError("Expected the audited official eight-image baseline")
    config = plan["training"]
    if config["mode"] != "pynative" or config["batch_size"] != 4 or config["lr_patch_size"] != 64:
        raise ValueError("Use the audited batch-4 LR64 PYNATIVE recipe")
    ms, official, info = load_model(args.pretrained, config["mode"], config["seed"], BACKEND)
    if info["kind"] != "official_conversion" or len(official.parameters_dict()) != 916:
        raise ValueError("Use the complete converted official EMA")
    if info["checkpoint_sha256"] != baseline["identity"]["fork"]["base_sha256"]:
        raise ValueError("Official weights differ from the historical baseline")
    for param in official.get_parameters():
        param.requires_grad = False
    np.random.seed(config["seed"])
    architecture = {key: plan["architecture"][key] for key in ("width", "heads", "window", "basis_channels", "frequencies")}
    architecture["chunk_rows"] = plan["capacity"]["eval_chunk_rows"]
    identity = {
        "official_sha256": info["checkpoint_sha256"], "dataset_manifest_sha256": dataset.manifest_sha256,
        "holdout_manifest_sha256": holdout, "baseline_sha256": BASELINE_SHA, "plan_sha256": sha256(args.plan),
        "source_sha256": {filename: sha256(ROOT / filename) for filename in (
            "src/drct_ms/models/drct.py", "src/drct_ms/models/fiper_reconstruction.py",
            "src/drct_ms/models/fiper_modulation.py", "src/drct_ms/training.py", "tools/study_fiper_modulation.py",
        )},
        "architecture": architecture, "backend": BACKEND, "ema_decay": config["ema_decay"],
        "schedule": {"first_lr": RATES, "end_fraction": END_FRACTION, "updates": STEPS["formal"][-1]},
        "objective": "ground_truth_rgb_l1",
    }
    return ms, official, plan, dataset, baseline, identity


def make_arm(official, identity, arm):
    import numpy as np
    from drct_ms.models.fiper_modulation import OfficialReconstruction, PeriodicModulation

    tail = OfficialReconstruction(official, BACKEND)
    parameters = tail.parameters_dict()
    original = official.parameters_dict()
    if len(parameters) != 8 or any(not np.array_equal(p.asnumpy(), original[name].asnumpy())
                                   for name, p in parameters.items()):
        raise AssertionError("The inherited tail must be an exact, complete official copy")
    if len(tail.trainable_params()) != 6 or any(p.requires_grad for p in tail.conv_last.get_parameters()):
        raise AssertionError("Only the entry projection and both upsampling convolutions may update")
    modulation = PeriodicModulation(**identity["architecture"], backend=BACKEND) if arm == "modulated" else None
    if modulation is not None:
        added = modulation.parameters_dict()
        for name in ("readout.weight", "readout.bias"):
            if np.any(added[name].asnumpy()):
                raise AssertionError("Both readout tensors must start at zero")
        if not np.any(added["basis_embed.weight"].asnumpy()):
            raise AssertionError("The Basis branch must start from its normal initialization")
    tail.set_train(False)
    if modulation is not None:
        modulation.set_train(False)
    return tail, modulation


def ordered_images(dataset):
    from tools.fetch_set14 import png_header

    def padded_area(pair):
        shape = png_header(dataset.paths[pair["id"]][0])
        return ((shape["height"] + 15) // 16) * ((shape["width"] + 15) // 16)

    return sorted(dataset.valid_pairs, key=padded_area, reverse=True)


def image_inputs(ms, official, dataset, pair, expected):
    from drct_ms.evaluation import input_from_bgr, reflect_pad_to_window

    key = pair["id"]
    if any(pair[role]["sha256"] != expected[f"{role}_sha256"] for role in ("lr", "hr")):
        raise AssertionError(f"Historical inputs changed for {key}")
    lr, hr, _ = dataset.read_pair(key)
    padded, layout = reflect_pad_to_window(input_from_bgr(lr), 16)
    started = time.perf_counter()
    body = projection_input(official, ms.Tensor(padded, ms.float32))
    ms.runtime.synchronize()
    return body, hr, layout, time.perf_counter() - started


def verify(args):
    import numpy as np
    from drct_ms.evaluation import metrics, reflect_pad_to_window, to_bgr_uint8, unpad_output
    from drct_ms.models.fiper_reconstruction import sample_basis
    from tools.verify_fiper_direct import E0_SYNTHETIC_SHA

    ms, official, plan, dataset, baseline, identity = setup(args)
    tail, modulation = make_arm(official, identity, "modulated")
    output = create_output(args.output)
    data = np.random.default_rng(0).random((1, 3, 29, 41), dtype=np.float32)
    padded, _ = reflect_pad_to_window(data, 16)
    tensor = ms.Tensor(padded, ms.float32)
    reference = official(tensor).asnumpy()
    body = projection_input(official, tensor)
    if (digest(reference) != E0_SYNTHETIC_SHA or not np.array_equal(tail.rgb(body).asnumpy(), reference)
            or not np.array_equal(tail.rgb(body, modulation).asnumpy(), reference)):
        raise AssertionError("Zero-readout synthetic FP32 alignment failed")
    lr, _, _ = dataset.batch(0, plan["training"])
    crop_body = projection_input(official, ms.Tensor(lr[:1], ms.float32))
    crop_features = tail.conv_before_upsample(crop_body)
    fine, coarse = modulation.basis_maps(crop_features)
    sampler_exact = (
        np.array_equal(sample_basis(fine, 256, 256, 1, 0, 256).asnumpy(), fine.asnumpy())
        and np.array_equal(sample_basis(coarse, 256, 256, 2, 0, 256).asnumpy(),
                           ms.ops.tile(coarse, (1, 1, 2, 2)).asnumpy())
    )
    if not sampler_exact:
        raise AssertionError("LR64 integer-center sampling differs from the original sampler")
    prior = {row["id"]: row["official"] for row in baseline["rows"]}
    historical = {row["id"]: row for row in baseline["rows"]}
    rows = []
    started = time.perf_counter()
    for pair in ordered_images(dataset):
        key = pair["id"]
        body, hr, layout, backbone_seconds = image_inputs(ms, official, dataset, pair, historical[key])
        reference = official.rgb_from_features(official.conv_before_upsample(body), body.dtype).asnumpy()
        measurements = {}
        for arm, branch in (("official", None), ("modulated", modulation)):
            ms.runtime.reset_peak_memory_stats()
            tail_started = time.perf_counter()
            observed = tail.rgb(body, branch).asnumpy()
            tail_seconds = time.perf_counter() - tail_started
            if not np.array_equal(observed, reference) or not np.isfinite(observed).all():
                raise AssertionError(f"Zero-step FP32 mismatch on {key}/{arm}")
            prediction = to_bgr_uint8(unpad_output(observed, layout))
            exact = {**metrics(prediction, hr), "prediction_sha256": digest(prediction)}
            if exact != prior[key]:
                raise AssertionError(f"Historical official score or hash differs on {key}/{arm}")
            measurements[arm] = {**exact, "rgb_fp32_sha256": digest(observed), "tail_seconds": tail_seconds,
                                 "estimated_end_to_end_seconds": backbone_seconds + tail_seconds,
                                 "peak_bytes": memory(ms)}
            if key == "0879":
                tail_started = time.perf_counter()
                repeated = tail.rgb(body, branch).asnumpy()
                if not np.array_equal(repeated, reference):
                    raise AssertionError(f"Repeat FP32 mismatch for {arm}")
                measurements[arm]["warm_tail_seconds"] = time.perf_counter() - tail_started
        rows.append({"id": key, "lr_shape": list(layout), "backbone_seconds": backbone_seconds, **measurements})
        print(f"verified step zero {key}", flush=True)
        write_json(output / "partial.json", {"rows": rows})
    write_json(output / "report.json", {
        "passed": True, "identity": identity, "synthetic_fp32_sha256": E0_SYNTHETIC_SHA,
        "integer_sampler_exact": sampler_exact,
        "environment": environment(ms, "pynative", BACKEND), "rows": sorted(rows, key=lambda row: row["id"]),
        "inherited_trainable_parameters": parameter_count(tail, trainable=True),
        "added_parameters": parameter_count(modulation), "official_mean_psnr": mean(row["official"]["psnr"] for row in rows),
        "wall_seconds": time.perf_counter() - started,
    })


def parameter_count(model, trainable=False):
    return sum(p.size for p in (model.trainable_params() if trainable else model.get_parameters()))


def memory(ms):
    return {"allocated": ms.runtime.max_memory_allocated(), "reserved": ms.runtime.max_memory_reserved()}


def scheduled_state(ms, model, config, initial):
    from drct_ms.training import ReferenceAdam, Trainer
    from mindspore.nn.learning_rate_schedule import LearningRateSchedule

    last_update = ms.Tensor(float(STEPS["formal"][-1] - 1), ms.float32)

    class CosineSchedule(LearningRateSchedule):
        def construct(self, completed):
            position = ms.ops.minimum(ms.ops.cast(completed, ms.float32), last_update)
            cosine = (1 + ms.ops.cos(position * (math.pi / (STEPS["formal"][-1] - 1)))) * 0.5
            return initial * (END_FRACTION + (1 - END_FRACTION) * cosine)

    class ScheduledState(Trainer):
        def __init__(self):
            self.model, self.config = model, {**config, "learning_rate": initial,
                                             "cosine_updates": STEPS["formal"][-1], "end_fraction": END_FRACTION}
            self.schedule = CosineSchedule()
            self.optimizer = ReferenceAdam(model.trainable_params(), learning_rate=self.schedule,
                                           beta1=config["betas"][0], beta2=config["betas"][1], eps=config["eps"],
                                           weight_decay=config["weight_decay"])
            self.ema = {name: ms.Parameter(ms.Tensor(p.asnumpy()), name=f"ema_{i}", requires_grad=False)
                        for i, (name, p) in enumerate(model.parameters_dict().items())}
            self.step = 0

    return ScheduledState()


def summarize_updates(trainer, before, gradients):
    import numpy as np

    expected = dict(zip((id(p) for p in trainer.optimizer.parameters), gradients, strict=True))
    measured = {}
    for name, param in trainer.model.parameters_dict().items():
        change = float(np.max(np.abs(param.asnumpy() - before[name][0])))
        if id(param) in expected:
            measured[name] = {"max_gradient": float(np.max(np.abs(expected[id(param)].asnumpy()))), "max_update": change}
        elif change != 0 or not np.array_equal(trainer.ema[name].asnumpy(), before[name][1]):
            raise AssertionError(f"Frozen live or EMA tensor changed: {name}")
    return {"ema": check_ema_update(trainer, before), "parameters": measured}


def train(args):
    import numpy as np
    from drct_ms.checkpoint import sha256

    ms, official, plan, dataset, _, identity = setup(args)
    zero = read_run(args.zero)
    if not zero["passed"] or zero["identity"] != identity:
        raise ValueError("Zero-step verification is required for this exact setup")
    config = plan["training"]
    arm = args.arm
    if args.until_step not in STEPS[args.phase]:
        raise ValueError("Use a planned checkpoint for this phase")
    phase_steps = STEPS[args.phase]
    limit_index = phase_steps.index(args.until_step)
    start = phase_steps[limit_index - 1] if limit_index else 0
    if bool(start) != bool(args.resume):
        raise ValueError("Resume from the preceding planned checkpoint")
    identity = {**identity, "phase": args.phase, "arm": arm, "zero_sha256": sha256(args.zero / "report.json")}
    tail, modulation = make_arm(official, identity, arm)
    initial = {"inherited": parameter_digest(tail)}
    groups = {"inherited": scheduled_state(ms, tail, config, RATES["inherited"])}
    if modulation is not None:
        initial["added"] = parameter_digest(modulation)
        groups["added"] = scheduled_state(ms, modulation, config, RATES["added"])
    frozen = parameter_digest(official)
    conv_last = parameter_digest(tail.conv_last)
    restore = {}
    if args.resume:
        previous = read_run(args.resume)
        if previous["identity"] != identity or previous["completed_steps"] != start or previous["initial"] != initial:
            raise ValueError("The resumed checkpoint is from a different trajectory")
        for name, trainer in groups.items():
            restore[name] = trainer.restore(args.resume / f"{name}_state.ckpt", {**identity, "group": name})
            if trainer.step != start or restore[name]["checkpoint_sha256"] != previous["checkpoints"][name]["state"]["checkpoint_sha256"]:
                raise AssertionError("Unexpected restored optimizer count or state hash")
    parameters = ms.ParameterTuple(tuple(p for group in groups.values() for p in group.optimizer.parameters))

    def loss(body, target):
        return ms.ops.mean(ms.ops.abs(tail.rgb(body, modulation) - target))

    grad = ms.value_and_grad(loss, grad_position=None, weights=parameters)
    for trainer in groups.values():
        trainer.model.set_train(True)
    output = create_output(args.output)
    times = []
    ms.runtime.synchronize()
    ms.runtime.reset_peak_memory_stats()
    began = time.perf_counter()
    with ThreadPoolExecutor(max_workers=1) as pool, (output / "train.jsonl").open("w", encoding="utf-8") as log:
        next_batch = pool.submit(dataset.batch, start, config)
        for step in range(start + 1, args.until_step + 1):
            started = time.perf_counter()
            lr, hr, crops = next_batch.result()
            if step < args.until_step:
                next_batch = pool.submit(dataset.batch, step, config)
            if [crop["global_sample"] for crop in crops] != list(range((step - 1) * 4, step * 4)):
                raise AssertionError("Unexpected crop sequence")
            body = projection_input(official, ms.Tensor(lr, ms.float32))
            target = ms.Tensor(hr, ms.float32)
            observed = step in (start + 1, 2, args.until_step)
            before = {name: ema_snapshot(trainer) for name, trainer in groups.items()} if observed else {}
            value, gradients = grad(body, target)
            if not all(p.shape == g.shape and g.dtype == ms.float32 for p, g in zip(parameters, gradients, strict=True)):
                raise AssertionError("Gradient shape or dtype differs")
            if not bool(ms.ops.all(ms.ops.stack([ms.ops.all(ms.ops.isfinite(g)) for g in gradients])).asnumpy()):
                raise FloatingPointError("Nonfinite training gradient")
            value = float(value.asnumpy())
            if not math.isfinite(value):
                raise FloatingPointError("Nonfinite training loss")
            if step == 1:
                expected = np.mean(np.abs(tail.rgb(body, modulation).asnumpy() - hr), dtype=np.float64)
                if abs(value - expected) > 1e-6:
                    raise AssertionError("First loss differs from independent real-HR RGB L1")
            offset, audit = 0, {}
            for name, trainer in groups.items():
                count = len(trainer.optimizer.parameters)
                part = gradients[offset:offset + count]
                offset += count
                rate = float(trainer.optimizer.get_lr().asnumpy().reshape(-1)[0]) if observed else None
                trainer.optimizer(part)
                trainer.step += 1
                if trainer.step != step or int(trainer.optimizer.global_step.asnumpy().reshape(-1)[0]) != step:
                    raise AssertionError("Optimizer and sampler counters differ")
                decay = trainer.config["ema_decay"]
                weights = trainer.model.parameters_dict()
                if not bool(ms.ops.all(ms.ops.stack([ms.ops.all(ms.ops.isfinite(p)) for p in weights.values()])).asnumpy()):
                    raise FloatingPointError("A parameter update produced a nonfinite value")
                for key, p in weights.items():
                    if p.requires_grad:
                        ms.ops.assign(trainer.ema[key], trainer.ema[key] * decay + p * (1 - decay))
                if observed:
                    position = min(step - 1, STEPS["formal"][-1] - 1) / (STEPS["formal"][-1] - 1)
                    expected_rate = RATES[name] * (END_FRACTION + (1 - END_FRACTION) * (1 + math.cos(math.pi * position)) / 2)
                    if not math.isclose(rate, expected_rate, rel_tol=1e-6):
                        raise AssertionError("Effective cosine learning rate differs")
                    audit[name] = {"learning_rate": rate, **summarize_updates(trainer, before[name], part)}
            if observed:
                verify_gradient_routing(step, audit)
            ms.runtime.synchronize()
            times.append(time.perf_counter() - started)
            log.write(json.dumps({"step": step, "batch_sha256": batch_hash((lr, hr)), "samples": crops,
                                  "loss_l1": value, "seconds": times[-1], "audit": audit}, allow_nan=False) + "\n")
            log.flush()
            if observed or step % 32 == 0:
                print(f"{arm} step {step}  {times[-1]:.3f}s", flush=True)
    training_seconds = time.perf_counter() - began
    peak = memory(ms)
    if parameter_digest(official) != frozen or parameter_digest(tail.conv_last) != conv_last:
        raise AssertionError("The frozen backbone or last convolution changed")
    if any(not np.array_equal(p.asnumpy(), groups["inherited"].ema[name].asnumpy())
           for name, p in tail.parameters_dict().items() if not p.requires_grad):
        raise AssertionError("The frozen last convolution changed in EMA")
    saved = save_groups(ms, output, groups, official, identity, config)
    write_json(output / "report.json", {
        "identity": identity, "initial": initial, "restored": restore, "checkpoints": saved,
        "start_step": start, "completed_steps": args.until_step, "training_seconds": training_seconds,
        "first_step_seconds": times[0], "warm_step_p50_seconds": median(times[3:] or times),
        "training_peak_bytes": peak, "frozen_official_sha256": frozen, "frozen_conv_last_sha256": conv_last,
        "frozen_conv_last_ema_exact": True,
        "environment": environment(ms, "pynative", BACKEND), "train_log_sha256": sha256(output / "train.jsonl"),
    })


def verify_gradient_routing(step, audit):
    inherited = audit["inherited"]["parameters"]
    if any(item["max_gradient"] <= 0 or item["max_update"] <= 0 for item in inherited.values()):
        raise AssertionError("Both the projection and both official upsampling layers must update")
    if "added" not in audit:
        return
    added = audit["added"]["parameters"]
    if any(min(added[name]["max_gradient"], added[name]["max_update"]) <= 0 for name in ("readout.weight", "readout.bias")):
        raise AssertionError("The nonzero readout path must update")
    if step == 1 and any(max(item.values()) != 0 for name, item in added.items() if not name.startswith("readout.")):
        raise AssertionError("Zero readout must block all first-step Basis gradients")
    if step == 2 and any(not any(min(item.values()) > 0 for name, item in added.items() if name.startswith(prefix))
                         for prefix in ("basis_embed.", "basis_full.", "fold_projection.", "basis_half.")):
        raise AssertionError("Both Basis scales and the fold path must start updating after the readout")


def save_groups(ms, output, groups, official, identity, config):
    import numpy as np
    from drct_ms.checkpoint import load_checkpoint_strict, sha256

    tail, modulation = make_arm(official, identity, identity["arm"])
    models = {"inherited": tail, "added": modulation}
    report = {}
    for name, trainer in groups.items():
        extra = {**identity, "group": name}
        model = models[name]
        path = output / f"{name}_state.ckpt"
        state = trainer.save(path, extra)
        readback = scheduled_state(ms, model, config, RATES[name]).restore(path, extra)
        report[name] = {"state": state, "readback": readback}
        for kind, values in (("live", trainer.model.parameters_dict()), ("ema", trainer.ema)):
            target = output / f"{name}_{kind}.ckpt"
            temporary = target.with_suffix(".partial.ckpt")
            ms.save_checkpoint([{"name": key, "data": value} for key, value in values.items()], str(temporary))
            temporary.replace(target)
            load_checkpoint_strict(model, target)
            if any(not np.array_equal(p.asnumpy(), values[key].asnumpy()) for key, p in model.parameters_dict().items()):
                raise AssertionError(f"Strict weight readback mismatch for {name}/{kind}")
            report[name][kind] = sha256(target)
    return report


def evaluation_models(official, identity, zero_hash, phase, root):
    from drct_ms.checkpoint import load_checkpoint_strict, sha256

    models, hashes = {}, {}
    steps = (32,) if phase == "pilot" else STEPS["formal"]
    for arm in ARMS:
        for step in steps:
            directory = root / arm / f"step{step}"
            previous = read_run(directory)
            if previous["identity"] != {**identity, "arm": arm, "phase": phase, "zero_sha256": zero_hash}:
                raise ValueError(f"Unexpected evaluation checkpoint for {arm}/{step}")
            for kind in KINDS:
                label = f"{arm}_{kind}_{step}"
                tail, modulation = make_arm(official, identity, arm)
                hashes[label] = {}
                for name, model in (("inherited", tail), ("added", modulation)):
                    if model is not None:
                        path = directory / f"{name}_{kind}.ckpt"
                        checksum = sha256(path)
                        if checksum != previous["checkpoints"][name][kind]:
                            raise AssertionError("Evaluation checkpoint hash mismatch")
                        load_checkpoint_strict(model, path)
                        hashes[label][name] = checksum
                models[label] = (tail, modulation)
    return models, hashes


def evaluate(args):
    import numpy as np
    from drct_ms.checkpoint import sha256
    from drct_ms.evaluation import metrics, to_bgr_uint8, unpad_output

    ms, official, _, dataset, baseline, identity = setup(args)
    models, hashes = evaluation_models(official, identity, sha256(args.zero / "report.json"), args.phase, args.root)
    output = create_output(args.output)
    reference = {row["id"]: row for row in baseline["rows"]}
    rows = []
    began = time.perf_counter()
    for pair in ordered_images(dataset):
        key = pair["id"]
        if args.phase == "pilot" and key != "0879":
            continue
        body, target, layout, backbone_seconds = image_inputs(ms, official, dataset, pair, reference[key])
        base = unpad_output(official.rgb_from_features(official.conv_before_upsample(body), body.dtype).asnumpy(), layout)
        image = to_bgr_uint8(base)
        official_scores = {**metrics(image, target), "prediction_sha256": digest(image)}
        if official_scores != reference[key]["official"]:
            raise AssertionError("Static official baseline changed during evaluation")
        row = {"id": key, "static": official_scores, "arms": {}, "backbone_seconds": backbone_seconds}
        for label, (tail, modulation) in models.items():
            started = time.perf_counter()
            ms.runtime.reset_peak_memory_stats()
            sr = unpad_output(tail.rgb(body, modulation).asnumpy(), layout)
            elapsed = time.perf_counter() - started
            bgr = to_bgr_uint8(sr)
            row["arms"][label] = {**metrics(bgr, target), "prediction_sha256": digest(bgr),
                                  "teacher_rgb_l1": float(np.mean(np.abs(sr - base), dtype=np.float64)),
                                  "tail_seconds": elapsed, "peak_bytes": memory(ms)}
        rows.append(row)
        print(f"evaluated {key}", flush=True)
        write_json(output / "partial.json", {"rows": rows})
    rows.sort(key=lambda row: row["id"])
    result = {"identity": identity, "phase": args.phase, "rows": rows, "checkpoints": hashes,
              "protocol": baseline["protocol"], "wall_seconds": time.perf_counter() - began}
    if args.phase == "formal":
        result["comparison"] = assess(rows)
    with (output / "per-image.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("id", "model", "psnr", "ssim", "teacher_rgb_l1", "prediction_sha256"))
        for row in rows:
            for label, score in {"static": row["static"], **row["arms"]}.items():
                writer.writerow((row["id"], label, score["psnr"], score["ssim"],
                                 score.get("teacher_rgb_l1", 0), score["prediction_sha256"]))
    write_json(output / "report.json", result)


def assess(rows):
    comparisons = {}
    for step in STEPS["formal"]:
        candidate = f"modulated_ema_{step}"
        comparison = {}
        values = {
            "official": [row["arms"][candidate]["psnr"] - row["arms"][f"official_ema_{step}"]["psnr"] for row in rows],
            "static": [row["arms"][candidate]["psnr"] - row["static"]["psnr"] for row in rows],
        }
        for name, deltas in values.items():
            comparison[name] = {"mean_delta": mean(deltas), "improved_images": sum(delta > 0 for delta in deltas),
                                "mean_without_best": mean(sorted(deltas)[:-1]), "per_image": dict(
                                    zip((row["id"] for row in rows), deltas, strict=True))}
        comparisons[str(step)] = comparison
    paired = [comparisons[str(step)]["official"]["mean_delta"] for step in STEPS["formal"]]
    final = comparisons[str(STEPS["formal"][-1])]
    passed = (any(a > 0 and b > 0 for a, b in zip(paired, paired[1:]))
              and all(value["mean_delta"] >= 0.01 and value["improved_images"] >= 5
                      and value["mean_without_best"] > 0 for value in final.values()))
    return {"ema": comparisons, "passed": passed}


def main():
    require_cloud_workspace()
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    for name, action in (("verify", verify), ("train", train), ("evaluate", evaluate)):
        command = commands.add_parser(name)
        command.set_defaults(action=action)
        command.add_argument("--plan", type=Path, default=PLAN)
        command.add_argument("--pretrained", type=Path, default=OFFICIAL)
        for flag in ("dataset", "holdout-manifest", "baseline", "output"):
            command.add_argument(f"--{flag}", type=Path, required=True)
        if name in ("train", "evaluate"):
            command.add_argument("--zero", type=Path, required=True)
            command.add_argument("--phase", choices=tuple(STEPS), required=True)
        if name == "train":
            command.add_argument("--arm", choices=ARMS, required=True)
            command.add_argument("--resume", type=Path)
            command.add_argument("--until-step", type=int, required=True)
        if name == "evaluate":
            command.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    args.action(args)


if __name__ == "__main__":
    main()
