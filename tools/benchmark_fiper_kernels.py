"""Isolated FP32 sampler, localized GRAPH, and frozen-teacher AMP experiments."""

import argparse
import functools
import json
from pathlib import Path
import threading
import time

from tools.benchmark_fiper_training import build, device_sample, observe, run
from tools.cloud_guard import require_cloud_workspace
from tools.experiment import create_output, read_json, write_json
from tools.study_fiper_direct import PLAN

require_cloud_workspace()

from mindspore import ops
from drct_ms.models.fiper_reconstruction import combine_features


def verify_geometry(reconstruction):
    import numpy as np

    for side, band in ((256, 1), (128, 2)):
        taps = reconstruction.cubic_axis(side, 256, band, 0, 256)
        for tap_number, (indices, weights) in enumerate(taps):
            weight = 1.0 if tap_number == 1 else 0.0
            if not np.all(weights.asnumpy() == weight):
                raise AssertionError("The original bicubic coefficients are not one-hot")
            if tap_number == 1 and not np.array_equal(indices.asnumpy(), np.arange(256) % side):
                raise AssertionError("The original bicubic index mapping differs")


def fast_basis(basis, height, width, band, start, stop):
    if height != 256 or width != 256 or start != 0 or stop != 256:
        raise ValueError("This benchmark sampler covers only full LR64/HR256 training patches")
    if band == 1 and basis.shape[2:] == (256, 256):
        return basis
    if band == 2 and basis.shape[2:] == (128, 128):
        return ops.tile(basis, (1, 1, 2, 2))
    raise ValueError("Unexpected benchmark basis shape or frequency band")


def periodic_graph(values, frequencies):
    a = values[0] * frequencies[0]
    b = values[1] * frequencies[0]
    c = values[0] * frequencies[1]
    d = values[1] * frequencies[1]
    return ops.concat((ops.sin(a), ops.sin(b), ops.sin(c), ops.sin(d),
                       ops.cos(a), ops.cos(b), ops.cos(c), ops.cos(d)), axis=1)


def graph_decode_rows(self, hr, fields, start, stop):
    h, w = hr.shape[2:]
    low, high = max(0, start - 1), min(stop + 1, h)
    coefficients = self.to_coefficients(hr[:, :, low:high, :])
    sampled = (fast_basis(fields[0], h, w, 1, low, high), fast_basis(fields[1], h, w, 2, low, high))
    features = combine_features(coefficients, periodic_graph(sampled, self.frequencies), self.product)
    rgb = self.to_rgb(self.activate(self.project(features)))
    return rgb[:, :, start - low:stop - low, :]


def controlled_matmul(ms, primitive, dtype):
    """Cast only the inputs to a frozen teacher Dense GEMM and return an FP32 activation."""
    def apply(left, right):
        result = primitive(ms.ops.cast(left, dtype), ms.ops.cast(right, dtype))
        return ms.ops.cast(result, ms.float32)
    return apply


def configure(mode, ms, teacher, trainers):
    from drct_ms.models import fiper_reconstruction as reconstruction

    teacher_call = teacher.forward_with_features
    if mode in ("sampler", "graph"):
        verify_geometry(reconstruction)
        reconstruction.sample_basis = fast_basis
    if mode == "graph":
        for trainer in trainers.values():
            if trainer.model.frequencies != (1, 16):
                raise ValueError("The GRAPH probe expects the audited fixed frequency list")
            trainer.benchmark_forward = ms.jit(trainer.model.construct, jit_level="O0")
            trainer.grad_fn = ms.jit(trainer.grad_fn, jit_level="O0")
        reconstruction.FIPERDirectHead.decode_rows = graph_decode_rows
        teacher_call = ms.jit(teacher.forward_with_features, jit_level="O0")
    if mode in ("fp16-dense", "bf16-dense"):
        dtype = ms.float16 if mode == "fp16-dense" else ms.bfloat16
        dense = [cell for _, cell in teacher.cells_and_names() if isinstance(cell, ms.nn.Dense)]
        if not dense or any(cell.weight.requires_grad for cell in dense):
            raise AssertionError("Expected frozen teacher Dense layers")
        for cell in dense:
            cell.matmul = controlled_matmul(ms, cell.matmul, dtype)
    return teacher_call


def snapshot(ms, trainers, features, target, output):
    import numpy as np

    start = time.perf_counter()
    features, target = ms.Tensor(features, ms.float32), ms.Tensor(target, ms.float32)
    arrays = {"teacher.rgb": target.asnumpy(), "teacher.features": features.asnumpy()}
    for name, trainer in trainers.items():
        trainer.model.set_train(True)
        prediction = getattr(trainer, "benchmark_forward", trainer.model)(features)
        loss, grads = trainer.grad_fn(features, target)
        arrays[name + ".output"] = prediction.asnumpy()
        arrays[name + ".loss"] = loss.asnumpy()
        for parameter, grad in zip(trainer.optimizer.parameters, grads, strict=True):
            arrays[f"{name}.gradient.{parameter.name}"] = grad.asnumpy()
    if not all(np.isfinite(value).all() for value in arrays.values()):
        raise FloatingPointError("Nonfinite teacher/forward/loss/gradient in parity snapshot")
    np.savez(output / "first.npz", **arrays)
    write_json(output / "probe.json", {"seconds_including_io_and_cold_kernels": time.perf_counter() - start})


def run_mode(args):
    import numpy as np

    output = create_output(args.output)
    device_sample()
    stop = threading.Event()
    worker = threading.Thread(target=observe, args=(stop, output / "device.jsonl"), daemon=True)
    worker.start()
    try:
        states = run(args, output, capture_state=True,
                     setup=functools.partial(configure, args.mode), probe=snapshot)
        np.savez(output / "state.npz", **{f"{name}.{key}": value for name, state in states.items()
                                         for key, value in state.items()})
    finally:
        stop.set()
        worker.join()


def compare(root, cases):
    import numpy as np

    def read_steps(directory):
        return [json.loads(line) for line in (directory / "steps.jsonl").read_text(encoding="utf-8").splitlines()]

    def errors(reference, actual, keys):
        peak, squared, norm = 0.0, 0.0, 0.0
        for key in keys:
            a, b = reference[key].astype(np.float64), actual[key].astype(np.float64)
            delta = a - b
            peak = max(peak, float(np.max(np.abs(delta))))
            squared += float(np.sum(delta**2))
            norm += float(np.sum(a**2))
        return {"max_abs": peak, "relative_l2": (squared / max(norm, 1e-30))**0.5}

    report = {}
    for mode in cases:
        reference = root / ("sampler" if mode == "graph" else "control")
        candidate = root / mode
        if not (candidate / "state.npz").exists():
            report[mode] = {"complete": False}
            continue
        mixed = mode in ("fp16-dense", "bf16-dense")
        with (np.load(reference / "first.npz") as first_ref, np.load(candidate / "first.npz") as first,
              np.load(reference / "state.npz") as state_ref, np.load(candidate / "state.npz") as state):
            if set(first_ref.files) != set(first.files) or set(state_ref.files) != set(state.files):
                raise AssertionError("Comparison tensor keys differ")
            heads = {}
            for name in ("concat", "factorized"):
                gradient_keys = [k for k in first.files if k.startswith(name + ".gradient.")]
                state_keys = [k for k in state.files if k.startswith(name + ".")]
                counters = [k for k in state_keys if not np.issubdtype(state[k].dtype, np.floating)]
                heads[name] = {
                    "output": errors(first_ref, first, [name + ".output"]),
                    "loss": errors(first_ref, first, [name + ".loss"]),
                    "gradients": errors(first_ref, first, gradient_keys),
                    "gradient_tensors": len(gradient_keys),
                    "ending_state": errors(state_ref, state, state_keys),
                    "ending_live": errors(state_ref, state, [k for k in state_keys if k.startswith(name + ".model.")]),
                    "counters_equal": all(np.array_equal(state_ref[k], state[k]) for k in counters),
                }
            teacher = {key: errors(first_ref, first, ["teacher." + key]) for key in ("rgb", "features")}
        ref_rows, actual_rows = read_steps(reference), read_steps(candidate)
        matched = [r["batch_sha256"] for r in ref_rows] == [r["batch_sha256"] for r in actual_rows]
        losses = {name: max(abs(r["heads"][name]["loss_l1"] - a["heads"][name]["loss_l1"])
                            for r, a in zip(ref_rows, actual_rows, strict=True)) for name in heads}
        limits = {"teacher_rgb_max_abs": 0.01 if mixed else 1e-4, "teacher_feature_relative_l2": 0.01 if mixed else 1e-4,
                  "output_max_abs": 0.02 if mixed else 1e-4, "path_loss_max_abs": 0.001 if mixed else 1e-5,
                  "gradient_relative_l2": 0.02 if mixed else 0.001, "ending_live_max_abs": 0.001 if mixed else 1e-5}
        passed = (matched and teacher["rgb"]["max_abs"] <= limits["teacher_rgb_max_abs"]
                  and teacher["features"]["relative_l2"] <= limits["teacher_feature_relative_l2"]
                  and all(v["counters_equal"] and v["output"]["max_abs"] <= limits["output_max_abs"]
                          and v["gradients"]["relative_l2"] <= limits["gradient_relative_l2"]
                          and v["ending_live"]["max_abs"] <= limits["ending_live_max_abs"]
                          and max(v["loss"]["max_abs"], losses[name]) <= limits["path_loss_max_abs"]
                          for name, v in heads.items()))
        baseline, measured = (read_json(p / "result.json")["patches_per_second"] for p in (reference, candidate))
        report[mode] = {"complete": True, "parity_passed": passed, "matched_batches": matched, "teacher": teacher,
                        "heads": heads, "trajectory_loss_max_abs": losses, "limits": limits,
                        "reference_patch_per_second": baseline, "patch_per_second": measured,
                        "speedup": measured / baseline}
    write_json(root / "parity.json", report)


def main():
    require_cloud_workspace()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.set_defaults(plan=PLAN, prefetch=True, device_resident=False, reserve_limit_gib=24)
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--mode", choices=("control", "sampler", "graph", "fp16-dense", "bf16-dense"))
    parser.add_argument("--compare", type=Path)
    for field in ("resume", "dataset", "holdout-manifest", "parity-report", "output"):
        parser.add_argument("--" + field, type=Path)
    parser.add_argument("--batch", type=int, choices=(4, 8), default=4)
    parser.add_argument("--warmup", type=int, default=6)
    parser.add_argument("--steps", type=int, default=12)
    args = parser.parse_args()
    if args.compare is not None:
        compare(args.compare, ("sampler", "graph", "fp16-dense", "bf16-dense"))
    elif args.mode and all((args.resume, args.dataset, args.holdout_manifest, args.parity_report, args.output)):
        if args.trace and args.mode == "sampler":
            from tools.profile_fiper_training import diagnostic_batch, kernel_trace

            output = create_output(args.output)
            ms, teacher, trainers, _, config, _ = build(args, diagnostic=True)
            lr, _ = diagnostic_batch(args.dataset, config)
            configure(args.mode, ms, teacher, trainers)
            kernel_trace(ms, teacher, ms.Tensor(lr, ms.float32), trainers, output)
        else:
            run_mode(args)
    else:
        parser.error("Supply --compare or a mode and its full set of archive paths")


if __name__ == "__main__":
    main()
