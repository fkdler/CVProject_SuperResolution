"""Independent, explicitly synchronized phase and implementation probes."""

import argparse
from pathlib import Path
import statistics
import time
from unittest.mock import patch

from tools.benchmark_fiper_training import build
from tools.cloud_guard import require_cloud_workspace
from tools.continue_fiper_direct import check_ema_update, ema_snapshot
from tools.experiment import batch_hash, create_output, environment, read_json, write_json
from tools.study_fiper_direct import BACKEND, PLAN


def diagnostic_batch(directory, config):
    import numpy as np
    from drct_ms.evaluation import file_sha256, read_bgr
    from drct_ms.training_data import paired_crop

    manifest = read_json(directory / "manifest.json")
    train = [pair for pair in manifest["pairs"] if pair["split"] == "train"]
    seed = config["seed"]
    items = []
    for index in range(6000, 6004):
        epoch, offset = divmod(index, len(train))
        order = np.random.default_rng(np.random.SeedSequence([seed, epoch, 0])).permutation(len(train))
        pair = train[int(order[offset])]
        images = []
        for role in ("lr", "hr"):
            entry = pair[role]
            path = directory / entry["file"]
            if file_sha256(path) != entry["sha256"]:
                raise ValueError(f"Incorrect diagnostic sample {pair['id']}/{role}")
            images.append(read_bgr(path))
        lr, hr = images
        h, w = lr.shape[:2]
        if not (0 <= hr.shape[0] - 4 * h < 4 and 0 <= hr.shape[1] - 4 * w < 4):
            raise ValueError(f"Incompatible x4 pair {pair['id']}")
        rng = np.random.default_rng(np.random.SeedSequence([seed, index, 1]))
        items.append(paired_crop(lr, hr[:4 * h, :4 * w], config["lr_patch_size"], rng,
                                 hflip=config["hflip"], rotation=config["rotation"])[:2])
    return (np.stack([item[0] for item in items]), np.stack([item[1] for item in items]))


def timed(ms, function, *args):
    ms.runtime.synchronize()
    start = time.perf_counter()
    value = function(*args)
    ms.runtime.synchronize()
    return value, time.perf_counter() - start


def inspect_head(ms, trainer, features, target):
    from drct_ms.models import fiper_reconstruction as reconstruction
    from mindspore import ops

    model = trainer.model
    model.set_train(True)
    feature_tensor, target_tensor = ms.Tensor(features), ms.Tensor(target)
    original_grad, original_optimizer = trainer.grad_fn, trainer.optimizer
    # The first audited update is the original step 1501, with archived Adam and EMA.
    previous_ema = ema_snapshot(trainer)
    first = trainer.update(features, target, measure_parameters=True)
    ema_check = check_ema_update(trainer, previous_ema)

    def forward_loss(value, labels):
        return ops.mean(ops.abs(model(value) - labels))

    timed(ms, forward_loss, feature_tensor, target_tensor)
    forward = statistics.median(timed(ms, forward_loss, feature_tensor, target_tensor)[1] for _ in range(6))
    segments = {}

    def measured(label, function):
        def wrapper(*args):
            value, seconds = timed(ms, function, *args)
            segments[label] = segments.get(label, 0) + seconds
            return value
        return wrapper

    diagnostic = []
    with (patch.object(reconstruction, "sample_basis", measured("hr_sampling_forward", reconstruction.sample_basis)),
          patch.object(reconstruction, "periodic_basis", measured("sin_cos_forward", reconstruction.periodic_basis)),
          patch.object(reconstruction, "combine_features", measured("fusion_forward", reconstruction.combine_features))):
        for _ in range(6):
            segments.clear()
            _, seconds = timed(ms, forward_loss, feature_tensor, target_tensor)
            diagnostic.append({**segments, "instrumented_forward": seconds})
    subphases = {label: statistics.median(row[label] for row in diagnostic) for label in diagnostic[0]}

    class TimedOptimizer:
        def __getattr__(self, name):
            return getattr(original_optimizer, name)

        def __call__(self, gradients):
            return measured("adam", original_optimizer)(gradients)

    updates = []
    trainer.grad_fn = measured("forward_backward_and_tensor_transfer", original_grad)
    trainer.optimizer = TimedOptimizer()
    try:
        for _ in range(6):
            segments.clear()
            start = time.perf_counter()
            update = trainer.update(features, target)
            wall = time.perf_counter() - start
            updates.append({
                **segments, "wall": wall, "outside_audited_update": wall - update["audited_update_seconds"],
                "ema_and_checks_residual": update["audited_update_seconds"] - sum(segments.values()),
            })
    finally:
        trainer.optimizer = original_optimizer
        trainer.grad_fn = original_grad
    medians = {label: statistics.median(row[label] for row in updates) for label in updates[0]}
    return {"step1501": first, "step1501_ema": ema_check, "forward_loss_seconds": forward,
            "staged_forward_seconds": subphases, "staged_update_seconds": medians,
            "backward_plus_ad_estimate_seconds": medians["forward_backward_and_tensor_transfer"] - forward}


def probe_teacher(ms, teacher, value, reference, mode):
    import numpy as np
    from drct_ms.models.convolution import MatmulConv2d

    if mode == "graph-teacher":
        alternate = ms.jit(teacher.forward_with_features, jit_level="O0")
    else:
        alternate = teacher.forward_with_features
    chunked = [(cell, cell.max_patch_bytes) for _, cell in teacher.cells_and_names()
               if isinstance(cell, MatmulConv2d) and cell.max_patch_bytes]
    try:
        if mode == "unchunked-teacher":
            for cell, _ in chunked:
                cell.max_patch_bytes = 0
        actual, cold = timed(ms, alternate, value)
        checks = []
        for output, expected in zip(actual, reference, strict=True):
            output = output.asnumpy()
            checks.append({"max_abs": float(np.max(np.abs(output - expected))),
                           "bitwise": bool(np.array_equal(output, expected)),
                           "allclose": bool(np.allclose(output, expected, atol=1e-4, rtol=1e-4))})
        if not all(row["allclose"] for row in checks):
            raise AssertionError("Teacher tensor parity failed")
        timed(ms, alternate, value)
        ms.runtime.reset_peak_memory_stats()
        seconds = [timed(ms, alternate, value)[1] for _ in range(10)]
        return {"cold_seconds": cold, "warm_p50_seconds": statistics.median(seconds), "parity": checks,
                "peak_allocated_bytes": ms.runtime.max_memory_allocated(),
                "peak_reserved_bytes": ms.runtime.max_memory_reserved()}
    finally:
        for cell, cap in chunked:
            cell.max_patch_bytes = cap


def probe_graph_heads(ms, trainers, features, target):
    import numpy as np

    input_tensor, labels = ms.Tensor(features), ms.Tensor(target)
    outcome = {}
    for name, trainer in trainers.items():
        trainer.model.set_train(True)
        (loss, grads), _ = timed(ms, trainer.grad_fn, input_tensor, labels)
        reference = [value.asnumpy() for value in (loss, *grads)]
        try:
            compiled = ms.jit(trainer.grad_fn, jit_level="O0")
            (loss, grads), cold = timed(ms, compiled, input_tensor, labels)
            actual = [value.asnumpy() for value in (loss, *grads)]
            matches = [bool(np.allclose(a, b, atol=1e-6, rtol=1e-4))
                       for a, b in zip(actual, reference, strict=True)]
            if not all(matches):
                raise AssertionError(f"GRAPH gradient parity failed for {matches.count(False)} tensors")
            outcome[name] = {"cold_seconds": cold, "allclose_tensors": len(matches),
                             "warm_p50_seconds": statistics.median(
                                 timed(ms, compiled, input_tensor, labels)[1] for _ in range(6))}
        except (RuntimeError, ValueError, TypeError, AssertionError) as exc:
            outcome[name] = {"error": str(exc)}
    return outcome


def kernel_trace(ms, teacher, value, trainers, output):
    from mindspore.profiler import AicoreMetrics, ExportType, ProfilerActivity, ProfilerLevel

    def paired_step():
        target, features = teacher.forward_with_features(value)
        features, target = features.asnumpy(), target.asnumpy()
        for trainer in trainers.values():
            trainer.update(features, target)

    for _ in range(5):
        paired_step()
    config = ms.profiler._ExperimentalConfig(
        profiler_level=ProfilerLevel.Level1, aic_metrics=AicoreMetrics.PipeUtilization,
        export_type=[ExportType.Text],
    )
    with ms.profiler.profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.NPU],
        schedule=ms.profiler.schedule(wait=0, warmup=0, active=2, repeat=1, skip_first=0),
        on_trace_ready=ms.profiler.tensorboard_trace_handler(str(output / "trace")),
        experimental_config=config,
    ) as profiler:
        for _ in range(2):
            paired_step()
            profiler.step()


def main():
    require_cloud_workspace()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.set_defaults(plan=PLAN)
    for key in ("resume", "dataset", "holdout-manifest", "parity-report", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--mode", choices=("phases", "graph-teacher", "unchunked-teacher", "trace", "graph-heads"), default="phases")
    args = parser.parse_args()
    args.batch = 4
    output = create_output(args.output)
    ms, teacher, trainers, _, config, restored = build(args, diagnostic=True)
    lr, hr = diagnostic_batch(args.dataset, config)
    value = ms.Tensor(lr, ms.float32)
    (target, features), _ = timed(ms, teacher.forward_with_features, value)
    target_np, features_np = target.asnumpy(), features.asnumpy()
    warm = statistics.median(timed(ms, teacher.forward_with_features, value)[1] for _ in range(6))
    result = {"environment": environment(ms, "pynative", BACKEND), "restored": restored,
              "mode": args.mode, "batch_sha256": batch_hash((lr, hr)), "baseline_teacher_p50_seconds": warm}
    if args.mode == "phases":
        phases = []
        for _ in range(6):
            feat, backbone = timed(ms, teacher.forward_lr_features, value)
            rgb, reconstruction = timed(ms, teacher.rgb_from_features, feat, value.dtype)
            start = time.perf_counter()
            feat.asnumpy()
            rgb.asnumpy()
            phases.append((backbone, reconstruction, time.perf_counter() - start))
        result["teacher_stage_p50_seconds"] = dict(zip(("backbone", "rgb_reconstruction", "device_to_host"),
                                                     map(statistics.median, zip(*phases)), strict=True))
        result["heads"] = {name: inspect_head(ms, trainer, features_np, target_np)
                           for name, trainer in trainers.items()}
    elif args.mode == "graph-heads":
        result["comparison"] = probe_graph_heads(ms, trainers, features_np, target_np)
    elif args.mode == "trace":
        kernel_trace(ms, teacher, value, trainers, output)
    else:
        try:
            result["comparison"] = probe_teacher(ms, teacher, value, (target_np, features_np), args.mode)
        except (RuntimeError, ValueError, TypeError, AssertionError) as exc:
            result["error"] = str(exc)
            write_json(output / "result.json", result)
            raise
    write_json(output / "result.json", result)


if __name__ == "__main__":
    main()
