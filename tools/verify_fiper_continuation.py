"""Check the Stage A entry point against its original execution on Ascend."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

from tools.cloud_guard import require_cloud_workspace
from tools.experiment import read_json, write_json
from tools.study_fiper_direct import PLAN


def check_sampler(ms, plan):
    import numpy as np
    from drct_ms.models import fiper_reconstruction as original
    from drct_ms.models.fiper_training import FIPERStageATrainingHead

    for side, band in ((256, 1), (128, 2)):
        for tap, (indices, weights) in enumerate(original.cubic_axis(side, 256, band, 0, 256)):
            if not np.all(weights.asnumpy() == float(tap == 1)):
                raise AssertionError("Bicubic taps are not one-hot")
            if tap == 1 and not np.array_equal(indices.asnumpy(), np.arange(256) % side):
                raise AssertionError("Integer-coordinate index mapping differs")

    head = FIPERStageATrainingHead("factorized", **plan["architecture"], chunk_rows=0)
    rng = np.random.default_rng(17)
    route_checks = {}
    for name, height, width, start, stop, training, expected_calls in (
        ("full_training", 256, 256, 0, 256, True, 0),
        ("full_eval", 256, 256, 0, 256, False, 2),
        ("rectangular", 64, 128, 0, 64, True, 2),
        ("strip", 256, 256, 64, 128, True, 2),
    ):
        head.set_train(training)
        hr = ms.Tensor(rng.normal(0, 0.1, (1, head.coefficient_width, height, width)).astype(np.float32))
        fields = tuple(ms.Tensor(rng.normal(0, 0.1, (1, head.basis_channels, height // band, width // band))
                                 .astype(np.float32)) for band in (1, 2))
        baseline = original.FIPERDirectHead.decode_rows(head, hr, fields, start, stop).asnumpy()
        with patch.object(original, "sample_basis", wraps=original.sample_basis) as sampled:
            actual = head.decode_rows(hr, fields, start, stop).asnumpy()
        if sampled.call_count != expected_calls or not np.array_equal(baseline, actual):
            raise AssertionError(f"Sampler route or output differs for {name}")
        route_checks[name] = {"bicubic_calls": sampled.call_count, "output_exact": True}
    return route_checks


def array_error(expected, actual):
    import numpy as np

    if expected.shape != actual.shape or expected.dtype != actual.dtype or not np.isfinite(actual).all():
        raise AssertionError("Tensor shape, dtype, or finiteness differs")
    delta = actual.astype(np.float64) - expected.astype(np.float64)
    return float(np.max(np.abs(delta))), float(np.sum(delta**2)), float(np.sum(expected.astype(np.float64)**2))


def compare(root):
    import numpy as np
    from drct_ms.checkpoint import sha256
    from drct_ms.runtime import configure_ascend

    ms = configure_ascend("pynative", 0)
    dirs = (root / "reference", root / "optimized")
    ref, opt = (read_json(directory / "report.json") for directory in dirs)
    for key in ("identity", "training", "resumed", "frozen_teacher_sha256", "fixed_samples", "environment"):
        if ref[key] != opt[key]:
            raise AssertionError(f"Comparison differs in {key}")
    if ref["execution"]["prefetch_batches"] != 0 or opt["execution"]["prefetch_batches"] != 1:
        raise AssertionError("Expected serial reference and one-batch prefetch")
    if ref["execution"]["source_sha256"] != opt["execution"]["source_sha256"]:
        raise AssertionError("Execution sources differ between validation runs")
    start, end = 1500, 1518
    if any((r["start_step"], r["completed_steps"], r["paired_crops"]) != (start, end, 72) for r in (ref, opt)):
        raise AssertionError("Expected the first 18 updates of the formal crop stream")
    streams = [[json.loads(line) for line in (directory / "train.jsonl").read_text().splitlines()]
               for directory in dirs]
    for step, (before, after) in enumerate(zip(*streams, strict=True), start + 1):
        samples = after["samples"]
        if (before["step"] != step or after["step"] != step or before["samples"] != samples
                or before["batch_sha256"] != after["batch_sha256"]
                or [item["global_sample"] for item in samples] != list(range(4 * (step - 1), 4 * step))):
            raise AssertionError("Augmentation, batch hash or sample order differs")
    if len(streams[0]) != end - start:
        raise AssertionError("Incomplete validation stream")

    results = {}
    with (np.load(dirs[0] / "first-batch.npz") as before, np.load(dirs[1] / "first-batch.npz") as after):
        if set(before.files) != set(after.files):
            raise AssertionError("First-batch tensor keys differ")
        for key in ("teacher.features", "teacher.rgb"):
            if not np.array_equal(before[key], after[key]):
                raise AssertionError(f"Teacher probe differs at {key}")
        for name in ("concat", "factorized"):
            absolute = {key: array_error(before[f"{name}.{key}"], after[f"{name}.{key}"])[0]
                        for key in ("output", "loss")}
            gradients = [array_error(before[key], after[key]) for key in before.files if key.startswith(f"{name}.grad.")]
            gradient_max = max(diff[0] for diff in gradients)
            gradient_rel = (sum(diff[1] for diff in gradients) / max(sum(diff[2] for diff in gradients), 1e-30))**0.5
            if len(gradients) != 72 or gradient_rel > 1e-3 or gradient_max > 1e-6 or max(absolute.values()) > 1e-5:
                raise AssertionError(f"First-batch parity failed for {name}")

            states = []
            for directory, report in zip(dirs, (ref, opt), strict=True):
                if report["resumed"][name]["state_tensors_exactly_restored"] != 291:
                    raise AssertionError(f"Incomplete restoration for {name}")
                artifact = report["artifacts"][name]["verified_restore"]
                path = directory / f"{name}_state.ckpt"
                if artifact["state_tensors_exactly_restored"] != 291 or artifact["checkpoint_sha256"] != sha256(path):
                    raise AssertionError(f"Saved state differs for {name}")
                for step in (start + 1, end):
                    ema = report["ema_audit"]["observed_updates"][str(step)][name]
                    if ema["tensors_checked"] != 72 or ema["max_abs_error_post_optimizer"] > 2e-7:
                        raise AssertionError(f"EMA recurrence differs at {step} for {name}")
                states.append(ms.load_checkpoint(str(path)))
            a, b = states
            if a.keys() != b.keys() or len(a) != 291:
                raise AssertionError("Saved training state keys differ")
            bounds = {"model.": 0.0, "optimizer.": 0.0, "ema.": 0.0}
            integers = 0
            for key, left in a.items():
                x, y = left.asnumpy(), b[key].asnumpy()
                delta, _, _ = array_error(x, y)
                prefix = key.partition(".")[0] + "."
                if np.issubdtype(x.dtype, np.integer):
                    integers += 1
                    if delta:
                        raise AssertionError(f"Integer state changed at {name}/{key}")
                bounds[prefix] = max(bounds[prefix], delta)
                if delta > 1e-5:
                    raise AssertionError(f"State drift exceeded 1e-5 at {name}/{key}: {delta}")
            losses = max(abs(r["variants"][name]["loss_l1"] - o["variants"][name]["loss_l1"])
                         for r, o in zip(*streams, strict=True))
            if losses > 1e-5 or not integers:
                raise AssertionError(f"Training loss or optimizer counters differ for {name}")
            results[name] = {"first_max_abs": absolute, "gradient_tensors": len(gradients),
                             "gradient_max_abs": gradient_max, "gradient_relative_l2": gradient_rel,
                             "path_loss_max_abs": losses, "end_state_tensors": len(a),
                             "integer_states_exact": integers, "state_max_abs": bounds}
    route_checks = check_sampler(ms, read_json(PLAN))
    write_json(root / "parity.json", {"passed": True, "steps": [start + 1, end], "matched_crops": 72,
                                     "teacher_exact": True, "routes": route_checks, "heads": results,
                                     "execution_source_sha256": opt["execution"]["source_sha256"]})


def main():
    require_cloud_workspace()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    compare(parser.parse_args().root)


if __name__ == "__main__":
    main()
