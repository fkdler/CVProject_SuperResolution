"""Verify single-site overlapping attention on the ModelArts Ascend runtime."""

import argparse
import hashlib
from pathlib import Path

from tools.cloud_guard import require_cloud_workspace
from tools.experiment import OFFICIAL, environment, load_model, read_json, write_json


def visibility(ms):
    import numpy as np

    from drct_ms.models.overlap_attention import OverlapAttentionResidual, relative_context_index
    from drct_ms.models.primitives import window_reverse

    height, width, window, halo, dim = 6, 8, 2, 1, 16
    packed = np.zeros((2, height, width, dim * 3), dtype=np.float32)
    packed[0, 1, 2, 2 * dim:] = 36
    packed[1, 0, -1, 2 * dim:] = 18
    out = {}
    for mode in ("same_window", "overlap"):
        layer = OverlapAttentionResidual(dim, window, mode, halo=halo, heads=1, head_dim=dim)
        windows = layer.attended_features(ms.Tensor(packed)).reshape((-1, window, window, dim))
        result = window_reverse(windows, window, height, width).asnumpy()
        expected = np.empty_like(result)
        radius = halo if mode == "overlap" else 0
        for top in range(0, height, window):
            for left in range(0, width, window):
                context = packed[:, max(0, top - radius):top + window + radius,
                                 max(0, left - radius):left + window + radius, 2 * dim:]
                expected[:, top:top + window, left:left + window] = context.mean(axis=(1, 2), keepdims=True)
        np.testing.assert_allclose(result, expected, atol=2e-5, rtol=0)
        if result[0, -1, -1, 0] or result[1, 0, 0, 0]:
            raise AssertionError("Out-of-bounds halo or batch data leaked into the query window")
        out[mode] = {
            "query_before_boundary": float(result[0, 1, 1, 0]),
            "query_after_boundary": float(result[0, 1, 2, 0]),
            "max_abs_error": float(np.max(np.abs(result - expected))),
        }
    if out["same_window"]["query_before_boundary"] != 0 or out["overlap"]["query_before_boundary"] <= 0:
        raise AssertionError("Expected a strictly cross-window impulse only in the overlap arm")

    index = relative_context_index(window, halo)
    context_side = window + 2 * halo
    side = 2 * (window - 1 + halo) + 1
    for qrow in range(window):
        for qcol in range(window):
            for krow in range(-halo, window + halo):
                for kcol in range(-halo, window + halo):
                    offset = int(index[qrow * window + qcol, (krow + halo) * context_side + kcol + halo])
                    if (offset // side - side // 2, offset % side - side // 2) != (qrow - krow, qcol - kcol):
                        raise AssertionError("Wrong relative context coordinates")
    return out


def verify(args):
    import numpy as np

    from drct_ms.evaluation import file_sha256, input_from_bgr, read_bgr, reflect_pad_to_window

    plan = read_json(args.plan)
    mode = plan.get("overlap_attention", "none")
    ms, model, info = load_model(args.checkpoint, "pynative", plan["training"]["seed"], "matmul_chunked",
                                 overlap_attention=mode)
    from mindspore import ops

    def digest(value):
        return hashlib.sha256(value.tobytes()).hexdigest()

    manifest = args.dataset / "manifest.json"
    pair = next(row for row in read_json(manifest)["pairs"] if row["split"] == "valid" and row["id"] == "0879")
    path = args.dataset / pair["lr"]["file"]
    if file_sha256(path) != pair["lr"]["sha256"]:
        raise ValueError("Verification image differs from the fixed validation manifest")
    rng = np.random.default_rng(0)
    small = rng.random((1, 3, 29, 41), dtype=np.float32)
    inputs = {"0879": input_from_bgr(read_bgr(path)), "synthetic_29x41": small}
    if info["kind"] == "experiment_ema":
        if info["step"] != 2 or info["identity"]["dataset_manifest_sha256"] != file_sha256(manifest):
            raise ValueError("Expected the step-two smoke EMA and its matching dataset")
        inputs = {"synthetic_29x41": small}

    report = {
        "mode": mode,
        "checkpoint_sha256": info["checkpoint_sha256"],
        "checkpoint_kind": info["kind"],
        "dataset_manifest_sha256": file_sha256(manifest),
        "environment": environment(ms, "pynative", "matmul_chunked"),
        "parameter_tensors": len(model.trainable_params()),
        "parameter_elements": sum(p.size for p in model.trainable_params()),
        "outputs": {},
    }
    if args.check_visibility:
        report["visibility"] = visibility(ms)
    for name, value in inputs.items():
        padded, _ = reflect_pad_to_window(value, info["config"]["window_size"])
        result = model(ms.Tensor(padded)).asnumpy()
        if not np.isfinite(result).all():
            raise FloatingPointError(f"Nonfinite output: {name}")
        report["outputs"][name] = {"input_shape": list(value.shape), "input_sha256": digest(value),
                                   "output_shape": list(result.shape), "output_sha256": digest(result)}
        del result

    branch = model.overlap_attention
    if branch is not None:
        weight = {name: getattr(branch, name).asnumpy() for name in ("qkv", "relative_bias", "projection")}
        if any(not np.isfinite(value).all() for value in weight.values()):
            raise ValueError("Nonfinite branch parameter")
        report["branch"] = {
            "parameter_sha256": {name: digest(value) for name, value in weight.items()},
            "nonzero_elements": {name: int(np.count_nonzero(value)) for name, value in weight.items()},
        }
        if info["kind"] == "official_conversion":
            if not np.any(weight["qkv"]) or np.any(weight["projection"]) or np.any(weight["relative_bias"]):
                raise ValueError("Wrong branch initialization")
            parameters = ms.ParameterTuple((branch.projection, branch.qkv, branch.relative_bias))

            def initial_loss(value):
                return ops.mean(ops.abs(model(value) - 0.25))

            step_input = ms.Tensor(reflect_pad_to_window(small, info["config"]["window_size"])[0])
            _, gradients = ms.value_and_grad(initial_loss, grad_position=None, weights=parameters)(step_input)
            projected, qkv, relative = (grad.asnumpy() for grad in gradients)
            if not np.isfinite(projected).all() or not np.any(projected) or np.any(qkv) or np.any(relative):
                raise ValueError("Expected only the zero projection to receive a nonzero gradient initially")
            report["branch"]["projection_gradient_max_abs"] = float(np.max(np.abs(projected)))
        elif not np.any(weight["projection"]) or not np.any(weight["relative_bias"]):
            raise ValueError("Step-two EMA did not record a trained projection and relative bias")

    write_json(args.output, report)


def main():
    require_cloud_workspace()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=OFFICIAL)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--check-visibility", action="store_true")
    verify(parser.parse_args())


if __name__ == "__main__":
    main()
