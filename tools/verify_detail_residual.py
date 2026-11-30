"""Verify zero-step DRCT residual parity and local filtering on one Ascend device."""

import argparse
import hashlib
from pathlib import Path

from tools.cloud_guard import require_cloud_workspace
from tools.experiment import OFFICIAL, environment, load_model, read_json, write_json


def verify(args):
    import numpy as np

    from drct_ms.evaluation import file_sha256, input_from_bgr, read_bgr, reflect_pad_to_window

    plan = read_json(args.plan)
    mode = plan.get("detail_residual", "none")
    ms, model, info = load_model(OFFICIAL, "pynative", plan["training"]["seed"], "matmul_chunked",
                                 detail_residual=mode)
    from mindspore import ops

    manifest = args.dataset / "manifest.json"
    pair = next(row for row in read_json(manifest)["pairs"] if row["split"] == "valid" and row["id"] == "0801")
    lr = args.dataset / pair["lr"]["file"]
    if file_sha256(lr) != pair["lr"]["sha256"]:
        raise ValueError("Unexpected diagnostic image contents")
    rng = np.random.default_rng(0)
    real = input_from_bgr(read_bgr(lr))
    small = rng.random((1, 3, 29, 41), dtype=np.float32)
    ins = {"0801": real, "synthetic_29x41": small}
    report = {
        "mode": mode, "official_ema_sha256": info["checkpoint_sha256"],
        "dataset_manifest_sha256": file_sha256(manifest),
        "environment": environment(ms, "pynative", "matmul_chunked"),
        "parameter_tensors": len(model.trainable_params()),
        "parameter_elements": sum(p.size for p in model.trainable_params()),
        "outputs": {},
    }
    for name, value in ins.items():
        padded, _ = reflect_pad_to_window(value, info["config"]["window_size"])
        result = model(ms.Tensor(padded)).asnumpy()
        if not np.isfinite(result).all():
            raise FloatingPointError(f"Nonfinite initialization output: {name}")
        report["outputs"][name] = {
            "input_shape": list(value.shape),
            "input_sha256": hashlib.sha256(value.tobytes()).hexdigest(),
            "output_sha256": hashlib.sha256(result.tobytes()).hexdigest(),
            "shape": list(result.shape),
        }
        del result

    branch = model.detail_residual
    if branch is not None:
        local = rng.uniform(-1, 1, (2, model.embed_dim, 4, 7)).astype(np.float32)
        local[:, 0] = 0.25
        weights = branch.depthwise.asnumpy()
        padded = np.pad(local.astype(np.float64), ((0, 0), (0, 0), (1, 1), (1, 1)), mode="reflect")
        views = np.stack([padded[:, :, row:row + 4, col:col + 7]
                          for row in range(3) for col in range(3)])
        expected_input = local - views.mean(axis=0) if mode == "highpass" else local
        actual_input = branch.branch_input(ms.Tensor(local)).asnumpy()
        if mode == "highpass" and np.max(np.abs(actual_input[:, 0])) > 1e-7:
            raise ValueError("High-pass filter has a nonzero response to a constant feature")
        np.testing.assert_allclose(actual_input, expected_input, atol=2e-6, rtol=0)
        filtered = branch.depthwise_filter(ms.Tensor(local)).asnumpy()
        np.testing.assert_allclose(filtered, (views * weights[:, None, :, None, None]).sum(axis=0),
                                   atol=3e-6, rtol=0)
        if not np.count_nonzero(weights) or np.count_nonzero(branch.projection.asnumpy()):
            raise ValueError("New branch initialization differs from the experiment")
        parameters = ms.ParameterTuple((branch.projection, branch.depthwise))

        def initial_loss(value):
            return ops.mean(ops.abs(model(value) - 0.25))

        step_input = ms.Tensor(reflect_pad_to_window(small, info["config"]["window_size"])[0])
        _, gradients = ms.value_and_grad(initial_loss, grad_position=None, weights=parameters)(step_input)
        projected, depthwise = (grad.asnumpy() for grad in gradients)
        if not np.isfinite(projected).all() or not np.any(projected) or np.count_nonzero(depthwise):
            raise ValueError("First gradient must reach the zero projection with depthwise blocked by that projection")
        report["branch"] = {
            "depthwise_init_sha256": hashlib.sha256(weights.tobytes()).hexdigest(),
            "projection_gradient_max_abs": float(np.max(np.abs(projected))),
            "depthwise_gradient_nonzero": int(np.count_nonzero(depthwise)),
            "branch_input_max_abs_error": float(np.max(np.abs(actual_input - expected_input))),
        }
    write_json(args.output, report)


def main():
    require_cloud_workspace()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    verify(parser.parse_args())


if __name__ == "__main__":
    main()
