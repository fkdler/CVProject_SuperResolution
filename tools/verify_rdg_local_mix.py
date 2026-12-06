"""Check RDG local mixing and zero-step parity on ModelArts Ascend."""

import argparse
import hashlib
from pathlib import Path

from tools.cloud_guard import require_cloud_workspace
from tools.experiment import OFFICIAL, environment, load_model, read_json, write_json


def check_components(ms, mode):
    import numpy as np
    from drct_ms.models.rdg_local_mix import NEIGHBORS, RDGLocalMix

    layer = RDGLocalMix(mode)
    source = np.arange(2 * 32 * 3 * 5, dtype=np.float32).reshape((2, 32, 3, 5))
    value = ms.Tensor(source)
    np.testing.assert_array_equal(layer(value).asnumpy(), source)
    expected = source.copy()
    weights = np.zeros(layer.weight.shape, dtype=np.float32)
    if mode == "channel":
        weights[1, 2, 3] = 2
        weights[3, 7, 0] = -3
        expected[:, 11] += source[:, 10] * 2
        expected[:, 24] -= source[:, 31] * 3
    else:
        weights[9] = np.arange(1, 9, dtype=np.float32)
        for (y, x), coefficient in zip(NEIGHBORS, weights[9], strict=True):
            padded = np.pad(source[:, 9], ((0, 0), (1, 1), (1, 1)), mode="reflect")
            expected[:, 9] += coefficient * padded[:, y:y + 3, x:x + 5]
    layer.weight.set_data(ms.Tensor(weights))
    actual = layer(value).asnumpy()
    np.testing.assert_array_equal(actual, expected)
    return {"max_abs_error": float(np.max(np.abs(actual - expected))), "weight_elements": weights.size}


def verify(args):
    import numpy as np
    from drct_ms.evaluation import file_sha256, input_from_bgr, read_bgr, reflect_pad_to_window
    from drct_ms.models.rdg_local_mix import RDG_MIX_INDEX

    ms, model, info = load_model(OFFICIAL, "pynative", 0, "matmul_chunked", rdg_local_mix=args.mode)
    from mindspore import ops

    manifest = args.dataset / "manifest.json"
    pair = next(row for row in read_json(manifest)["pairs"] if row["split"] == "valid" and row["id"] == "0879")
    path = args.dataset / pair["lr"]["file"]
    if file_sha256(path) != pair["lr"]["sha256"]:
        raise ValueError("Verification image failed its SHA-256 check")
    small = np.random.default_rng(0).random((1, 3, 29, 41), dtype=np.float32)
    report = {"mode": args.mode, "official_sha256": info["checkpoint_sha256"],
              "environment": environment(ms, "pynative", "matmul_chunked"),
              "parameter_elements": sum(p.size for p in model.trainable_params()),
              "parameter_tensors": len(model.trainable_params()), "outputs": {}}
    for name, image in (("synthetic_29x41", small), ("0879", input_from_bgr(read_bgr(path)))):
        padded, _ = reflect_pad_to_window(image, info["config"]["window_size"])
        result = model(ms.Tensor(padded)).asnumpy()
        if not np.isfinite(result).all():
            raise ValueError(f"Nonfinite output: {name}")
        report["outputs"][name] = {"input_sha256": hashlib.sha256(padded.tobytes()).hexdigest(),
                                   "output_sha256": hashlib.sha256(result.tobytes()).hexdigest(),
                                   "shape": list(result.shape)}
        del result
    if args.mode != "none":
        branch = model.layers[RDG_MIX_INDEX].local_mix
        if np.any(branch.weight.asnumpy()):
            raise ValueError("RDG residual must start at exact zero")
        report["components"] = check_components(ms, args.mode)

        def initial_loss(value):
            return ops.mean(ops.abs(model(value) - 0.25))

        inputs = ms.Tensor(reflect_pad_to_window(small, info["config"]["window_size"])[0])
        weights = ms.ParameterTuple((branch.weight,))
        _, (gradient,) = ms.value_and_grad(initial_loss, grad_position=None, weights=weights)(inputs)
        values = gradient.asnumpy()
        if not np.isfinite(values).all() or not np.any(values):
            raise ValueError("The zero-initialized mix must receive a finite nonzero gradient")
        report["gradient_max_abs"] = float(np.max(np.abs(values)))
    write_json(args.output, report)


def main():
    require_cloud_workspace()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("none", "channel", "spatial"), required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    verify(parser.parse_args())


if __name__ == "__main__":
    main()
