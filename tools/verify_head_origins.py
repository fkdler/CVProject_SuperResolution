"""Cloud-only Stage6 grouped-window geometry, alignment and gradient checks."""

import argparse
from pathlib import Path

from tools.cloud_guard import ROOT, require_cloud_workspace
from tools.experiment import (OFFICIAL, create_output, environment, load_model,
                              read_json, source_hashes, write_json)
from tools.verify_alignment import errors, trace_network


def check(report, name, actual, expected, atol, rtol):
    import numpy as np

    report[name] = {**errors(actual, expected), "atol": atol, "rtol": rtol,
                    "passed": bool(np.allclose(actual, expected, atol=atol, rtol=rtol))}


def parameter_hashes(model):
    import hashlib

    return {name: hashlib.sha256(p.asnumpy().tobytes()).hexdigest()
            for name, p in model.parameters_dict().items()}


def geometry(ms, report):
    import numpy as np
    from drct_ms.models.drct import SwinTransformerBlock

    # Identity V/output, zero Q/K and bias give the exact average of visible pixels.
    # Coordinate labels below use clipped spatial intervals, independent of roll/mask.
    h, w = 4, 6
    values = np.random.default_rng(6).random((2, h, w, 2), dtype=np.float32)
    for base in (0, 1):
        block = SwinTransformerBlock(2, (4, 4), 2, window_size=2, shift_size=base,
                                     head_origins="half_shift")
        block.set_train(False)
        weight = np.zeros((6, 2), dtype=np.float32)
        weight[4:] = np.eye(2)
        for dense, matrix in ((block.attn.qkv, weight), (block.attn.proj, np.eye(2))):
            dense.weight.set_data(ms.Tensor(matrix, ms.float32))
            dense.bias.set_data(ms.Tensor(np.zeros(matrix.shape[0], np.float32)))
        expected = np.empty_like(values)
        for head, shift in enumerate((base, 1 - base)):
            for y in range(h):
                top = (y - shift) // 2 * 2 + shift
                for x in range(w):
                    left = (x - shift) // 2 * 2 + shift
                    region = values[:, max(0, top):top+2, max(0, left):left+2, head]
                    expected[:, y, x, head] = region.mean(axis=(1, 2))
        actual = block.grouped_attention(ms.Tensor(values), (h, w)).asnumpy()
        check(report, f"geometry_shift_{base}", actual, expected, 2e-6, 0)


def gradients(ms, model, x, probe):
    weights = model.trainable_params()

    def objective(image):
        return (model(image) * probe).mean()

    dx, dw = ms.grad(objective, grad_position=0, weights=ms.ParameterTuple(weights))(x)
    return {"input": dx.asnumpy(), **{p.name: g.asnumpy() for p, g in zip(weights, dw, strict=True)}}


def main():
    require_cloud_workspace()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = create_output(args.output)
    import numpy as np
    from drct_ms.evaluation import reflect_pad_to_window, unpad_output, file_sha256

    plan = read_json(ROOT / "configs/stage6_01_head_origins.json")
    ms, baseline, info = load_model(OFFICIAL, "pynative", 0)
    report = {"environment": environment(ms, "pynative"), "checkpoint": info["checkpoint_sha256"],
              "sources": source_hashes(), "validator_sha256": file_sha256(Path(__file__)),
              "trace_sha256": file_sha256(ROOT / "tools/verify_alignment.py"), "checks": {}}
    checks = report["checks"]
    baseline_hashes = parameter_hashes(baseline)
    geometry(ms, checks)
    rng = np.random.default_rng(6)
    padded, size = reflect_pad_to_window(rng.random((1, 3, 29, 41), dtype=np.float32))
    x = ms.Tensor(padded)
    expected = baseline(x).asnumpy()
    trace = trace_network(baseline, x)
    probe = ms.Tensor(rng.uniform(-1, 1, expected.shape).astype(np.float32))
    reference_gradients = gradients(ms, baseline, x, probe)
    checks["baseline_after_backward"] = {"passed": parameter_hashes(baseline) == baseline_hashes}
    del baseline
    for mode in ("same", plan["head_origins"]):
        _, model, _ = load_model(OFFICIAL, "pynative", 0, head_origins=mode)
        params = model.trainable_params()
        count = sum(p.size for p in params)
        hashes = parameter_hashes(model)
        differences = sorted(name for name in hashes.keys() | baseline_hashes.keys()
                             if hashes.get(name) != baseline_hashes.get(name))
        checks[f"{mode}_parameters"] = {"tensors": len(params), "elements": count,
            "different_names_or_values": differences,
            "passed": len(params) == 916 and count == 27580719 and not differences}
        prediction = model(x).asnumpy()
        if mode == "same":
            for name, value in trace_network(model, x).items():
                check(checks, name, value, trace[name], 1e-4, 1e-4)
            check(checks, "full_output", prediction, expected, 1e-4, 1e-4)
            check(checks, "unpadded_output", unpad_output(prediction, size),
                  unpad_output(expected, size), 1e-4, 1e-4)
            actual = gradients(ms, model, x, probe)
            if actual.keys() != reference_gradients.keys():
                raise ValueError("Gradient names differ")
            for name, value in actual.items():
                check(checks, "grad/" + name, value, reference_gradients[name], 1e-7, 1e-3)
        else:
            checks["candidate_forward"] = {"passed": prediction.shape == expected.shape
                                            and bool(np.isfinite(prediction).all())
                                            and not np.array_equal(prediction, expected)}
        del model, params
    report["passed"] = all(item["passed"] for item in checks.values())
    write_json(output / "report.json", report)
    if not report["passed"]:
        raise RuntimeError("Stage6 alignment failed; inspect report.json")


if __name__ == "__main__":
    main()
