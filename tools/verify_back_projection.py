"""Generate a pinned BasicSR oracle and independently verify the MindSpore operator."""

import argparse
import json
from pathlib import Path
import runpy

from tools.cloud_guard import require_cloud_workspace


def main():
    require_cloud_workspace()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("reference", "ascend"))
    parser.add_argument("fixture", type=Path)
    args = parser.parse_args()
    if not args.fixture.resolve().is_relative_to(Path("/home/ma-user/work")):
        raise ValueError("Keep the reference artifact in work storage")
    import numpy as np

    if args.mode == "reference":
        from tools.reference_loader import checked_source
        import torch

        source = checked_source("reference/BasicSR/basicsr/utils/matlab_functions.py")
        resize = runpy.run_path(str(source))["imresize"]
        value = np.random.default_rng(19).random((3, 20, 28), dtype=np.float32)
        expected = resize(torch.from_numpy(value), 0.25, antialiasing=True).numpy()
        np.savez(args.fixture, hr=value[None], lr=expected[None])
        return

    from drct_ms.runtime import configure_ascend
    ms = configure_ascend()
    from mindspore import ops
    from drct_ms.back_projection import BicubicX4, interval_error

    with np.load(args.fixture, allow_pickle=False) as fixture:
        image = ms.Tensor(fixture["hr"])
        expected = fixture["lr"]
    operator = BicubicX4(*expected.shape[-2:])
    actual = operator.downsample(image)
    max_abs = float(np.max(np.abs(actual.asnumpy() - expected)))
    residual = ms.Tensor(np.random.default_rng(20).normal(size=expected.shape).astype(np.float32))
    lhs = float(ops.sum(actual * residual).asnumpy())
    rhs = float(ops.sum(image * operator.adjoint(residual)).asnumpy())
    observed = ms.Tensor(np.rint(255 * expected) / 255, ms.float32)
    initial = image + 0.08
    correction = {}
    for mode in ("baseline", "center1", "center4", "interval4"):
        candidate = operator.correct(initial, observed, mode)
        error = observed - operator.downsample(candidate)
        correction[mode] = {
            "center_mse": float(ops.mean(error**2).asnumpy()),
            "interval_mse": float(ops.mean(interval_error(error, observed)**2).asnumpy()),
        }
    check_bounds = interval_error(ms.Tensor([0.1, -0.1, 0.001], ms.float32),
                                  ms.Tensor([0, 1, 0.5], ms.float32))
    assert np.array_equal(check_bounds.asnumpy(), np.zeros(3, dtype=np.float32))
    assert max_abs < 2e-6 and abs(lhs - rhs) < 2e-5
    assert correction["center4"]["center_mse"] < correction["center1"]["center_mse"] < correction["baseline"]["center_mse"]
    assert correction["interval4"]["interval_mse"] < correction["baseline"]["interval_mse"]
    print(json.dumps({"passed": True, "basic_sr_max_abs": max_abs, "adjoint_dot_abs": abs(lhs - rhs),
                      "shape_hr": list(image.shape), "correction": correction}, indent=2))


if __name__ == "__main__":
    main()
