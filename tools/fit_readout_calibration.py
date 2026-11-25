"""Fit a regularized luminance correction of the existing DRCT-L output convolution."""

import argparse
from pathlib import Path
import time

from tools.cloud_guard import require_cloud_workspace
from tools.experiment import (DATASET, OFFICIAL, PLAN, batch_hash, create_output, div2k_dataset, environment,
                              load_model, read_json, source_hashes, write_json)

CROPS = 64
ROWS_PER_CROP = 2048
RIDGE_FRACTION = 0.02
BACKEND = "matmul_chunked"


def sampled_patches(hidden, indices):
    from mindspore import ops

    channels, height, width = hidden.shape[1:]
    features = hidden.reshape((channels, height * width))
    taps = [ops.gather(features, indices + row * width + column, 1)
            for row in (-1, 0, 1) for column in (-1, 0, 1)]
    return ops.transpose(ops.stack(taps, axis=1), (2, 0, 1)).reshape((-1, channels * 9))


def main():
    require_cloud_workspace()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import numpy as np
    from drct_ms.evaluation import file_sha256

    plan = read_json(PLAN)
    config = plan["training"]
    dataset = div2k_dataset(DATASET, plan)
    ms, model, checkpoint = load_model(OFFICIAL, config["mode"], config["seed"], BACKEND)
    from mindspore import ops

    output = create_output(args.output)
    rng = np.random.default_rng(26)
    luma = ms.Tensor(np.array([65.481, 128.553, 24.966], dtype=np.float32).reshape((3, 1)) / 219)
    gram = np.zeros((576, 576), dtype=np.float64)
    rhs = np.zeros(576, dtype=np.float64)
    sum_x = np.zeros(576, dtype=np.float64)
    sum_target = sum_sq = 0.0
    audit = []
    max_readout_mismatch = None
    started = time.perf_counter()
    for step in range(CROPS):
        lr, hr, samples = dataset.batch(step, config)
        base, lr_features = model.forward_with_features(ms.Tensor(lr, ms.float32))
        hidden = model.upsample(lr_features)
        height, width = base.shape[-2:]
        # Exclude artificial crop edges from the fitted readout, sampling all HR subpixel positions.
        spatial = rng.choice((height - 16) * (width - 16), ROWS_PER_CROP, replace=False)
        row, col = np.divmod(spatial, width - 16)
        indices = ms.Tensor(((row + 8) * width + col + 8).astype(np.int32))
        x = sampled_patches(hidden, indices)
        if step == 0:
            readout = ops.matmul(x, ops.transpose(model.conv_last.weight.reshape((3, -1)), (1, 0))) + model.conv_last.bias
            expected = ops.transpose(ops.gather((base - model.mean).reshape((3, -1)), indices, 1), (1, 0))
            max_readout_mismatch = float(np.max(np.abs(readout.asnumpy() - expected.asnumpy())))
            if max_readout_mismatch > 1e-5:
                raise AssertionError("Sampled design and existing OIHW readout disagree")
        delta = ops.transpose(ops.gather((ms.Tensor(hr, ms.float32) - base).reshape((3, -1)), indices, 1), (1, 0))
        target = ops.matmul(delta, luma)
        xt = ops.transpose(x, (1, 0))
        gram += ops.matmul(xt, x).asnumpy()
        rhs += ops.matmul(xt, target).asnumpy()[:, 0]
        sum_x += x.sum(axis=0).asnumpy()
        sum_target += float(target.sum().asnumpy())
        sum_sq += float((target**2).sum().asnumpy())
        audit.append({"step": step, "batch_sha256": batch_hash((lr, hr)), "samples": samples})
        if (step + 1) % 16 == 0:
            print(f"Accumulated {step + 1} of {CROPS} training crops", flush=True)

    count = CROPS * ROWS_PER_CROP
    gram -= np.outer(sum_x, sum_x) / count
    rhs -= sum_x * sum_target / count
    centered_sse = sum_sq - sum_target**2 / count
    variants = {}
    for mode, feature_ids in (("point", np.arange(64) * 9 + 4), ("spatial", np.arange(576))):
        cov = gram[np.ix_(feature_ids, feature_ids)]
        cross = rhs[feature_ids]
        penalty = RIDGE_FRACTION * np.trace(cov) / len(feature_ids)
        coeff = np.linalg.solve(cov + np.eye(len(feature_ids)) * penalty, cross)
        kernel = np.zeros(576, dtype=np.float64)
        kernel[feature_ids] = coeff
        bias = (sum_target - sum_x @ kernel) / count
        mse = (centered_sse - 2 * coeff @ cross + coeff @ cov @ coeff) / count
        if not 0 <= mse <= sum_sq / count or not np.isfinite(kernel).all():
            raise FloatingPointError("Regularized readout fit produced an invalid training residual")
        variants[mode] = {"kernel": kernel.tolist(), "bias": float(bias), "ridge_penalty": float(penalty),
                          "train_mse": float(mse), "kernel_l2": float(np.linalg.norm(kernel))}
    calibration = {"kind": "luminance_readout_ridge", "base_sha256": checkpoint["checkpoint_sha256"],
                   "conv_backend": BACKEND, "dataset_manifest_sha256": dataset.manifest_sha256,
                   "variants": variants}
    path = output / "calibration.json"
    write_json(path, calibration)
    write_json(output / "report.json", {
        "calibration_sha256": file_sha256(path), "plan": plan, "source_sha256": source_hashes(),
        "fitter_sha256": file_sha256(Path(__file__)), "ridge_fraction": RIDGE_FRACTION,
        "dataset_manifest_sha256": dataset.manifest_sha256, "base_sha256": checkpoint["checkpoint_sha256"],
        "environment": environment(ms, config["mode"], BACKEND), "train_ids": dataset.train_ids,
        "sampled_pixels": count, "crops": CROPS, "pixels_per_crop": ROWS_PER_CROP,
        "sampled_readout_max_abs": max_readout_mismatch, "train_mse_before": sum_sq / count,
        "variants": {mode: {k: v for k, v in info.items() if k != "kernel"} for mode, info in variants.items()},
        "fit_seconds": time.perf_counter() - started, "sampler": audit,
    })


if __name__ == "__main__":
    main()
