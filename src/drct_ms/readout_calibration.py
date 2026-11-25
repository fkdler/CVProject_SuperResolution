"""Apply an audited achromatic calibration to the existing reconstruction convolution."""

import json

from .runtime import require_cloud_workspace

require_cloud_workspace()

import mindspore as ms
import numpy as np

from .evaluation import file_sha256


def apply_readout_calibration(model, path, mode, checkpoint_sha256, conv_backend):
    calibration = json.loads(path.read_text(encoding="utf-8"))
    if (calibration["kind"] != "luminance_readout_ridge" or calibration["base_sha256"] != checkpoint_sha256
            or calibration["conv_backend"] != conv_backend or model.conv_last.weight.shape != (3, 64, 3, 3)
            or model.img_range != 1.0):
        raise ValueError("Readout calibration does not match the original ×4 checkpoint and convolution")
    kernel = np.asarray(calibration["variants"][mode]["kernel"], dtype=np.float32)
    bias = np.float32(calibration["variants"][mode]["bias"])
    if kernel.shape != (576,) or not np.isfinite(kernel).all() or not np.isfinite(bias):
        raise ValueError("Expected a finite 64×3×3 correction and scalar bias")
    layer = model.conv_last
    layer.weight.set_data(layer.weight + ms.Tensor(kernel.reshape((1, 64, 3, 3))))
    layer.bias.set_data(layer.bias + float(bias))
    return {"mode": mode, "sha256": file_sha256(path), "training_dataset_sha256": calibration["dataset_manifest_sha256"]}
