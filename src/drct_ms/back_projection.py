"""Bicubic ×4 forward and adjoint operators for inference-time data consistency."""

from .runtime import require_cloud_workspace

require_cloud_workspace()

import mindspore as ms
from mindspore import ops

PROJECTION_MODES = {"baseline": (0, False), "center1": (1, False),
                    "center4": (4, False), "interval4": (4, True)}


def _cubic(distance):
    distance = abs(distance)
    if distance <= 1:
        return (1.5 * distance - 2.5) * distance**2 + 1
    return ((-0.5 * distance + 2.5) * distance - 4) * distance + 2


def _axis_matrix(low_length):
    high_length = low_length * 4
    taps = range(-6, 10)
    # The half-pixel center lies at 4*i+1.5. The antialiasing kernel has radius 8.
    weights = [_cubic((offset - 1.5) / 4) for offset in taps]
    denominator = sum(weights)
    rows = []
    for index in range(low_length):
        row = [0.0] * high_length
        for offset, weight in zip(taps, weights, strict=True):
            column = (4 * index + offset) % (2 * high_length)
            if column >= high_length:
                column = 2 * high_length - 1 - column
            row[column] += weight / denominator
        rows.append(row)
    return ms.Tensor(rows, ms.float32)


def _apply_width(image, matrix):
    batch, channels, height, width = image.shape
    return ops.matmul(image.reshape((-1, width)), matrix).reshape((batch, channels, height, matrix.shape[1]))


def _separable(image, height_matrix, width_matrix, intermediate=None):
    swap_hw = (0, 1, 3, 2)
    # Apply height first, as in the pinned BasicSR implementation.
    image = _apply_width(ops.transpose(image, swap_hw), height_matrix)
    image = ops.transpose(image, swap_hw)
    if intermediate is not None:
        image = intermediate(image)
    return _apply_width(image, width_matrix)


class BicubicX4:
    def __init__(self, lr_height, lr_width):
        self.height_adjoint = _axis_matrix(lr_height)
        self.width_adjoint = _axis_matrix(lr_width)
        self.height_forward = ops.transpose(self.height_adjoint, (1, 0))
        self.width_forward = ops.transpose(self.width_adjoint, (1, 0))

    def downsample(self, image, *, intermediate=None):
        return _separable(image, self.height_forward, self.width_forward, intermediate)

    def adjoint(self, residual):
        return _separable(residual, self.height_adjoint, self.width_adjoint)

    def correct(self, prediction, observed, mode):
        steps, quantized_interval = PROJECTION_MODES[mode]
        for _ in range(steps):
            delta = observed - self.downsample(prediction)
            if quantized_interval:
                delta = interval_error(delta, observed)
            # D averages roughly 16 HR samples per LR cell. Step 8 is half of that reciprocal scale.
            prediction = prediction + 8.0 * self.adjoint(delta)
        return prediction


def interval_error(delta, observed):
    """Signed distance to the observed 8-bit bin, including clipped end codes."""
    half_bin = 0.5 / 255.0
    below = ops.maximum(delta - half_bin, 0.0) * ops.cast(observed > 0, delta.dtype)
    above = ops.maximum(-delta - half_bin, 0.0) * ops.cast(observed < 1, delta.dtype)
    return below - above
