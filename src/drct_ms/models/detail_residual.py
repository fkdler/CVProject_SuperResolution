"""Zero-initialized local residual branches for DRCT-L."""

import mindspore as ms
import numpy as np
from mindspore import Parameter, Tensor, nn, ops


def reflected_neighbors(value):
    """Return the nine 3x3 neighborhoods as NCHW views in row-major order."""
    height, width = value.shape[2:]
    padded = ops.concat((value[:, :, 1:2, :], value, value[:, :, -2:-1, :]), axis=2)
    padded = ops.concat((padded[:, :, :, 1:2], padded, padded[:, :, :, -2:-1]), axis=3)
    return tuple(padded[:, :, row:row + height, col:col + width]
                 for row in range(3) for col in range(3))


class DetailResidual(nn.Cell):
    def __init__(self, channels, mode):
        super().__init__()
        if mode not in ("plain", "highpass"):
            raise ValueError(f"Unknown detail residual mode: {mode}")
        self.highpass = mode == "highpass"
        self.channels = channels
        # Independent initialization gives both arms identical weights without moving the model RNG.
        weights = np.random.default_rng(0).standard_normal((9, channels), dtype=np.float32) / 3
        self.depthwise = Parameter(Tensor(weights), name="depthwise")
        self.projection = Parameter(ops.zeros((channels, channels), ms.float32), name="projection")

    def branch_input(self, value):
        if not self.highpass:
            return value
        neighbors = reflected_neighbors(value)
        total = neighbors[0]
        for neighbor in neighbors[1:]:
            total = total + neighbor
        return value - total * (1 / 9)

    def depthwise_filter(self, value):
        neighbors = reflected_neighbors(value)
        kernels = self.depthwise.reshape((9, 1, self.channels, 1, 1))
        filtered = neighbors[0] * kernels[0]
        for index in range(1, 9):
            filtered = filtered + neighbors[index] * kernels[index]
        return filtered

    def construct(self, value):
        batch, channels, height, width = value.shape
        filtered = self.depthwise_filter(self.branch_input(value))
        tokens = ops.transpose(filtered, (0, 2, 3, 1)).reshape((-1, channels))
        projected = ops.matmul(tokens, self.projection)
        return value + ops.transpose(projected.reshape((batch, height, width, channels)), (0, 3, 1, 2))
