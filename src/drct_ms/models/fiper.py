"""Two-scale FIPER-style residual on DRCT's LR reconstruction features."""

from mindspore import nn, ops
from mindspore.common.initializer import HeUniform, initializer

from .drct import conv2d
from .primitives import PixelShuffle


def half_grid(value):
    """Average top-left-aligned 2×2 blocks, extending an odd final row or column."""
    batch, channels, height, width = value.shape
    if height % 2:
        value = ops.concat((value, value[:, :, -1:, :]), axis=2)
    if width % 2:
        value = ops.concat((value, value[:, :, :, -1:]), axis=3)
    return value.reshape((batch, channels, (height + 1) // 2, 2, (width + 1) // 2, 2)).mean(axis=(3, 5))


def expand_half_grid(value, height, width):
    """Expand each half-grid cell into its original LR block and trim odd edges."""
    batch, channels, rows, cols = value.shape
    blocked = ops.broadcast_to(value.reshape((batch, channels, rows, 1, cols, 1)),
                               (batch, channels, rows, 2, cols, 2))
    return blocked.reshape((batch, channels, 2 * rows, 2 * cols))[:, :, :height, :width]


class FIPERResidual(nn.Cell):
    def __init__(self, variant, width, backend):
        super().__init__()
        if variant not in {"concat", "factorized"} or width < 1:
            raise ValueError("Expected concat or factorized and a positive head width")
        self.factorized = variant == "factorized"
        self.coefficient_full = conv2d(64, width, 1, backend)
        self.coefficient_half = conv2d(64, width, 1, backend)
        self.basis_full = conv2d(64, width, 3, backend)
        self.basis_half = conv2d(64, width, 3, backend)
        for layer in (self.coefficient_full, self.coefficient_half, self.basis_full, self.basis_half):
            weight = initializer(HeUniform(negative_slope=0.01), layer.weight.shape, layer.weight.dtype)
            layer.weight.set_data(weight.init_data())
            layer.bias.set_data(ops.zeros_like(layer.bias))
        self.activation = nn.LeakyReLU(alpha=0.01)
        self.to_pixels = conv2d(4 * width, 3 * 4**2, 1, backend)
        self.to_pixels.weight.set_data(ops.zeros_like(self.to_pixels.weight))
        self.to_pixels.bias.set_data(ops.zeros_like(self.to_pixels.bias))
        self.shuffle = PixelShuffle(4)

    def backbone_features(self, backbone, value):
        return backbone.forward_with_features(value)

    def construct(self, features):
        _, _, height, width = features.shape
        half = half_grid(features)
        full_c = self.activation(self.coefficient_full(features))
        full_b = self.activation(self.basis_full(features))
        half_c = self.activation(self.coefficient_half(half))
        half_b = self.activation(self.basis_half(half))
        if self.factorized:
            full_b = full_c * full_b
            half_b = half_c * half_b
        coarse = expand_half_grid(ops.concat((half_c, half_b), axis=1), height, width)
        fused = ops.concat((full_c, full_b, coarse), axis=1)
        return self.shuffle(self.to_pixels(fused))
