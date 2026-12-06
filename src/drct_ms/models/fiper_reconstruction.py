"""Direct HR reconstruction from coefficients and sampled, multi-frequency basis maps."""

from functools import lru_cache

import mindspore as ms
from mindspore import nn, ops
from mindspore.common.initializer import HeUniform, Uniform, initializer
import numpy as np

from .drct import SwinTransformerBlock, conv2d
from .primitives import PixelShuffle


def _cubic(distance):
    """PyTorch grid_sample uses cubic convolution with alpha = -0.75."""
    t = np.abs(distance)
    a = np.float32(-0.75)
    inner = ((a + 2) * t - (a + 3)) * t * t + 1
    outer = ((a * t - 5 * a) * t + 8 * a) * t - 4 * a
    return np.where(t <= 1, inner, np.where(t < 2, outer, 0)).astype(np.float32)


@lru_cache(maxsize=128)
def cubic_axis(length, output_length, band, start, stop):
    """Precompute fixed coordinates only. Sampling and its gradient run in MindSpore."""
    period = np.float32(output_length / band)
    centers = np.arange(start, stop, dtype=np.float32) + np.float32(0.5)
    grid = np.remainder(centers, period) / (period / 2) - 1
    # align_corners=False, then border handling for each of the four taps.
    pixel = ((grid + 1) * length - 1) / 2
    left = np.floor(pixel).astype(np.int32)
    taps = left[None, :] + np.arange(-1, 3, dtype=np.int32)[:, None]
    weights = _cubic(pixel[None, :] - taps.astype(np.float32))
    return tuple((ms.Tensor(np.clip(tap, 0, length - 1), ms.int32), ms.Tensor(weight, ms.float32))
                 for tap, weight in zip(taps, weights, strict=True))


def _sample_axis(value, taps, axis):
    shape = [1, 1, 1, 1]
    shape[axis] = -1
    index, weight = taps[0]
    output = ops.gather(value, index, axis) * weight.reshape(tuple(shape))
    for index, weight in taps[1:]:
        output = output + ops.gather(value, index, axis) * weight.reshape(tuple(shape))
    return output


def sample_basis(basis, height, width, band, start, stop):
    """Sample global HR rows with separable bicubic border interpolation."""
    rows = cubic_axis(basis.shape[2], height, band, start, stop)
    cols = cubic_axis(basis.shape[3], width, band, 0, width)
    return _sample_axis(_sample_axis(basis, rows, 2), cols, 3)


def fold_quadrants(value):
    """Group locations that share a coordinate under the second sawtooth period."""
    b, c, h, w = value.shape
    blocks = value.reshape((b, c, 2, h // 2, 2, w // 2))
    return ops.transpose(blocks, (0, 2, 4, 1, 3, 5)).reshape((b, 4 * c, h // 2, w // 2))


def periodic_basis(values, frequencies):
    phases = tuple(value * frequency for frequency in frequencies for value in values)
    return ops.concat(tuple(ops.sin(x) for x in phases) + tuple(ops.cos(x) for x in phases), axis=1)


def combine_features(coefficients, basis, product):
    if not product:
        return ops.concat((coefficients, basis), axis=1)
    periodic_channels = basis.shape[1]
    return ops.concat((coefficients[:, :-periodic_channels], coefficients[:, -periodic_channels:] * basis), axis=1)


def _conv(in_channels, out_channels, kernel, backend, *, small=False):
    layer = conv2d(in_channels, out_channels, kernel, backend)
    distribution = Uniform(0.05) if small else HeUniform(negative_slope=0.01)
    layer.weight.set_data(initializer(distribution, layer.weight.shape, ms.float32).init_data())
    return layer


class BasisStage(nn.Cell):
    """Reuse the aligned DRCT Swin v1 blocks with local and shifted windows."""

    def __init__(self, width, heads, window, nominal_size, basis_channels, backend):
        super().__init__()
        self.local = SwinTransformerBlock(width, (nominal_size, nominal_size), heads, window_size=window)
        self.shifted = SwinTransformerBlock(width, (nominal_size, nominal_size), heads,
                                            window_size=window, shift_size=window // 2)
        self.to_basis = _conv(width, 16 * basis_channels, 1, backend, small=True)
        self.shuffle = PixelShuffle(4)

    def construct(self, x):
        b, c, h, w = x.shape
        tokens = ops.transpose(x.reshape((b, c, h * w)), (0, 2, 1))
        tokens = self.shifted(self.local(tokens, (h, w)), (h, w))
        spatial = ops.transpose(tokens, (0, 2, 1)).reshape((b, c, h, w))
        return spatial, self.shuffle(self.to_basis(spatial))


class FIPERDirectHead(nn.Cell):
    def __init__(self, variant, width, heads, window, basis_channels, coefficient_width, rgb_width,
                 frequencies, chunk_rows, backend="matmul_chunked"):
        super().__init__()
        if variant not in ("concat", "factorized") or backend != "matmul_chunked":
            raise ValueError("Use concat or factorized with the validated row-chunked convolution backend")
        if (min(width, heads, window, basis_channels, coefficient_width, rgb_width) < 1
                or width % heads or window < 2 or 8 % window or chunk_rows < 0
                or not frequencies or sorted(set(frequencies)) != list(frequencies) or min(frequencies) <= 0):
            raise ValueError("Invalid dimensions or frequencies for a two-scale DRCT-FIPER head")
        self.product = variant == "factorized"
        self.width, self.window = width, window
        self.frequencies = tuple(frequencies)
        self.chunk_rows = chunk_rows
        self.basis_channels, self.coefficient_width, self.rgb_width = basis_channels, coefficient_width, rgb_width
        self.periodic_channels = 2 * basis_channels * len(frequencies) * 2
        self.coefficient_channels = 2 * basis_channels + self.periodic_channels
        self.fused_channels = self.coefficient_channels + (0 if self.product else self.periodic_channels)

        self.basis_embed = _conv(64, width, 1, backend)
        self.basis_full = BasisStage(width, heads, window, 64, basis_channels, backend)
        self.fold_projection = _conv(4 * width, width, 1, backend)
        self.fold_norm = nn.LayerNorm((width,), epsilon=1e-5)
        self.basis_half = BasisStage(width, heads, window, 32, basis_channels, backend)
        self.coef_up1 = _conv(64, coefficient_width * 4, 3, backend)
        self.coef_up2 = _conv(coefficient_width, coefficient_width * 4, 3, backend)
        self.shuffle2 = PixelShuffle(2)
        self.to_coefficients = _conv(coefficient_width, self.coefficient_channels, 1, backend, small=True)
        self.project = _conv(self.fused_channels, rgb_width, 1, backend)
        self.to_rgb = _conv(rgb_width, 3, 3, backend, small=True)
        self.activate = nn.LeakyReLU(alpha=0.01)
        self.mean = ms.Tensor([[[[0.4488]], [[0.4371]], [[0.4040]]]], ms.float32)

    def fields(self, lr):
        """Generate two basis maps once and a narrow HR coefficient feature map."""
        full, basis_full = self.basis_full(self.basis_embed(lr))
        folded = self.fold_projection(fold_quadrants(full))
        folded = ops.transpose(self.fold_norm(ops.transpose(folded, (0, 2, 3, 1))), (0, 3, 1, 2))
        _, basis_half = self.basis_half(folded)
        mid = self.activate(self.shuffle2(self.coef_up1(lr)))
        hr = self.activate(self.shuffle2(self.coef_up2(mid)))
        return hr, (basis_full, basis_half)

    def decode_rows(self, hr, fields, start, stop):
        h, w = hr.shape[2:]
        # A single spatial 3×3 RGB convolution needs one HR halo row on either side.
        low, high = max(0, start - 1), min(stop + 1, h)
        coefficients = self.to_coefficients(hr[:, :, low:high, :])
        sampled = tuple(sample_basis(value, h, w, band, low, high)
                        for value, band in zip(fields, (1, 2), strict=True))
        features = combine_features(coefficients, periodic_basis(sampled, self.frequencies), self.product)
        rgb = self.to_rgb(self.activate(self.project(features)))
        return rgb[:, :, start - low:stop - low, :]

    def construct(self, lr):
        hr, fields = self.fields(lr)
        height = hr.shape[2]
        rows = self.chunk_rows or height
        blocks = tuple(self.decode_rows(hr, fields, start, min(height, start + rows))
                       for start in range(0, height, rows))
        rgb = blocks[0] if len(blocks) == 1 else ops.concat(blocks, axis=2)
        return rgb + self.mean

    def dense_macs(self, lr_height, lr_width):
        """Count head Conv/Dense/attention MACs per image before strip halo overhead."""
        n = lr_height * lr_width
        w, b, c, d = self.width, self.basis_channels, self.coefficient_width, self.rgb_width
        block = 8 * w * w + 2 * self.window**2 * w
        basis = n * 64 * w + (n + n // 4) * (2 * block + w * 16 * b) + (n // 4) * 4 * w * w
        coefficient = n * 9 * 64 * 4 * c + 4 * n * 9 * c * 4 * c
        projection = 16 * n * (c * self.coefficient_channels + self.fused_channels * d + 9 * d * 3)
        return basis + coefficient + projection


class DRCTWithFIPERHead(nn.Cell):
    """One DRCT feature forward followed by the replacement RGB path."""

    def __init__(self, backbone, head):
        super().__init__()
        self.backbone = backbone
        self.head = head

    def construct(self, value):
        return self.head(self.backbone(value))
