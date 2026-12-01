"""Single-site residual attention with shared same-window and overlap geometry."""

import math

import mindspore as ms
import numpy as np
from mindspore import Parameter, Tensor, nn, ops

from .primitives import window_partition, window_reverse


def context_geometry(height, width, window, halo, same_window):
    """Map each row-major query window to its context coordinates and mask."""
    context = window + 2 * halo
    top, left = np.meshgrid(np.arange(0, height, window), np.arange(0, width, window), indexing="ij")
    row, col = np.meshgrid(np.arange(-halo, window + halo), np.arange(-halo, window + halo), indexing="ij")
    y = top.reshape(-1, 1) + row.reshape(1, context**2)
    x = left.reshape(-1, 1) + col.reshape(1, context**2)
    valid = (y >= 0) & (y < height) & (x >= 0) & (x < width)
    if same_window:
        center = (row >= 0) & (row < window) & (col >= 0) & (col < window)
        valid &= center.reshape(1, context**2)
    indices = np.where(valid, y * width + x, 0).astype(np.int32)
    return indices, valid


def relative_context_index(window, halo):
    query = np.stack(np.meshgrid(np.arange(window), np.arange(window), indexing="ij")).reshape(2, -1)
    side = np.arange(-halo, window + halo)
    context = np.stack(np.meshgrid(side, side, indexing="ij")).reshape(2, -1)
    radius = window - 1 + halo
    delta = query[:, :, None] - context[:, None, :] + radius
    return (delta[0] * (2 * radius + 1) + delta[1]).astype(np.int32)


class OverlapAttentionResidual(nn.Cell):
    """Attend from W×W to (W+2H)×(W+2H) on one low-resolution feature map."""

    def __init__(self, channels, window, mode, *, halo=2, heads=4, head_dim=16):
        super().__init__()
        if mode not in ("same_window", "overlap"):
            raise ValueError(f"Unknown overlapping attention mode: {mode}")
        if not 0 < halo < window:
            raise ValueError("The halo must be smaller than a query window")
        self.window = window
        self.halo = halo
        self.same_window = mode == "same_window"
        self.heads = heads
        self.head_dim = head_dim
        self.hidden = heads * head_dim
        self.scale = head_dim ** -0.5
        self.query_tokens = window**2
        self.context_tokens = (window + 2 * halo)**2
        self.context_cache = {}
        self.relative_index = Tensor(relative_context_index(window, halo).reshape(-1), ms.int32)
        offsets = (2 * (window - 1 + halo) + 1)**2
        # A separate fixed stream keeps the two arms identical and leaves DropPath's RNG alone.
        weights = np.random.default_rng(0).standard_normal((channels, 3 * self.hidden), dtype=np.float32)
        self.qkv = Parameter(Tensor(weights / math.sqrt(channels)), name="qkv")
        self.relative_bias = Parameter(ops.zeros((offsets, heads), ms.float32), name="relative_bias")
        self.projection = Parameter(ops.zeros((self.hidden, channels), ms.float32), name="projection")
        self.softmax = nn.Softmax(axis=-1)

    def context(self, height, width):
        shape = (height, width)
        if shape not in self.context_cache:
            index, valid = context_geometry(height, width, self.window, self.halo, self.same_window)
            bias = np.where(valid, 0.0, -1e9).astype(np.float32)
            self.context_cache[shape] = Tensor(index, ms.int32), Tensor(bias, ms.float32)
        return self.context_cache[shape]

    def attended_features(self, packed):
        """BHWC projected Q/K/V to B×nW×W²×hidden in row-major window order."""
        batch, height, width, _ = packed.shape
        indices, mask = self.context(height, width)
        windows = indices.shape[0]
        q = window_partition(packed[..., :self.hidden], self.window)
        q = q.reshape((batch, windows, self.query_tokens, self.heads, self.head_dim))
        kv = packed[..., self.hidden:].reshape((batch, height * width, 2, self.heads, self.head_dim))
        bias = ops.gather(self.relative_bias, self.relative_index, 0)
        bias = ops.transpose(bias.reshape((self.query_tokens, self.context_tokens, self.heads)), (2, 0, 1))
        bias = bias.reshape((1, 1, self.heads, self.query_tokens, self.context_tokens))
        # Keep each logits tensor near 50 MiB for 256 queries × 400 keys in FP32.
        per_chunk = max(1, 32 // batch)
        chunks = []
        for start in range(0, windows, per_chunk):
            stop = min(start + per_chunk, windows)
            queries = ops.transpose(q[:, start:stop], (0, 1, 3, 2, 4))
            context = ops.gather(kv, indices[start:stop], 1)
            keys = ops.transpose(context[:, :, :, 0], (0, 1, 3, 4, 2))
            values = ops.transpose(context[:, :, :, 1], (0, 1, 3, 2, 4))
            scores = ops.matmul(queries * self.scale, keys) + bias
            scores = scores + mask[start:stop].reshape((1, stop - start, 1, 1, self.context_tokens))
            attended = ops.transpose(ops.matmul(self.softmax(scores), values), (0, 1, 3, 2, 4))
            chunks.append(attended.reshape((batch, stop - start, self.query_tokens, self.hidden)))
        return ops.concat(chunks, axis=1) if len(chunks) > 1 else chunks[0]

    def construct(self, value):
        batch, channels, height, width = value.shape
        features = ops.transpose(value, (0, 2, 3, 1)).reshape((-1, channels))
        packed = ops.matmul(features, self.qkv).reshape((batch, height, width, 3 * self.hidden))
        attended = self.attended_features(packed)
        projected = ops.matmul(attended.reshape((-1, self.hidden)), self.projection)
        projected = projected.reshape((-1, self.window, self.window, channels))
        delta = window_reverse(projected, self.window, height, width)
        return value + ops.transpose(delta, (0, 3, 1, 2))
