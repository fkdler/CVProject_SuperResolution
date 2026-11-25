"""Patch-token self-attention and a trainable subpixel reconstruction residual."""

import json

import mindspore as ms
from mindspore import nn, ops

from drct_ms.checkpoint import load_checkpoint_strict, sha256
from .primitives import Mlp, PixelShuffle


class PatchTokenResidual(nn.Cell):
    def __init__(self, attention, patch_size=16, width=32, heads=4):
        super().__init__()
        if attention not in {"local", "global"} or heads < 1 or width % heads or patch_size < 1:
            raise ValueError("Invalid patch-token attention configuration")
        self.local_attention = attention == "local"
        self.patch_size = patch_size
        self.width = width
        self.heads = heads
        self.head_dim = width // heads
        self.scale = self.head_dim ** -0.5
        self.features = nn.Dense(64, width)
        self.norm1 = nn.LayerNorm((width,), epsilon=1e-5)
        self.qkv = nn.Dense(width, width * 3)
        self.proj = nn.Dense(width, width)
        self.norm2 = nn.LayerNorm((width,), epsilon=1e-5)
        self.mlp = Mlp(width, 2 * width)
        self.to_pixels = nn.Dense(width, 3 * 4**2, weight_init="zeros", bias_init="zeros")
        self.shuffle = PixelShuffle(4)

    def mix_tokens(self, tokens, grid_h, grid_w):
        batch, count, _ = tokens.shape
        qkv = self.qkv(self.norm1(tokens)).reshape((batch, count, 3, self.heads, self.head_dim))
        qkv = ops.transpose(qkv, (2, 0, 3, 1, 4))
        q, k, v = qkv[0], qkv[1], qkv[2]
        scores = ops.matmul(q * self.scale, ops.transpose(k, (0, 1, 3, 2)))
        if self.local_attention:
            rows = ops.arange(0, grid_h, 1, dtype=ms.int32) // 2
            cols = ops.arange(0, grid_w, 1, dtype=ms.int32) // 2
            groups = (rows.reshape((grid_h, 1)) * ((grid_w + 1) // 2) + cols).reshape((count,))
            outside = groups.reshape((count, 1)) != groups.reshape((1, count))
            scores = scores + ops.cast(outside, scores.dtype) * -10000.0
        value = ops.matmul(ops.softmax(scores, axis=-1), v)
        value = ops.transpose(value, (0, 2, 1, 3)).reshape((batch, count, self.width))
        tokens = tokens + self.proj(value)
        return tokens + self.mlp(self.norm2(tokens))

    def construct(self, features):
        batch, _, height, width = features.shape
        patch = self.patch_size
        if height % patch or width % patch:
            raise ValueError("Feature dimensions must be divisible by the adapter patch size")
        grid_h, grid_w = height // patch, width // patch
        local = self.features(ops.transpose(features, (0, 2, 3, 1)))
        blocks = local.reshape((batch, grid_h, patch, grid_w, patch, self.width))
        tokens = ops.mean(blocks, axis=(2, 4)).reshape((batch, grid_h * grid_w, self.width))
        context = self.mix_tokens(tokens, grid_h, grid_w).reshape((batch, grid_h, grid_w, self.width))
        context = ops.interpolate(ops.transpose(context, (0, 3, 1, 2)), size=(height, width),
                                  mode="bilinear", align_corners=False)
        fused = local * (1.0 + ops.tanh(ops.transpose(context, (0, 2, 3, 1))))
        return self.shuffle(ops.transpose(self.to_pixels(fused), (0, 3, 1, 2)))


class DRCTWithPatchAdapter(nn.Cell):
    def __init__(self, backbone, adapter):
        super().__init__(auto_prefix=False)
        self.backbone = backbone
        self.adapter = adapter

    def construct(self, value):
        base, features = self.backbone.forward_with_features(value)
        return base + self.adapter(features)


def load_trained_adapter(path, backbone, base_sha256, conv_backend):
    metadata = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    if (metadata["kind"] != "patch_adapter_ema"
            or metadata["base_sha256"] != base_sha256 or metadata["conv_backend"] != conv_backend
            or metadata["checkpoint_sha256"] != sha256(path)):
        raise ValueError("Adapter checkpoint, backbone or convolution backend differs from training")
    adapter = PatchTokenResidual(metadata["attention"], **metadata["adapter"])
    load_checkpoint_strict(adapter, path)
    combined = DRCTWithPatchAdapter(backbone, adapter)
    combined.set_train(False)
    return combined, metadata
