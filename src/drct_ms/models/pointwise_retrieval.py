"""Candidate-bounded spatial retrieval on the frozen LR reconstruction features."""

from itertools import product

from mindspore import Tensor, int32, nn, ops

from .primitives import PixelShuffle

_NEIGHBOURHOOD = tuple(product((-1, 0, 1), repeat=2))
_MASKED_SCORE = -10000.0


class PointwiseTextureResidual(nn.Cell):
    """Select one anchor, refine its position, and read precise LR feature values."""

    def __init__(self, variant, radii, descriptor_width, width, topk, temperature, chunk_tokens):
        super().__init__()
        if variant not in {"local", "cross"} or not 3 <= radii["local"] < radii["cross"]:
            raise ValueError("Use a local and a larger cross-window anchor distance")
        if min(descriptor_width, width, temperature, chunk_tokens) <= 0 or not 1 <= topk <= 18:
            raise ValueError("Invalid descriptor, candidate count, temperature, or chunk size")
        radius = radii[variant]
        anchors = [(row * radius, col * radius) for row, col in _NEIGHBOURHOOD if (row, col) != (0, 0)]
        self.anchor_offsets = Tensor(anchors, int32)
        self.local_offsets = Tensor(_NEIGHBOURHOOD, int32)
        self.neighbour_count = len(_NEIGHBOURHOOD)
        self.chunk_tokens = chunk_tokens
        self.topk = topk
        self.temperature = temperature
        self.norm = nn.LayerNorm((64,), epsilon=1e-5)
        self.descriptor = nn.Dense(64, descriptor_width, has_bias=False)
        self.value = nn.Dense(64, width)
        self.rank = ops.TopK(sorted=True)
        self.activate = nn.LeakyReLU(alpha=0.01)
        self.to_pixels = nn.Dense(width, 48, weight_init="zeros", bias_init="zeros")
        self.shuffle = PixelShuffle(4)

    @staticmethod
    def backbone_features(backbone, value):
        return backbone.forward_with_features(value)

    def encode_tokens(self, features):
        batch, channels, height, width = features.shape
        spatial = ops.transpose(features, (0, 2, 3, 1)).reshape((batch, height * width, channels))
        normalized = self.norm(spatial)
        keys = self.descriptor(normalized)
        keys = keys / ops.sqrt((keys * keys).sum(axis=-1, keepdims=True) + 1e-6)
        return normalized, keys

    @staticmethod
    def gather_tokens(tokens, positions):
        batch, length, width = tokens.shape
        batch_start = (ops.arange(0, batch, 1, dtype=int32) * length).reshape((batch, 1, 1))
        return ops.gather(tokens.reshape((batch * length, width)), positions + batch_start, 0)

    @staticmethod
    def candidate_positions(row, col, offsets, height, width, fallback):
        row = row + offsets[:, 0]
        col = col + offsets[:, 1]
        valid = (row >= 0) & (row < height) & (col >= 0) & (col < width)
        return ops.where(valid, row * width + col, fallback), valid

    def select_tokens(self, keys, start, stop, height, width):
        position = ops.arange(start, stop, 1, dtype=int32).reshape((1, stop - start, 1))
        row, col = position // width, position % width
        query = keys[:, start:stop].expand_dims(2)

        anchors, anchor_valid = self.candidate_positions(row, col, self.anchor_offsets, height, width, position)
        anchor_features = self.gather_tokens(keys, anchors)
        anchor_scores = (query * anchor_features).sum(axis=-1)
        best_score, index = self.rank(ops.where(anchor_valid, anchor_scores, _MASKED_SCORE), 1)
        anchor = ops.gather_elements(ops.broadcast_to(anchors, anchor_scores.shape), 2, index)

        near, near_valid = self.candidate_positions(row, col, self.local_offsets, height, width, position)
        around_anchor, around_valid = self.candidate_positions(
            anchor // width, anchor % width, self.local_offsets, height, width, position
        )
        shape = around_anchor.shape
        candidates = ops.concat((ops.broadcast_to(near, shape), around_anchor), axis=2)
        valid = ops.concat((ops.broadcast_to(near_valid, shape), around_valid & (best_score > _MASKED_SCORE)), axis=2)
        candidate_features = self.gather_tokens(keys, candidates)
        scores = (query * candidate_features).sum(axis=-1) * self.temperature
        top_scores, slots = self.rank(ops.where(valid, scores, _MASKED_SCORE), self.topk)
        indices = ops.gather_elements(candidates, 2, slots)
        return indices, ops.softmax(top_scores, axis=-1), slots

    def construct(self, features):
        batch, _, height, width = features.shape
        normalized, keys = self.encode_tokens(features)
        values = self.value(normalized)
        outputs = []
        for start in range(0, height * width, self.chunk_tokens):
            stop = min(start + self.chunk_tokens, height * width)
            indices, weights, _ = self.select_tokens(keys, start, stop, height, width)
            contributors = self.gather_tokens(values, indices)
            retrieved = (contributors * weights.expand_dims(-1)).sum(axis=-2)
            outputs.append(self.to_pixels(self.activate(values[:, start:stop] + retrieved)))
        pixels = ops.concat(outputs, axis=1) if len(outputs) > 1 else outputs[0]
        return self.shuffle(ops.transpose(pixels.reshape((batch, height, width, 48)), (0, 3, 1, 2)))
