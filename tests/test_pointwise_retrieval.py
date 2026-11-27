"""Ascend checks for exact point retrieval, edge masks and full-size chunks."""

import numpy as np
import pytest

ms = pytest.importorskip("mindspore")

from drct_ms.models.pointwise_retrieval import PointwiseTextureResidual

pytestmark = pytest.mark.mindspore


def make_head(variant, chunk_tokens=4096):
    return PointwiseTextureResidual(variant, {"local": 3, "cross": 16}, descriptor_width=16, width=32,
                                    topk=4, temperature=8.0, chunk_tokens=chunk_tokens)


def test_cross_retrieval_selects_a_precise_neighbour_of_the_remote_anchor():
    height, width = 17, 21
    keys = np.zeros((1, height * width, 2), dtype=np.float32)
    keys[:, :, 1] = 1
    keys[0, 0] = (1, 0)
    keys[0, 16] = (0.8, 0.6)
    far_position = width + 17
    keys[0, far_position] = (0.96, 0.28)
    results = {}
    for variant in ("local", "cross"):
        indices, weights, _ = make_head(variant).select_tokens(ms.Tensor(keys), 0, 1, height, width)
        np.testing.assert_allclose(weights.asnumpy().sum(axis=-1), 1, atol=1e-6)
        results[variant] = indices.asnumpy().reshape(-1)
    assert results["cross"][:3].tolist() == [0, far_position, 16]
    assert far_position not in results["local"]


def test_missing_anchor_and_invalid_pixels_receive_zero_weight():
    keys = ms.Tensor(np.array([[[1, 0]], [[0, 1]]], dtype=np.float32))
    head = make_head("cross")
    indices, weights, _ = head.select_tokens(keys, 0, 1, 1, 1)
    np.testing.assert_array_equal(indices.asnumpy(), np.zeros((2, 1, 4), dtype=np.int32))
    np.testing.assert_array_equal(weights.asnumpy(), np.array([[[1, 0, 0, 0]]] * 2, dtype=np.float32))
    gathered = head.gather_tokens(keys, indices)
    np.testing.assert_array_equal(gathered.asnumpy(), np.repeat(keys.asnumpy()[:, :, None], 4, axis=2))


@pytest.mark.parametrize("shape,chunk_tokens", [((2, 64, 8, 19), 47), ((1, 64, 480, 512), 4096)])
def test_zero_initial_residual_is_supported_on_rectangular_and_full_grids(shape, chunk_tokens):
    head = make_head("cross", chunk_tokens)
    head.set_train(False)
    value = ms.ops.ones(shape, ms.float32)
    result = head(value).asnumpy()
    assert result.shape == (shape[0], 3, shape[2] * 4, shape[3] * 4)
    np.testing.assert_array_equal(result, np.zeros_like(result))
