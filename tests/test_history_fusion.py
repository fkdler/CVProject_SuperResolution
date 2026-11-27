"""Ascend checks for history capture, identity initialization and depth weighting."""

import numpy as np
import pytest

ms = pytest.importorskip("mindspore")

from drct_ms.models.drct import DRCT
from drct_ms.models.feature_adapter import DRCTWithFeatureAdapter, RDGHistoryResidual

pytestmark = pytest.mark.mindspore


def test_history_capture_and_zero_residual_preserve_a_rectangular_forward():
    net = DRCT(img_size=8, depths=(1, 1), num_heads=(2, 2), embed_dim=8, gc=2, window_size=4)
    head = RDGHistoryResidual("dynamic", (1, 2), channels=8, width=4, chunk_tokens=32)
    combined = DRCTWithFeatureAdapter(net, head)
    combined.set_train(False)
    value = ms.Tensor(np.random.default_rng(4).normal(size=(1, 3, 8, 12)).astype(np.float32))
    expected = net(value).asnumpy()
    captured, history = net.forward_with_history(value, (1, 2))
    tokens = net.pos_drop(net.patch_embed(net.conv_first((value - net.mean) * net.img_range)))
    first = net.layers[0](tokens, (8, 12))
    second = net.layers[1](first, (8, 12))
    assert history.shape == (1, 8, 12, 2, 8)
    np.testing.assert_array_equal(history[:, :, :, 0, :].reshape(first.shape).asnumpy(), first.asnumpy())
    np.testing.assert_array_equal(history[:, :, :, 1, :].reshape(second.shape).asnumpy(), second.asnumpy())
    np.testing.assert_array_equal(captured.asnumpy(), expected)
    np.testing.assert_array_equal(combined(value).asnumpy(), expected)


def test_dynamic_depth_selection_uses_the_feature_at_the_same_position():
    values = np.array([[[[2, 0, -2, 0], [-2, 0, 2, 0]],
                        [[-2, 0, 2, 0], [2, 0, -2, 0]]]], dtype=np.float32)
    for variant in ("static", "dynamic"):
        head = RDGHistoryResidual(variant, (1, 2), channels=4, width=4, chunk_tokens=4)
        head.project.weight.set_data(ms.Tensor(np.eye(4, dtype=np.float32)))
        head.project.bias.set_data(ms.Tensor(np.zeros(4, dtype=np.float32)))
        if variant == "dynamic":
            head.depth_probe.weight.set_data(ms.Tensor(np.array([[1, 0, 0, 0]], dtype=np.float32)))
        _, weights = head.project_and_score(ms.Tensor(values))
        if variant == "static":
            np.testing.assert_array_equal(weights.asnumpy(), [0.5, 0.5])
        else:
            logits = values[..., 0] / np.sqrt(2 + 1e-5)
            expected = np.exp(logits) / np.exp(logits).sum(axis=-1, keepdims=True)
            np.testing.assert_allclose(weights.asnumpy(), expected, atol=1e-6)
