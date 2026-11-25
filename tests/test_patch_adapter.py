"""Cloud-only checks of the reconstruction residual and attention scope."""

import numpy as np
import pytest

ms = pytest.importorskip("mindspore")

from drct_ms.models.patch_adapter import PatchTokenResidual

pytestmark = pytest.mark.mindspore


@pytest.mark.parametrize("attention", ["local", "global"])
def test_patch_adapter_zero_initial_output_on_rectangular_grid(attention):
    head = PatchTokenResidual(attention)
    features = ms.Tensor(np.random.default_rng(3).normal(size=(1, 64, 32, 48)).astype(np.float32))
    result = head(features).asnumpy()
    assert result.shape == (1, 3, 128, 192)
    np.testing.assert_array_equal(result, np.zeros_like(result))


def test_only_global_attention_reads_a_distant_token():
    initial = np.zeros((1, 6, 4), dtype=np.float32)
    changed = initial.copy()
    changed[0, 2] = (1, -1, 2, -2)
    magnitude = np.linalg.norm(changed[0, 2])
    expected = changed[0, 2] / np.sqrt(magnitude**2 / 4 + 1e-5) / 6

    for attention in ("local", "global"):
        head = PatchTokenResidual(attention, width=4, heads=1)
        for parameter in head.get_parameters():
            parameter.set_data(ms.Tensor(np.zeros(parameter.shape, dtype=np.float32)))
        qkv = np.zeros((12, 4), dtype=np.float32)
        qkv[8:] = np.eye(4, dtype=np.float32)
        head.qkv.weight.set_data(ms.Tensor(qkv))
        head.norm1.gamma.set_data(ms.Tensor(np.ones(4, dtype=np.float32)))
        head.proj.weight.set_data(ms.Tensor(np.eye(4, dtype=np.float32)))
        left = head.mix_tokens(ms.Tensor(initial), 2, 3).asnumpy()[0, 0]
        right = head.mix_tokens(ms.Tensor(changed), 2, 3).asnumpy()[0, 0]
        np.testing.assert_allclose(right - left, expected if attention == "global" else 0, atol=1e-6)
