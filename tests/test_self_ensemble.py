"""Cloud-only tests of inverse view alignment and FP32 feature aggregation."""

import numpy as np
import pytest

ms = pytest.importorskip("mindspore")
from mindspore import ops

from drct_ms.self_ensemble import ensemble_forward

pytestmark = pytest.mark.mindspore


@pytest.mark.parametrize("mode,views", [("single", 1), ("hflip", 2), ("d4", 8)])
def test_inverse_alignment_and_mean_for_rectangular_x4(mode, views):
    image = np.arange(3 * 2 * 3, dtype=np.float32).reshape((1, 3, 2, 3))
    observed = []

    def forward(value):
        observed.append(value.asnumpy().tobytes())
        b, c, h, w = value.shape
        value = ops.tile(value.reshape((b, c, h, 1, w, 1)), (1, 1, 1, 4, 1, 4))
        # Distinct offsets test averaging as well as inverse layout and scale.
        return value.reshape((b, c, h * 4, w * 4)) + len(observed)

    output = ensemble_forward(forward, ms.Tensor(image), mode).asnumpy()
    expected = np.repeat(np.repeat(image, 4, axis=2), 4, axis=3) + (views + 1) / 2
    assert len(observed) == len(set(observed)) == views
    assert output.dtype == np.float32
    np.testing.assert_array_equal(output, expected)
