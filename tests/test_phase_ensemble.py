"""Check window-origin padding, view accounting, and inverse HR registration on Ascend."""

import numpy as np
import pytest

ms = pytest.importorskip("mindspore")
from mindspore import ops

from drct_ms.evaluation import reflect_pad_to_window
from drct_ms.phase_ensemble import phase_predictions, reflect_pad_from_origin, views_by_mode

pytestmark = pytest.mark.mindspore


def test_shifted_and_rotated_views_register_on_odd_rectangular_image():
    image = (np.arange(3 * 19 * 23, dtype=np.float32) % 119).reshape((1, 3, 19, 23))
    expected = np.repeat(np.repeat(image, 4, axis=2), 4, axis=3)
    calls = []

    def forward(value):
        calls.append(value.shape)
        b, c, h, w = value.shape
        expanded = ops.tile(value.reshape((b, c, h, 1, w, 1)), (1, 1, 1, 4, 1, 4))
        return expanded.reshape((b, c, h * 4, w * 4))

    groups = views_by_mode(16)
    assert [len(views) for views in groups.values()] == [1, 8, 4, 8, 16]
    np.testing.assert_array_equal(reflect_pad_from_origin(image, 16, 0, 0), reflect_pad_to_window(image)[0])
    results, times = phase_predictions(forward, image, 16, tuple(groups))
    assert len(calls) == 20
    assert all(t > 0 for t in times.values())
    for result in results.values():
        np.testing.assert_array_equal(result, expected)
