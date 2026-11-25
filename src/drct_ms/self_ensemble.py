"""Sequential geometric self-ensemble of a full, padded RGB image on Ascend."""

from .runtime import require_cloud_workspace

require_cloud_workspace()

import mindspore as ms
from mindspore import ops

_FLIPS = ((), (3,), (2,), (2, 3))
ENSEMBLE_VIEWS = {
    "single": ((False, ()),),
    "hflip": ((False, ()), (False, (3,))),
    "d4": tuple((transpose, axes) for transpose in (False, True) for axes in _FLIPS),
}


def ensemble_forward(model, padded, mode):
    """Transform LR, reverse the transform on SR, then average unquantized outputs."""
    views = ENSEMBLE_VIEWS[mode]
    if len(views) == 1:
        return model(padded)

    spatial_transpose = (0, 1, 3, 2)
    total = None
    for transpose, axes in views:
        value = ops.transpose(padded, spatial_transpose) if transpose else padded
        if axes:
            value = ops.flip(value, axes)
        sr = model(value)
        if axes:
            sr = ops.flip(sr, axes)
        if transpose:
            sr = ops.transpose(sr, spatial_transpose)
        total = sr if total is None else total + sr
        # Finish each full view before queuing the next view's activations.
        ms.runtime.synchronize()
    return total / len(views)
