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


def oriented_forward(model, padded, view):
    transpose, axes = view
    spatial_transpose = (0, 1, 3, 2)
    value = ops.transpose(padded, spatial_transpose) if transpose else padded
    if axes:
        value = ops.flip(value, axes)
    output = model(value)
    if axes:
        output = ops.flip(output, axes)
    return ops.transpose(output, spatial_transpose) if transpose else output


def ensemble_forward(model, padded, mode):
    """Transform LR, reverse the transform on SR, then average unquantized outputs."""
    views = ENSEMBLE_VIEWS[mode]
    if len(views) == 1:
        return model(padded)

    total = None
    for view in views:
        sr = oriented_forward(model, padded, view)
        total = sr if total is None else total + sr
        # Finish each full view before queuing the next view's activations.
        ms.runtime.synchronize()
    return total / len(views)
