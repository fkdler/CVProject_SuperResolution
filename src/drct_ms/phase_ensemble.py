"""Full-image ensembles with controlled window origins and geometric views."""

import time

from .runtime import require_cloud_workspace

require_cloud_workspace()

import mindspore as ms
import numpy as np

from .self_ensemble import ENSEMBLE_VIEWS, oriented_forward


def views_by_mode(window):
    half = window // 2
    origins = ((0, 0), (0, half), (half, 0), (half, half))
    return {
        "single": tuple(((0, 0), view) for view in ENSEMBLE_VIEWS["single"]),
        "d4": tuple(((0, 0), view) for view in ENSEMBLE_VIEWS["d4"]),
        "phase4": tuple((origin, view) for origin in origins for view in ENSEMBLE_VIEWS["single"]),
        "phase8": tuple((origin, view) for origin in origins for view in ENSEMBLE_VIEWS["hflip"]),
        "joint16": tuple((origin, view) for origin in (origins[0], origins[-1]) for view in ENSEMBLE_VIEWS["d4"]),
    }


def reflect_pad_from_origin(image, window, top, left):
    height, width = image.shape[2:]
    bottom = (-(top + height)) % window
    right = (-(left + width)) % window
    if not (0 <= top < height and 0 <= left < width and bottom < height and right < width):
        raise ValueError("Reflect padding must be smaller than each input dimension")
    return np.pad(image, ((0, 0), (0, 0), (top, bottom), (left, right)), mode="reflect")


def phase_predictions(model, image, window, modes):
    """Evaluate the union of views once, retaining one running sum per method."""
    groups = views_by_mode(window)
    membership = {}
    for mode in modes:
        for view in groups[mode]:
            membership.setdefault(view, []).append(mode)
    totals = {}
    seconds = dict.fromkeys(modes, 0.0)
    height, width = image.shape[2:]
    for (top, left), orientation in membership:
        padded = reflect_pad_from_origin(image, window, top, left)
        started = time.perf_counter()
        prediction = oriented_forward(model, ms.Tensor(padded, ms.float32), orientation)
        ms.runtime.synchronize()
        elapsed = time.perf_counter() - started
        prediction = prediction[:, :, 4 * top:4 * (top + height), 4 * left:4 * (left + width)]
        for name in membership[((top, left), orientation)]:
            totals[name] = totals[name] + prediction if name in totals else prediction
            seconds[name] += elapsed
        # Complete the sums and release the current view before the next model call.
        ms.runtime.synchronize()
    results = {name: (totals[name] / len(groups[name])).asnumpy() for name in modes}
    return results, seconds
