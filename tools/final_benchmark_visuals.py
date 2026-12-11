"""Render only frozen benchmark examples on the cloud after their predictions exist."""

import json

from tools.cloud_guard import require_cloud_workspace

require_cloud_workspace()

import cv2
import numpy as np
from PIL import Image

from drct_ms.evaluation import metrics, read_bgr, to_y_channel


def save_image(path, bgr):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".part.png")
    Image.fromarray(np.ascontiguousarray(bgr[:, :, ::-1])).save(temporary, dpi=(300, 300))
    temporary.replace(path)


def save_references(output, lr, hr):
    save_image(output / "gt.png", hr)
    # Illustrative upsampling only. The SR model receives the locked LR unchanged.
    upscaled = cv2.resize(lr, (hr.shape[1], hr.shape[0]), interpolation=cv2.INTER_CUBIC)
    save_image(output / "bicubic.png", upscaled)


def heatmap(official, prediction, gt, grid):
    y = to_y_channel(gt)[..., 0]
    gain = np.abs(to_y_channel(official)[..., 0] - y) - np.abs(to_y_channel(prediction)[..., 0] - y)
    positive = np.uint8(np.clip(gain / 8.0, 0, 1) * 255)
    negative = np.uint8(np.clip(-gain / 8.0, 0, 1) * 255)
    image = np.stack((255 - positive, 255 - np.maximum(positive, negative), 255 - negative), axis=-1)
    if grid:
        image[::64, :, :] = 96
        image[:, ::64, :] = 96
    return image


def render_if_complete(output):
    methods = {"bicubic": "Bicubic x4", "single": "Official 1x", "r26_b": "R26 B 1x",
               "d4": "D4 8x", "four_normalized": "Four origins 32x", "gt": "GT"}
    paths = {key: output / f"{key}.png" for key in methods}
    available = {key for key, path in paths.items() if path.is_file()}
    if not {"single", "gt"} <= available:
        return
    official, gt = read_bgr(paths["single"]), read_bgr(paths["gt"])
    for key in ("r26_b", "four_normalized"):
        target = output / f"heatmap_{key}.png"
        if key in available and not target.exists():
            save_image(target, heatmap(official, read_bgr(paths[key]), gt, key == "four_normalized"))
    if available != set(methods):
        return

    render_roi(output, methods, paths, gt)


def render_roi(output, methods, paths, gt):
    """Write a full-image locator and a lossless, integer-zoom comparison."""
    height, width = gt.shape[:2]
    size = min(96, height, width)
    top, left = (height - size) // 2, (width - size) // 2
    visible = gt.copy()
    cv2.rectangle(visible, (left, top), (left + size - 1, top + size - 1), (0, 0, 255), 3)
    save_image(output / "roi_locator.png", visible)
    panels = []
    for key, label in methods.items():
        image = read_bgr(paths[key])
        roi = np.repeat(np.repeat(image[top:top + size, left:left + size], 2, axis=0), 2, axis=1)
        panel = np.full((2 * size + 54, 2 * size, 3), 255, dtype=np.uint8)
        panel[26:26 + 2 * size] = roi
        cv2.putText(panel, label, (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.53, (0, 0, 0), 1, cv2.LINE_AA)
        if key != "gt":
            score = metrics(image, gt)
            caption = f"{score['psnr']:.3f} / {score['ssim']:.5f}"
            cv2.putText(panel, caption, (4, 2 * size + 46), cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                        (0, 0, 0), 1, cv2.LINE_AA)
        panels.append(panel)
    save_image(output / "roi_comparison.png", np.concatenate(panels, axis=1))
    temporary = output / "visuals.json.part"
    temporary.write_text(json.dumps({"roi_xywh_hr": [left, top, size, size], "integer_zoom": 2,
                                     "heatmap_limit_y": 8, "window_grid_hr": 64,
                                     "bicubic": "OpenCV INTER_CUBIC on the locked LR for display"},
                                    indent=2) + "\n", encoding="utf-8")
    temporary.replace(output / "visuals.json")
