"""Heatmap and overlay visualization for anomaly maps.

Anomaly maps are (H, W) float arrays (higher = more anomalous), optionally at a
lower resolution than the input image; ``upsample_map`` resizes to the image,
``colorize`` applies a JET colormap normalized per map, and ``overlay`` blends
the heatmap on the RGB image for inspection.
"""

from __future__ import annotations

import cv2
import numpy as np

__all__ = ["upsample_map", "colorize", "overlay", "save_overlay"]


def upsample_map(amap: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Resize an anomaly map to ``size`` = (width, height) with bilinear interpolation.

    Anomaly maps produced by PaDiM/PatchCore live on the feature grid (e.g. 32x32),
    but humans (and pixel-level metrics) need image resolution. Bilinear interpolation
    is appropriate here because map values are CONTINUOUS scores, not labels.
    Note the OpenCV convention: size is (width, height), opposite of numpy's (H, W).
    """
    return cv2.resize(np.asarray(amap, dtype=np.float32), size, interpolation=cv2.INTER_LINEAR)


def colorize(amap: np.ndarray) -> np.ndarray:
    """(H, W) map -> (H, W, 3) uint8 JET heatmap, min-max normalized per map.

    Steps:
    1. Min-max normalize to [0, 1] so the colormap always spans the full color range
       regardless of the map's absolute score scale (important: score scales differ
       wildly between methods, e.g. Mahalanobis distances vs k-NN distances).
       A constant map (hi == lo) maps to all-zeros rather than dividing by zero.
    2. OpenCV's JET colormap: low = blue, high = red (intuitive "cold = fine,
       hot = defect").
    3. OpenCV returns BGR order; [..., ::-1] flips channels back to RGB, which is
       what matplotlib/Gradio expect.
    """
    amap = np.asarray(amap, dtype=np.float32)
    lo, hi = float(amap.min()), float(amap.max())
    norm = np.zeros_like(amap) if hi <= lo else (amap - lo) / (hi - lo)
    return cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_JET)[:, :, ::-1]


def overlay(image_rgb: np.ndarray, amap: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Blend a heatmap over an RGB uint8 image; map is resized to the image if needed.

    This is the "inspection view": the original product image with the anomaly
    heatmap superimposed at 45% opacity, so an operator sees both the defect region
    AND the underlying product detail.
    """
    image_rgb = np.asarray(image_rgb)
    # Make sure map and image share resolution before blending.
    if amap.shape[:2] != image_rgb.shape[:2]:
        amap = upsample_map(amap, (image_rgb.shape[1], image_rgb.shape[0]))
    heat = colorize(amap)
    # addWeighted computes out = w1*img1 + w2*img2 + gamma with w1+w2 = 1 (a standard
    # alpha blend). The result stays uint8, so no float images leak downstream.
    blended = cv2.addWeighted(image_rgb, 1 - alpha, heat, alpha, 0)
    return blended


def save_overlay(image_rgb: np.ndarray, amap: np.ndarray, path: str, alpha: float = 0.45) -> None:
    """Write an overlay image to disk.

    OpenCV's imwrite expects BGR channel order, while everything in our pipeline is
    RGB — hence the explicit conversion. Forgetting this is the classic "my saved
    images look red/blue-swapped" bug.
    """
    cv2.imwrite(path, cv2.cvtColor(overlay(image_rgb, amap, alpha), cv2.COLOR_RGB2BGR))
