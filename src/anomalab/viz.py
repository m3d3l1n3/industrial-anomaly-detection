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
    """Resize an anomaly map to ``size`` = (width, height) with bilinear interpolation."""
    return cv2.resize(np.asarray(amap, dtype=np.float32), size, interpolation=cv2.INTER_LINEAR)


def colorize(amap: np.ndarray) -> np.ndarray:
    """(H, W) map -> (H, W, 3) uint8 JET heatmap, min-max normalized per map."""
    amap = np.asarray(amap, dtype=np.float32)
    lo, hi = float(amap.min()), float(amap.max())
    norm = np.zeros_like(amap) if hi <= lo else (amap - lo) / (hi - lo)
    return cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_JET)[:, :, ::-1]


def overlay(image_rgb: np.ndarray, amap: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Blend a heatmap over an RGB uint8 image; map is resized to the image if needed."""
    image_rgb = np.asarray(image_rgb)
    if amap.shape[:2] != image_rgb.shape[:2]:
        amap = upsample_map(amap, (image_rgb.shape[1], image_rgb.shape[0]))
    heat = colorize(amap)
    blended = cv2.addWeighted(image_rgb, 1 - alpha, heat, alpha, 0)
    return blended


def save_overlay(image_rgb: np.ndarray, amap: np.ndarray, path: str, alpha: float = 0.45) -> None:
    """Write an overlay image (RGB converted to BGR for OpenCV)."""
    cv2.imwrite(path, cv2.cvtColor(overlay(image_rgb, amap, alpha), cv2.COLOR_RGB2BGR))
