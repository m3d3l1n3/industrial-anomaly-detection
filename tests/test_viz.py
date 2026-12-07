"""Smoke tests for visualization utilities."""

import numpy as np

from anomalab.viz import colorize, overlay, upsample_map


def test_upsample_map_changes_size():
    amap = np.random.default_rng(0).random((8, 8)).astype(np.float32)
    up = upsample_map(amap, (32, 16))  # (width, height)
    assert up.shape == (16, 32)
    assert up.dtype == np.float32


def test_colorize_output_range():
    amap = np.arange(64, dtype=np.float32).reshape(8, 8)
    heat = colorize(amap)
    assert heat.shape == (8, 8, 3) and heat.dtype == np.uint8
    # constant map -> spatially uniform (each channel flat, no NaN propagation)
    const = colorize(np.ones((4, 4), dtype=np.float32))
    assert np.all(const == const[0, 0])


def test_overlay_resizes_and_blends():
    rng = np.random.default_rng(1)
    img = (rng.random((64, 64, 3)) * 255).astype(np.uint8)
    amap = rng.random((16, 16)).astype(np.float32)
    out = overlay(img, amap, alpha=0.5)
    assert out.shape == img.shape and out.dtype == np.uint8
