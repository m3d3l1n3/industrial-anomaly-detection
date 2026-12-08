"""Tests for metrics. Ground truths are constructed so exact values are known —
e.g. the AUPRO test builds a defect region + noise whose PRO-FPR curve is
computable by hand (see the docstring of test_aupro_partial_coverage).
"""

import numpy as np
import pytest

from anomalab.metrics import (
    aupro,
    calibrate_threshold,
    classification_at_threshold,
    image_ap,
    image_auroc,
    pixel_ap,
    pixel_auroc,
    pixel_stats_at_threshold,
)


def test_image_auroc_perfect_and_reversed():
    """Perfectly ordered scores -> AUROC 1; perfectly inverted -> 0 (rank-based, so
    any monotone shift of the scores gives the same result)."""
    labels = np.array([0, 0, 0, 1, 1, 1])
    perfect = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    assert image_auroc(labels, perfect) == pytest.approx(1.0)
    assert image_auroc(labels, -perfect) == pytest.approx(0.0)
    assert image_auroc(labels, perfect + 1e9) == pytest.approx(1.0)


def test_image_auroc_midrank():
    # All scores tied -> no ranking information -> chance level 0.5.
    labels = np.array([0, 0, 1, 1])
    scores = np.array([0.5, 0.5, 0.5, 0.5])
    assert image_auroc(labels, scores) == pytest.approx(0.5)


def test_image_auroc_requires_both_classes():
    """AUROC with a single class is undefined and must raise, not return garbage."""
    with pytest.raises(ValueError):
        image_auroc(np.zeros(4), np.arange(4.0))


def test_image_ap_perfect():
    labels = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.4, 0.6, 0.9])
    assert image_ap(labels, scores) == pytest.approx(1.0)


def test_pixel_metrics_perfect():
    """A map that equals the mask (plus tiny noise to break ties) must score 1.0 on
    both pixel AUROC and pixel AP."""
    rng = np.random.default_rng(0)
    mask = np.zeros((2, 32, 32))
    mask[:, 10:20, 10:20] = 1
    amap = mask + rng.normal(0, 0.01, mask.shape)  # defect pixels score highest
    assert pixel_auroc(amap, mask) == pytest.approx(1.0)
    assert pixel_ap(amap, mask) == pytest.approx(1.0)


def test_aupro_perfect_map():
    # One defect region; map equals the mask -> PRO=1 until FPR>0.
    mask = np.zeros((1, 16, 16))
    mask[0, 4:8, 4:8] = 1
    amap = mask.copy()
    assert aupro(amap, mask, fpr_limit=0.3) == pytest.approx(1.0)


def test_aupro_partial_coverage():
    """One 4x4 region; half of it scores 1.0, the other half 0.3, plus 10 warm
    background pixels at 0.5.

    Hand-computed PRO-FPR curve: (0,0) -> (0, 0.5) -> (1/24, 0.5) -> (1/24, 1) -> (1, 1),
    because the background has 240 px and 10 of them exceed the low-threshold block.
    Area to FPR=0.3: 0.5*(1/24) + (0.3 - 1/24)*1 = 67/240; normalized by 0.3 -> 67/72.
    """
    mask = np.zeros((1, 16, 16))
    mask[0, 2:6, 2:6] = 1
    amap = np.zeros((1, 16, 16))
    region_idx = np.flatnonzero(mask[0].ravel())
    amap[0].ravel()[region_idx[:8]] = 1.0   # half the region hot
    amap[0].ravel()[region_idx[8:]] = 0.3   # other half warm
    bg_idx = np.flatnonzero(mask[0].ravel() == 0)[:10]
    amap[0].ravel()[bg_idx] = 0.5           # some background noise

    assert aupro(amap, mask, fpr_limit=0.3) == pytest.approx(67 / 72, abs=1e-9)


def test_aupro_needs_component_and_background():
    """Degenerate inputs (no defect region, or no background) must raise."""
    with pytest.raises(ValueError):
        aupro(np.zeros((1, 8, 8)), np.zeros((1, 8, 8)))


def test_classification_at_threshold():
    """Confusion-matrix arithmetic on a hand-checkable example: 1 TP, 1 FP, 1 FN,
    1 TN -> precision = recall = f1 = accuracy = 0.5."""
    labels = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.9, 0.8, 0.4])
    stats = classification_at_threshold(labels, scores, threshold=0.5)
    assert (stats["tp"], stats["fp"], stats["fn"], stats["tn"]) == (1, 1, 1, 1)
    assert stats["precision"] == pytest.approx(0.5)
    assert stats["recall"] == pytest.approx(0.5)
    assert stats["f1"] == pytest.approx(0.5)
    assert stats["accuracy"] == pytest.approx(0.5)


def test_pixel_stats_at_threshold():
    """IoU denominator includes BOTH error types: 1 TP / (1 TP + 1 FP + 3 FN) = 0.2,
    which differs from F1 (0.333...) — a common confusion worth pinning in a test."""
    mask = np.zeros((1, 4, 4))
    mask[0, :2, :2] = 1
    amap = np.zeros((1, 4, 4))
    amap[0, 0, 0] = 1.0  # 1 TP
    amap[0, 3, 3] = 1.0  # 1 FP
    stats = pixel_stats_at_threshold(amap, mask, threshold=0.5)
    assert stats["precision"] == pytest.approx(0.5)
    assert stats["recall"] == pytest.approx(0.25)
    assert stats["iou"] == pytest.approx(0.2)


def test_calibrate_threshold_uses_only_val_normals():
    """The threshold is a quantile of the provided (normal-only) scores; it must
    never exceed the observed maximum, and empty input must raise."""
    val = np.array([0.1, 0.2, 0.3, 0.4])
    t = calibrate_threshold(val, q=0.99)
    assert t == pytest.approx(np.quantile(val, 0.99))
    assert t <= val.max()
    t = calibrate_threshold(np.concatenate([val, [10.0]]), q=0.5)
    assert t == pytest.approx(np.quantile(np.concatenate([val, [10.0]]), 0.5))
    with pytest.raises(ValueError):
        calibrate_threshold(np.array([]))
