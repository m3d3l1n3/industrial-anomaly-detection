"""Tests for PatchCore: k-center properties + detector smoke/separation tests.

Uses the real pretrained backbone (marked slow).
"""

import numpy as np
import pytest
import torch

from anomalab.dataset import MVTecDataset, find_samples
from anomalab.models.patchcore import PatchCoreDetector

pytestmark = pytest.mark.slow


def test_greedy_kcenter_covers_better_than_random():
    """On clustered toy data, k-center's max min-distance should beat random choice."""
    g = torch.Generator().manual_seed(3)
    clusters = torch.randn(8, 500, 16, generator=g) + torch.randn(8, 1, 16, generator=g) * 5
    data = clusters.reshape(-1, 16)
    k = 40
    sel = PatchCoreDetector._greedy_kcenter(data.cuda() if torch.cuda.is_available() else data, k, seed=0)
    device = sel.device

    def coverage(points):
        d2 = torch.cdist(data.to(device), points.to(device))
        return d2.min(dim=1).values.max().item()

    rng = np.random.default_rng(1)
    random_cov = min(
        coverage(data[torch.from_numpy(rng.choice(len(data), k, replace=False))]) for _ in range(3)
    )
    kcenter_cov = coverage(sel)
    assert kcenter_cov <= random_cov + 1e-5


@pytest.fixture(scope="module")
def detector(synthetic_root):
    samples = find_samples(synthetic_root / "synthetic")
    train = MVTecDataset([s for s in samples if s.split == "train"], image_size=64)
    det = PatchCoreDetector(image_size=64, coreset_ratio=0.5, device="cpu")
    info = det.fit(train, batch_size=4, seed=0)
    return det, info


def test_fit_shapes(detector):
    det, info = detector
    assert info["memory_bank"] == 10 * det.map_size[0] * det.map_size[1]
    assert info["coreset"] == max(1, round(info["memory_bank"] * 0.5))
    assert det.bank.shape == (info["coreset"], info["dims"])


def test_predict_shapes(detector):
    det, _ = detector
    score, amap = det.predict(torch.rand(3, 64, 64))
    assert isinstance(score, float) and score >= 0
    assert amap.shape == (64, 64)
    assert np.isfinite(amap).all()


def test_normal_vs_anomalous_separation(detector, synthetic_root):
    det, _ = detector
    samples = find_samples(synthetic_root / "synthetic")
    test = MVTecDataset([s for s in samples if s.split == "test"], image_size=64)
    normal = [det.predict(test[i]["image"])[0] for i in range(len(test)) if test[i]["label"] == 0]
    anom = [det.predict(test[i]["image"])[0] for i in range(len(test)) if test[i]["label"] == 1]
    assert min(anom) > max(normal), f"overlap: normals up to {max(normal):.3f}, anoms from {min(anom):.3f}"


def test_save_load_roundtrip(detector, tmp_path):
    det, _ = detector
    path = tmp_path / "patchcore.pt"
    det.save(path)
    det2 = PatchCoreDetector.load(path, device="cpu")
    img = torch.rand(3, 64, 64)
    s1, _ = det.predict(img)
    s2, _ = det2.predict(img)
    assert s1 == pytest.approx(s2)
