"""Smoke tests for PaDiM (uses the real pretrained backbone once — slow-ish first run
while torchvision downloads WRN-50-2 weights)."""

import numpy as np
import pytest

from anomalab.dataset import MVTecDataset, find_samples
from anomalab.models.padim import PaDiMDetector

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def detector(synthetic_root):
    samples = find_samples(synthetic_root / "synthetic")
    train = MVTecDataset([s for s in samples if s.split == "train"], image_size=64)
    det = PaDiMDetector(image_size=64, n_dims=100, device="cpu")
    info = det.fit(train, batch_size=8)
    return det, info


def test_fit_shapes(detector):
    det, info = detector
    assert info["n_train"] == 10
    h, w = det.map_size
    assert det.mu.shape == (h * w, 100)
    assert det.inv_cov.shape == (h * w, 100, 100)
    # covariance inverses are finite (regularization worked)
    assert torch_isfinite(det.inv_cov)


def torch_isfinite(t):
    import torch

    return bool(torch.isfinite(t).all())


def test_predict_shapes(detector):
    det, _ = detector
    score, amap = det.predict(torch_rand_img(3, 64, 64))
    assert isinstance(score, float) and score >= 0
    assert amap.shape == (64, 64)
    assert np.isfinite(amap).all()


def test_normal_vs_anomalous_separation(detector, synthetic_root):
    """The synthetic defects (colored blobs/dents) should score far above normals."""
    det, _ = detector
    samples = find_samples(synthetic_root / "synthetic")
    test = MVTecDataset([s for s in samples if s.split == "test"], image_size=64)
    normal = [det.predict(test[i]["image"])[0] for i in range(len(test)) if test[i]["label"] == 0]
    anom = [det.predict(test[i]["image"])[0] for i in range(len(test)) if test[i]["label"] == 1]
    assert min(anom) > max(normal), f"overlap: normals up to {max(normal):.2f}, anoms from {min(anom):.2f}"


def torch_rand_img(*shape):
    import torch

    return torch.rand(*shape)


def test_save_load_roundtrip(detector, tmp_path):
    det, _ = detector
    path = tmp_path / "padim.pt"
    det.save(path)
    det2 = PaDiMDetector.load(path, device="cpu")
    img = torch_rand_img(3, 64, 64)
    s1, _ = det.predict(img)
    s2, _ = det2.predict(img)
    assert s1 == pytest.approx(s2)
