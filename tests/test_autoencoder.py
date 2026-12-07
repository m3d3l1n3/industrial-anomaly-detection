"""Smoke tests for the autoencoder detector (tiny model, synthetic data)."""

import numpy as np

from anomalab.dataset import MVTecDataset, find_samples
from anomalab.models.autoencoder import AutoencoderDetector, ConvAutoencoder


def _tiny_detector(image_size=64):
    det = AutoencoderDetector(image_size=image_size, base=8, device="cpu")
    return det


def test_model_shapes():
    model = ConvAutoencoder(base=8)
    x = torch_rand(2, 3, 64, 64)
    out = model(x)
    assert out.shape == x.shape


def torch_rand(*shape):
    import torch

    return torch.rand(*shape)


def test_fit_predict_smoke(synthetic_root):
    samples = find_samples(synthetic_root / "synthetic")
    train = MVTecDataset([s for s in samples if s.split == "train"], image_size=64)
    test = MVTecDataset([s for s in samples if s.split == "test"], image_size=64)
    det = _tiny_detector()
    hist = det.fit(train, epochs=2, batch_size=4, seed=0, verbose=False)
    assert len(hist["history"]) == 2
    assert all(h["train_mse"] > 0 for h in hist["history"])

    score, amap = det.predict(test[0]["image"])
    assert isinstance(score, float) and score >= 0
    assert amap.shape == (64, 64)
    # anomaly maps are non-negative, finite
    assert np.isfinite(amap).all() and (amap >= 0).all()


def test_save_load_roundtrip(synthetic_root, tmp_path):
    samples = find_samples(synthetic_root / "synthetic")
    train = MVTecDataset([s for s in samples if s.split == "train"], image_size=64)
    det = _tiny_detector()
    det.fit(train, epochs=1, batch_size=4, seed=0, verbose=False)
    path = tmp_path / "ae.pth"
    det.save(path)
    det2 = AutoencoderDetector.load(path, device="cpu")
    img = train[0]["image"]
    s1, _ = det.predict(img)
    s2, _ = det2.predict(img)
    assert s1 == s2
