"""Smoke tests for the autoencoder detector (tiny model, synthetic data).

These verify plumbing (shapes, save/load roundtrip, non-negative maps), not
accuracy — the synthetic textures are too trivial to benchmark against.
"""

import numpy as np

from anomalab.dataset import MVTecDataset, find_samples
from anomalab.models.autoencoder import AutoencoderDetector, ConvAutoencoder


def _tiny_detector(image_size=64):
    """A small detector for tests: base=8 keeps the model tiny and CPU-fast."""
    det = AutoencoderDetector(image_size=image_size, base=8, device="cpu")
    return det


def torch_rand(*shape):
    """Helper: uniform random torch tensor (imported lazily to keep module import
    light for the non-torch tests)."""
    import torch

    return torch.rand(*shape)


def test_model_shapes():
    """The reconstruction must come out at the same shape it went in."""
    model = ConvAutoencoder(base=8)
    x = torch_rand(2, 3, 64, 64)
    out = model(x)
    assert out.shape == x.shape


def test_fit_predict_smoke(synthetic_root):
    """Two-epoch fit must run end-to-end and produce a valid (score, map) pair."""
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
    """A detector reloaded from disk must produce IDENTICAL predictions — this
    catches save/load bugs like forgetting to persist `base` (which would rebuild
    the wrong architecture)."""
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
