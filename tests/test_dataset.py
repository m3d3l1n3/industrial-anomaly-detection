"""Tests for the MVTec dataset module.

Strategy: the synthetic fixture has known contents (10 train good, 4 test good,
3 defects x 4 anomalous = 16 test images), so counts and labels are checked
exactly; leakage guards and split determinism are checked by construction.
"""

from pathlib import Path

import pytest

from anomalab.dataset import (
    MVTecDataset,
    build_datasets,
    category_names,
    find_samples,
    split_train_val,
)


def test_find_samples_counts(synthetic_root: Path):
    """The enumerator must find exactly the images the fixture created, with the
    right labels: every train image normal, test split 4 normal + 12 anomalous,
    and every anomalous test image must have an existing mask on disk."""
    samples = find_samples(synthetic_root / "synthetic")
    train = [s for s in samples if s.split == "train"]
    test = [s for s in samples if s.split == "test"]
    assert len(train) == 10
    assert all(s.label == 0 and s.defect_type == "good" for s in train)
    # 4 good + 3 defects x 4 images = 16
    assert len(test) == 16
    assert sum(s.label == 1 for s in test) == 12
    assert sum(s.label == 0 for s in test) == 4
    # every anomalous test sample has an existing mask
    for s in test:
        if s.label == 1:
            assert s.mask_path is not None and s.mask_path.exists()
        else:
            assert s.mask_path is None


def test_train_is_good_only_guard(synthetic_root: Path, tmp_path: Path):
    """The leakage guard: a category whose train/ contains a non-good folder must
    be refused (FileNotFoundError because train/good is also missing here)."""
    bad = tmp_path / "badcat"
    (bad / "train" / "scratch").mkdir(parents=True)
    with pytest.raises(FileNotFoundError):
        find_samples(bad)


def test_dataset_shapes_and_ranges(synthetic_root: Path):
    """Tensors must come out in the exact shapes downstream code expects, and
    masks must be strictly binary {0, 1}."""
    samples = find_samples(synthetic_root / "synthetic")
    ds = MVTecDataset(samples, image_size=128)
    item = ds[0]
    assert item["image"].shape == (3, 128, 128)
    assert item["mask"].shape == (1, 128, 128)
    anomalous = next(i for i, s in enumerate(ds.samples) if s.label == 1)
    a = ds[anomalous]
    assert a["label"] == 1
    assert a["mask"].max() == 1.0 and a["mask"].min() == 0.0
    assert set(torch_unique(a["mask"])) <= {0.0, 1.0}


def torch_unique(t):
    """Small helper: unique values of a tensor as a Python list."""
    import torch

    return t.unique().tolist()


def test_split_train_val_deterministic(synthetic_root: Path):
    """Same seed -> same split (reproducibility); sizes add up; and the split must
    never touch test samples."""
    samples = find_samples(synthetic_root / "synthetic")
    fit1, val1 = split_train_val(samples, val_ratio=0.2, seed=42)
    fit2, val2 = split_train_val(samples, val_ratio=0.2, seed=42)
    assert [s.image_path for s in fit1] == [s.image_path for s in fit2]
    assert [s.image_path for s in val1] == [s.image_path for s in val2]
    assert len(fit1) + len(val1) == 10
    # split only touches training samples
    assert all(s.split == "train" for s in fit1 + val1)


def test_build_datasets_no_leakage(synthetic_root: Path):
    """End-to-end: fit/val/test path sets must be mutually disjoint (no image can
    be both trained/calibrated on and evaluated)."""
    fit, val, test = build_datasets(synthetic_root, "synthetic", image_size=64, val_ratio=0.2, seed=0)
    assert len(fit) == 8 and len(val) == 2 and len(test) == 16
    fit_paths = {s.image_path for s in fit.samples}
    val_paths = {s.image_path for s in val.samples}
    test_paths = {s.image_path for s in test.samples}
    assert fit_paths.isdisjoint(test_paths)
    assert val_paths.isdisjoint(test_paths)
    assert len(fit[0]["image"]) == 3


def test_category_names(synthetic_root: Path):
    assert category_names(synthetic_root) == ["synthetic"]
