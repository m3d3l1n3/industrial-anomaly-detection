"""MVTec AD dataset loading.

Expected layout (MVTec AD standard)::

    <root>/<category>/
        train/good/<name>.png                 # defect-free training images
        test/<defect_type>/<name>.png         # test images (good + defects)
        ground_truth/<defect_type>/<name>_mask.png   # GT masks (test, defects only)

Leakage rules enforced by design:
- `train/` contains only the `good` class by construction; we additionally refuse
  any non-good training folder.
- Test images and ground-truth masks are returned for *evaluation only*; nothing in
  this module fits statistics or thresholds on them.

Images are resized to `image_size` x `image_size` and normalized with ImageNet
statistics so they can feed pretrained backbones directly.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

TRAIN_DIR = "train"
TEST_DIR = "test"
GT_DIR = "ground_truth"
GOOD = "good"


@dataclass(frozen=True)
class Sample:
    """One dataset sample (either split)."""

    image_path: Path
    split: str  # "train" or "test"
    defect_type: str  # "good" for defect-free
    label: int  # 0 = normal, 1 = anomalous
    mask_path: Path | None  # None for defect-free samples


def _mask_for(image_path: Path, category_root: Path) -> Path | None:
    """Ground-truth mask path for a test image, or None if the sample is defect-free."""
    if image_path.parent.name == GOOD:
        return None
    rel = image_path.relative_to(category_root / TEST_DIR)
    return category_root / GT_DIR / rel.parent / f"{image_path.stem}_mask.png"


def find_samples(category_root: Path | str) -> list[Sample]:
    """Enumerate all train/test samples of one category, in sorted path order."""
    category_root = Path(category_root)
    samples: list[Sample] = []

    train_good = category_root / TRAIN_DIR / GOOD
    if not train_good.is_dir():
        raise FileNotFoundError(f"missing training folder: {train_good}")
    # Training must be defect-free by definition of the problem setting.
    train_others = [p for p in (category_root / TRAIN_DIR).iterdir() if p.is_dir() and p.name != GOOD]
    if train_others:
        raise ValueError(f"unexpected non-good train folders: {[p.name for p in train_others]}")

    for path in sorted(train_good.glob("*.*")):
        samples.append(Sample(path, TRAIN_DIR, GOOD, 0, None))

    test_root = category_root / TEST_DIR
    for defect_dir in sorted(p for p in test_root.iterdir() if p.is_dir()):
        for path in sorted(defect_dir.glob("*.*")):
            label = 0 if defect_dir.name == GOOD else 1
            samples.append(Sample(path, TEST_DIR, defect_dir.name, label, _mask_for(path, category_root)))

    return samples


def category_names(root: Path | str) -> list[str]:
    """Available category folder names under the dataset root."""
    return sorted(p.name for p in Path(root).iterdir() if p.is_dir())


class MVTecDataset(Dataset):
    """Torch dataset of MVTec samples.

    Returns dicts with:
    - ``image``: float tensor (3, H, W), ImageNet-normalized
    - ``mask``: float tensor (1, H, W) in {0, 1}; all-zeros for defect-free samples
    - ``label``: 0/1
    - ``defect_type``: str
    - ``image_path``: str (original path, useful for reporting)
    """

    def __init__(self, samples: list[Sample], image_size: int = 256, normalize: bool = True):
        self.samples = samples
        self.image_size = image_size
        self.normalize = normalize

    def __len__(self) -> int:
        return len(self.samples)

    def _load_image(self, path: Path) -> torch.Tensor:
        img = Image.open(path).convert("RGB").resize(
            (self.image_size, self.image_size), Image.BILINEAR
        )
        arr = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0)
        arr = arr.permute(2, 0, 1)  # HWC -> CHW
        if self.normalize:
            mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(3, 1, 1)
            std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(3, 1, 1)
            arr = (arr - mean) / std
        return arr

    def _load_mask(self, sample: Sample) -> torch.Tensor:
        if sample.mask_path is None:
            return torch.zeros(1, self.image_size, self.image_size, dtype=torch.float32)
        mask = Image.open(sample.mask_path).convert("L").resize(
            (self.image_size, self.image_size), Image.NEAREST
        )
        arr = (np.asarray(mask) > 127).astype(np.float32)
        return torch.from_numpy(arr).unsqueeze(0)

    def __getitem__(self, idx: int) -> dict:
        s = self.samples[idx]
        return {
            "image": self._load_image(s.image_path),
            "mask": self._load_mask(s),
            "label": s.label,
            "defect_type": s.defect_type,
            "image_path": str(s.image_path),
        }


def split_train_val(
    samples: list[Sample], val_ratio: float = 0.1, seed: int = 0
) -> tuple[list[Sample], list[Sample]]:
    """Random split of *training* samples (all normal) into fit/validation parts.

    The validation part is used for threshold calibration (Phase 2) — never test data.
    """
    train = [s for s in samples if s.split == TRAIN_DIR]
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(train))
    n_val = int(round(len(train) * val_ratio))
    val_idx, fit_idx = idx[:n_val], idx[n_val:]
    return [train[i] for i in fit_idx], [train[i] for i in val_idx]


def build_datasets(
    root: Path | str,
    category: str,
    image_size: int = 256,
    val_ratio: float = 0.1,
    seed: int = 0,
) -> tuple[MVTecDataset, MVTecDataset, MVTecDataset]:
    """Build (train_fit, train_val, test) datasets for one category."""
    samples = find_samples(Path(root) / category)
    fit_samples, val_samples = split_train_val(samples, val_ratio=val_ratio, seed=seed)
    test_samples = [s for s in samples if s.split == TEST_DIR]
    return (
        MVTecDataset(fit_samples, image_size),
        MVTecDataset(val_samples, image_size),
        MVTecDataset(test_samples, image_size),
    )
