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

# Normalization constants of the ImageNet dataset, on which our frozen backbone
# (WideResNet-50-2) was pretrained. Feeding images normalized with THESE values
# keeps them in the value distribution the backbone expects; using our own dataset's
# statistics would shift the features and degrade the pretrained representation.
IMAGENET_MEAN = (0.485, 0.456, 0.406)  # per-channel means (R, G, B)
IMAGENET_STD = (0.229, 0.224, 0.225)   # per-channel standard deviations

# Directory names as they appear in the MVTec AD archive. Kept as constants so the
# rest of the code never hard-codes path fragments twice.
TRAIN_DIR = "train"
TEST_DIR = "test"
GT_DIR = "ground_truth"
GOOD = "good"  # MVTec's name for the defect-free class


@dataclass(frozen=True)
class Sample:
    """One dataset sample (either split).

    A lightweight, immutable record describing WHERE an image lives on disk and HOW
    it is labelled, before any pixel data is loaded. `frozen=True` makes instances
    immutable — samples are value objects passed around between functions.
    """

    image_path: Path      # absolute path to the image file
    split: str            # "train" or "test" — which top-level folder it came from
    defect_type: str      # sub-folder name, e.g. "good", "broken_large"; "good" = defect-free
    label: int            # 0 = normal, 1 = anomalous (binary classification target)
    mask_path: Path | None  # path to the GT mask, or None for defect-free samples (no mask exists)


def _mask_for(image_path: Path, category_root: Path) -> Path | None:
    """Ground-truth mask path for a test image, or None if the sample is defect-free.

    MVTec's naming convention: for `test/<defect>/<stem>.png` the mask is
    `ground_truth/<defect>/<stem>_mask.png`. We reconstruct that path from the test
    image's path; defect-free ("good") images have no mask, so we return None.
    """
    if image_path.parent.name == GOOD:
        return None
    # Path of the image *relative to the test root*, e.g. "broken_large/000.png"...
    rel = image_path.relative_to(category_root / TEST_DIR)
    # ...then swap the root from test/ to ground_truth/ and append the "_mask" suffix.
    return category_root / GT_DIR / rel.parent / f"{image_path.stem}_mask.png"


def find_samples(category_root: Path | str) -> list[Sample]:
    """Enumerate all train/test samples of one category, in sorted path order.

    This is the single place that knows the on-disk layout. Everything downstream
    (datasets, splits, evaluation) consumes the list of `Sample` records it returns.

    The function also acts as a LEAKAGE GUARD: by construction it only ever returns
    `train/good` images as training data, and it *refuses* to run if someone placed
    anomalous folders under `train/` — that would violate the one-class setting.
    """
    category_root = Path(category_root)
    samples: list[Sample] = []

    # --- training images (must be defect-free) -------------------------------
    train_good = category_root / TRAIN_DIR / GOOD
    if not train_good.is_dir():
        raise FileNotFoundError(f"missing training folder: {train_good}")
    # Defensive check: in the MVTec protocol train/ contains ONLY the "good" class.
    # If a non-good folder exists there, the dataset was prepared wrongly (or someone
    # is accidentally leaking defect information into training) — fail loudly.
    train_others = [p for p in (category_root / TRAIN_DIR).iterdir() if p.is_dir() and p.name != GOOD]
    if train_others:
        raise ValueError(f"unexpected non-good train folders: {[p.name for p in train_others]}")

    # `sorted(...)` gives a deterministic order: the same list on every machine/run,
    # which keeps splits and reports reproducible.
    for path in sorted(train_good.glob("*.*")):
        samples.append(Sample(path, TRAIN_DIR, GOOD, 0, None))

    # --- test images (normal + anomalous) ------------------------------------
    # Each sub-folder of test/ is one defect type; the folder name IS the label.
    test_root = category_root / TEST_DIR
    for defect_dir in sorted(p for p in test_root.iterdir() if p.is_dir()):
        for path in sorted(defect_dir.glob("*.*")):
            label = 0 if defect_dir.name == GOOD else 1
            samples.append(Sample(path, TEST_DIR, defect_dir.name, label, _mask_for(path, category_root)))

    return samples


def category_names(root: Path | str) -> list[str]:
    """Available category folder names under the dataset root (e.g. ["bottle", "grid", ...])."""
    return sorted(p.name for p in Path(root).iterdir() if p.is_dir())


class MVTecDataset(Dataset):
    """Torch dataset of MVTec samples.

    Implements PyTorch's `Dataset` protocol: `__len__` + `__getitem__`, so it can be
    used directly with `DataLoader` for batching/shuffling.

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
        """Load one image as a normalized (3, H, W) float tensor.

        Steps:
        1. Open with PIL and force RGB (MVTec images are color; `convert("RGB")` is a
           no-op then, but protects against accidental grayscale files).
        2. Resize to image_size x image_size with BILINEAR interpolation — smooth
           resampling appropriate for continuous pixel intensities.
        3. Scale from uint8 [0,255] to float [0,1] and convert to a torch tensor.
        4. Permute HWC -> CHW: PyTorch convolutions expect (channels, height, width).
        5. Normalize with ImageNet mean/std so the frozen backbone sees familiar data.
        """
        img = Image.open(path).convert("RGB").resize(
            (self.image_size, self.image_size), Image.BILINEAR
        )
        arr = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0)
        arr = arr.permute(2, 0, 1)  # HWC -> CHW
        if self.normalize:
            # .view(3, 1, 1) broadcasts the per-channel constants across H and W.
            mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(3, 1, 1)
            std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(3, 1, 1)
            arr = (arr - mean) / std
        return arr

    def _load_mask(self, sample: Sample) -> torch.Tensor:
        """Load the ground-truth mask as a (1, H, W) float tensor with values in {0.0, 1.0}.

        Two cases:
        - Defect-free sample (mask_path is None): return an all-zeros mask of the
          right shape, so every sample has a mask tensor and pixel metrics can
          treat "no defect" uniformly.
        - Anomalous: load, resize with NEAREST neighbor (masks are LABELS — bilinear
          interpolation would invent fractional classes), and binarize with > 127
          (MVTec masks are stored as 0/255 images; the threshold cleans up any
          anti-aliased edges).
        """
        if sample.mask_path is None:
            return torch.zeros(1, self.image_size, self.image_size, dtype=torch.float32)
        mask = Image.open(sample.mask_path).convert("L").resize(
            (self.image_size, self.image_size), Image.NEAREST
        )
        arr = (np.asarray(mask) > 127).astype(np.float32)
        return torch.from_numpy(arr).unsqueeze(0)  # add channel dim: (H,W) -> (1,H,W)

    def __getitem__(self, idx: int) -> dict:
        """Assemble the sample dict for index `idx` (called by DataLoader workers)."""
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

    Why this exists — the leakage story:
    - `fit` part: the model's actual training data (AE optimization / Gaussian or
      memory-bank estimation).
    - `val` part: held-out NORMAL images used only to calibrate the classification
      threshold (see metrics.calibrate_threshold).

    Because both parts come exclusively from `train/good`, the threshold never sees
    anomalous images nor any test data. The split is seeded, so it is identical on
    every run — determinism is what makes the reported results reproducible.
    """
    train = [s for s in samples if s.split == TRAIN_DIR]
    rng = np.random.default_rng(seed)      # seeded generator -> reproducible permutation
    idx = rng.permutation(len(train))      # shuffled indices into the train list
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
    """Build (train_fit, train_val, test) datasets for one category.

    This is the entry point every run_* script uses. Note the three-way split:
    fit -> model training; val -> threshold calibration; test -> evaluation only.
    """
    samples = find_samples(Path(root) / category)
    fit_samples, val_samples = split_train_val(samples, val_ratio=val_ratio, seed=seed)
    test_samples = [s for s in samples if s.split == TEST_DIR]
    return (
        MVTecDataset(fit_samples, image_size),
        MVTecDataset(val_samples, image_size),
        MVTecDataset(test_samples, image_size),
    )
