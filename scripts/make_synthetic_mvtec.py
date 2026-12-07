"""Generate a tiny synthetic dataset with the exact MVTec AD directory layout.

Purpose: run tests and pipeline smoke tests before the real MVTec AD archive
(>5 GB, form-gated download) is available. Not used for any benchmark numbers.

Each "normal" image is a grid texture; anomalous images get a small blob defect
with a matching ground-truth mask, in three fake defect types.

Usage: python scripts/make_synthetic_mvtec.py <out_root> [--n-train 24 --n-test 16]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

DEFECT_TYPES = ["scratch", "dent", "color"]


def make_normal(rng: np.random.Generator, size: int = 128) -> np.ndarray:
    """Grid texture with mild noise (uint8 HWC)."""
    yy, xx = np.mgrid[0:size, 0:size]
    grid = (((xx // 16) + (yy // 16)) % 2) * 40
    noise = rng.normal(0, 6, (size, size))
    img = 150 + grid + noise
    return np.clip(img, 0, 255).astype(np.uint8)


def add_defect(rng: np.random.Generator, img: np.ndarray, defect: str) -> tuple[np.ndarray, np.ndarray]:
    """Draw a defect on the image; returns (image, binary mask)."""
    size = img.shape[0]
    out = Image.fromarray(img).convert("RGB")
    mask = Image.new("L", (size, size), 0)
    d_img, d_mask = ImageDraw.Draw(out), ImageDraw.Draw(mask)
    cx, cy = rng.integers(30, size - 30, 2)
    if defect == "scratch":
        pts = [(int(cx), int(cy)), (int(cx + rng.integers(20, 45)), int(cy + rng.integers(-30, 30)))]
        d_img.line(pts, fill=(30, 30, 30), width=3)
        d_mask.line(pts, fill=255, width=3)
    elif defect == "dent":
        r = int(rng.integers(8, 16))
        d_img.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(80, 80, 80))
        d_mask.ellipse([cx - r, cy - r, cx + r, cy + r], fill=255)
    else:  # color stain
        r = int(rng.integers(6, 14))
        color = tuple(int(c) for c in rng.integers(180, 255, 3))
        d_img.ellipse([cx - r, cy - r, cx + r, cy + r], fill=color)
        d_mask.ellipse([cx - r, cy - r, cx + r, cy + r], fill=255)
    return np.asarray(out), (np.asarray(mask) > 127).astype(np.uint8) * 255


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out_root", type=Path)
    ap.add_argument("--n-train", type=int, default=24)
    ap.add_argument("--n-test", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    cat = args.out_root / "synthetic"
    (cat / "train" / "good").mkdir(parents=True)

    for i in range(args.n_train):
        Image.fromarray(make_normal(rng)).save(cat / "train" / "good" / f"{i:03d}.png")

    (cat / "test" / "good").mkdir(parents=True)
    for i in range(args.n_test // 2):
        Image.fromarray(make_normal(rng)).save(cat / "test" / "good" / f"{i:03d}.png")

    for j, defect in enumerate(DEFECT_TYPES):
        (cat / "test" / defect).mkdir(parents=True)
        (cat / "ground_truth" / defect).mkdir(parents=True)
        for i in range(args.n_test // 2):
            img = make_normal(rng)
            img, mask = add_defect(rng, img, defect)
            Image.fromarray(img).save(cat / "test" / defect / f"{j}_{i:03d}.png")
            Image.fromarray(mask).save(cat / "ground_truth" / defect / f"{j}_{i:03d}_mask.png")

    print(f"synthetic dataset written to {cat}")


if __name__ == "__main__":
    main()
