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

# Three fake defect types; the names only need to be consistent between the
# test/ and ground_truth/ folder trees.
DEFECT_TYPES = ["scratch", "dent", "color"]


def make_normal(rng: np.random.Generator, size: int = 128) -> np.ndarray:
    """Create one defect-free image: a checkerboard-ish grid texture with mild noise.

    - `np.mgrid[0:size, 0:size]` builds coordinate grids yy, xx (each size x size).
    - `(xx // 16 + yy // 16) % 2 * 40` produces alternating 16px squares of two gray
      levels (0 or 40, added on top of a base of 150).
    - Gaussian noise (std 6) makes the texture look organic rather than sterile —
      a tiny bit of variation is what a "normal" class looks like in practice.
    """
    yy, xx = np.mgrid[0:size, 0:size]
    grid = (((xx // 16) + (yy // 16)) % 2) * 40
    noise = rng.normal(0, 6, (size, size))
    img = 150 + grid + noise
    return np.clip(img, 0, 255).astype(np.uint8)


def add_defect(rng: np.random.Generator, img: np.ndarray, defect: str) -> tuple[np.ndarray, np.ndarray]:
    """Draw a defect on the image; returns (image_with_defect, binary mask).

    Both the image and the mask are drawn with PIL so they stay perfectly aligned:
    whatever shape is painted on the image is painted with value 255 on the mask.
    The defect is placed at a random in-bounds center (`rng.integers`).
    """
    size = img.shape[0]
    out = Image.fromarray(img).convert("RGB")
    mask = Image.new("L", (size, size), 0)  # "L" = 8-bit grayscale, all background
    d_img, d_mask = ImageDraw.Draw(out), ImageDraw.Draw(mask)
    cx, cy = rng.integers(30, size - 30, 2)  # defect center, kept away from edges
    if defect == "scratch":
        # A short dark line at a random angle.
        pts = [(int(cx), int(cy)), (int(cx + rng.integers(20, 45)), int(cy + rng.integers(-30, 30)))]
        d_img.line(pts, fill=(30, 30, 30), width=3)
        d_mask.line(pts, fill=255, width=3)
    elif defect == "dent":
        # A filled gray disc.
        r = int(rng.integers(8, 16))
        d_img.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(80, 80, 80))
        d_mask.ellipse([cx - r, cy - r, cx + r, cy + r], fill=255)
    else:  # color stain
        # A filled disc of a random bright color.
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

    # train/good — only defect-free images, per the one-class protocol.
    (cat / "train" / "good").mkdir(parents=True)
    for i in range(args.n_train):
        Image.fromarray(make_normal(rng)).save(cat / "train" / "good" / f"{i:03d}.png")

    # test/good — defect-free test images (needed for the "normal" side of metrics).
    (cat / "test" / "good").mkdir(parents=True)
    for i in range(args.n_test // 2):
        Image.fromarray(make_normal(rng)).save(cat / "test" / "good" / f"{i:03d}.png")

    # test/<defect> + ground_truth/<defect> — anomalous images with aligned masks.
    # Each defect type gets the same number of images so the synthetic test set is
    # balanced across classes.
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
