"""Explore an MVTec-layout dataset: print per-split statistics and save a
visualization grid of normal / anomalous images with ground-truth masks.

Usage: python scripts/explore_dataset.py <root> [--categories grid bottle transistor]
       [--out outputs/explore.png] [--per-category 4]
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # render to files without opening windows (headless-friendly)
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from anomalab.dataset import MVTecDataset, category_names, find_samples


def print_stats(root: Path, categories: list[str]) -> None:
    """Tabulate how many images exist per (split, label, defect type)."""
    print(f"{'category':<14} {'split':<6} {'label':<9} {'defect':<14} {'count':>5}")
    for cat in categories:
        samples = find_samples(root / cat)
        counts = Counter((s.split, s.label, s.defect_type) for s in samples)
        for (split, label, defect), n in sorted(counts.items()):
            print(f"{cat:<14} {split:<6} {'anom' if label else 'normal':<9} {defect:<14} {n:>5}")
        print()


def save_grid(root: Path, categories: list[str], out: Path, per_category: int) -> None:
    """Save a figure: per category, a row of triples (image | mask | overlay).

    The picker takes half normal samples and half anomalous (in sorted order) so a
    row shows both sides of the problem. Masks are overlaid with alpha=0.45 to make
    misalignment between image and mask visually obvious (a data-quality check).
    """
    n_rows = len(categories)
    fig, axes = plt.subplots(
        n_rows, per_category * 3, figsize=(3 * per_category, 3 * n_rows), squeeze=False
    )
    for r, cat in enumerate(categories):
        samples = find_samples(root / cat)
        anomalous = [s for s in samples if s.split == "test" and s.label == 1]
        normal = [s for s in samples if s.label == 0]
        picked = (normal[: per_category // 2] + anomalous)[:per_category]
        ds = MVTecDataset(picked, image_size=256, normalize=False)  # raw pixels for display
        for c in range(per_category):
            ax_img, ax_mask, ax_ov = axes[r][3 * c : 3 * c + 3]
            for ax in (ax_img, ax_mask, ax_ov):
                ax.axis("off")
            if c >= len(ds):
                continue
            item = ds[c]
            img = item["image"].permute(1, 2, 0).numpy()
            mask = item["mask"][0].numpy()
            ax_img.imshow(img)
            ax_img.set_title(f"{cat}/{picked[c].defect_type}", fontsize=8)
            ax_mask.imshow(mask, cmap="gray")
            ax_ov.imshow(img)
            ax_ov.imshow(mask, cmap="jet", alpha=0.45)
    fig.suptitle("image | ground-truth mask | overlay")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)
    print(f"saved visualization to {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--categories", nargs="*", default=None)
    ap.add_argument("--out", type=Path, default=Path("outputs/explore.png"))
    ap.add_argument("--per-category", type=int, default=4)
    args = ap.parse_args()

    categories = args.categories or category_names(args.root)
    print_stats(args.root, categories)
    save_grid(args.root, categories, args.out, args.per_category)


if __name__ == "__main__":
    main()
