"""Failure-case analysis: for a fitted method + category, find the worst
misranked test images — false positives (normal images with the highest anomaly
scores) and false negatives (anomalous images with the lowest scores) — and save
a labeled grid with overlays for visual inspection.

This is where failure MODES come from for the presentation: e.g. PaDiM's
cable_swap false negatives show *why* per-location Gaussians miss globally
inconsistent defects.

Usage: python scripts/analyze_failures.py --method padim --category grid [--top 3]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from anomalab.dataset import MVTecDataset, find_samples  # noqa: E402
from anomalab.models.autoencoder import AutoencoderDetector  # noqa: E402
from anomalab.models.padim import PaDiMDetector  # noqa: E402
from anomalab.models.patchcore import PatchCoreDetector  # noqa: E402

# method name -> (detector class, checkpoint filename). The AE saves as .pth for
# historical reasons; the embedding methods as .pt.
LOADERS = {
    "autoencoder": (AutoencoderDetector, "model.pth"),
    "padim": (PaDiMDetector, "model.pt"),
    "patchcore": (PatchCoreDetector, "model.pt"),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=list(LOADERS))
    ap.add_argument("--category", required=True)
    ap.add_argument("--root", type=Path, default=Path("data/mvtec_ad"))
    ap.add_argument("--results-dir", type=Path, default=Path("outputs"))
    ap.add_argument("--top", type=int, default=3)
    args = ap.parse_args()

    # Load the detector fitted by the corresponding run_* script.
    cls, fname = LOADERS[args.method]
    ckpt = args.results_dir / args.method / args.category / fname
    det = cls.load(ckpt)
    samples = find_samples(args.root / args.category)
    test = MVTecDataset([s for s in samples if s.split == "test"], image_size=256)

    # Score every test image once, keeping (score, index, item, map) tuples so we
    # can both rank and re-inspect the worst cases afterwards.
    scored = []
    for i in range(len(test)):
        item = test[i]
        score, amap = det.predict(item["image"])
        scored.append((score, i, item, amap))

    # Worst false positives: NORMAL images (label 0) with the HIGHEST scores —
    # ranked descending and taken from the top. Worst false negatives: ANOMALOUS
    # images with the LOWEST scores — ranked ascending.
    fps = sorted((s for s in scored if s[2]["label"] == 0), reverse=True)[: args.top]
    fns = sorted((s for s in scored if s[2]["label"] == 1))[: args.top]

    fig, axes = plt.subplots(2, args.top, figsize=(4 * args.top, 8))
    for row, (group, title) in enumerate([(fps, "False positives (normal, high score)"), (fns, "False negatives (anomalous, low score)")]):
        for col in range(args.top):
            ax = axes[row][col]
            ax.axis("off")
            if col >= len(group):
                continue
            score, _i, item, amap = group[col]
            img = item["image"].permute(1, 2, 0).numpy()
            mean = np.array([0.485, 0.456, 0.406])
            std = np.array([0.229, 0.224, 0.225])
            img = np.clip((img * std + mean) * 255, 0, 255).astype(np.uint8)
            mask = item["mask"][0].numpy()
            # Three layers of information in one view: the image, the GT mask (jet),
            # and the model's anomaly heat (hot colormap at low alpha).
            ax.imshow(img)
            ax.imshow(mask, cmap="jet", alpha=0.4)
            ax.imshow(amap, cmap="hot", alpha=0.25)
            ax.set_title(f"{item['defect_type']} score={score:.3f}", fontsize=8)
        axes[row][0].set_ylabel(title, fontsize=9)
    out = args.results_dir / args.method / args.category / "failures.png"
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
