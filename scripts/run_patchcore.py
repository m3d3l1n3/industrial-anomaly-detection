"""Train PatchCore on one category and evaluate on its test set.

This is the standard "experiment runner" shape shared by all three methods
(run_autoencoder.py / run_padim.py / run_patchcore.py):
fit on training normals -> calibrate threshold on validation normals -> evaluate
on the test set -> save result.json + fitted model + sample overlays.

Usage: python scripts/run_patchcore.py --category grid [--root data/mvtec_ad]
       [--image-size 256] [--coreset-ratio 0.1] [--seed 0] [--save-overlays 6]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

# Make the src/ package importable when running this file directly.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from anomalab import metrics  # noqa: E402
from anomalab.dataset import build_datasets  # noqa: E402
from anomalab.models.patchcore import PatchCoreDetector  # noqa: E402
from anomalab.viz import save_overlay  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("data/mvtec_ad"))
    ap.add_argument("--category", required=True)
    ap.add_argument("--image-size", type=int, default=256)
    ap.add_argument("--coreset-ratio", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--val-ratio", type=float, default=0.1)
    ap.add_argument("--save-overlays", type=int, default=6)
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/patchcore"))
    args = ap.parse_args()

    # Three-way split from the leakage-safe builder:
    #   fit -> model training, val -> threshold calibration, test -> evaluation only.
    fit, val, test = build_datasets(
        args.root, args.category, image_size=args.image_size, val_ratio=args.val_ratio, seed=args.seed
    )
    print(f"{args.category}: fit={len(fit)} val={len(val)} test={len(test)}")

    det = PatchCoreDetector(image_size=args.image_size, coreset_ratio=args.coreset_ratio)
    t0 = time.perf_counter()
    info = det.fit(fit)
    fit_s = time.perf_counter() - t0  # wall-clock fit time, reported in the results
    print(f"fit: {info} in {fit_s:.1f}s")

    # Threshold calibration: score the held-out NORMAL validation images and take the
    # 99th percentile. The test set is not involved (no leakage).
    val_scores = np.array([det.predict(val[i]["image"])[0] for i in range(len(val))])
    threshold = metrics.calibrate_threshold(val_scores, q=0.99)

    # Evaluate every test image: score + map + wall latency (CUDA-synchronized so
    # the measurement includes GPU work still in flight).
    labels, scores, maps, masks, latencies = [], [], [], [], []
    for i in range(len(test)):
        item = test[i]
        t0 = time.perf_counter()
        score, amap = det.predict(item["image"])
        if torch.cuda.is_available():
            torch.cuda.synchronize()  # wait for queued GPU work to actually finish
        latencies.append(time.perf_counter() - t0)
        labels.append(item["label"])
        scores.append(score)
        maps.append(amap)
        masks.append(item["mask"][0].numpy())  # drop the (1,H,W) channel dim

    labels = np.array(labels)
    scores = np.array(scores)
    maps = np.stack(maps)    # (N_test, H, W) map array for pixel-level metrics
    masks = np.stack(masks)

    # One result dict per run — the single source of truth for docs/benchmarks.
    result = {
        "category": args.category,
        "method": "patchcore",
        "config": {
            "image_size": args.image_size, "coreset_ratio": args.coreset_ratio, "seed": args.seed,
            "val_ratio": args.val_ratio, "threshold_q": 0.99,
        },
        "fit_time_s": round(fit_s, 1),
        "image_auroc": metrics.image_auroc(labels, scores),
        "image_ap": metrics.image_ap(labels, scores),
        "pixel_auroc": metrics.pixel_auroc(maps, masks),
        "pixel_ap": metrics.pixel_ap(maps, masks),
        "aupro": metrics.aupro(maps, masks),
        "classification": metrics.classification_at_threshold(labels, scores, threshold),
        "pixel_stats": metrics.pixel_stats_at_threshold(maps, masks, threshold),
        "latency_ms_mean": float(np.mean(latencies) * 1000),
        "latency_ms_std": float(np.std(latencies) * 1000),
    }
    print(json.dumps(result, indent=2))

    # Persist everything another script or the demo may need: the numbers, and the
    # fitted model itself for later inference without refitting.
    out_dir = args.out_dir / args.category
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "result.json", "w") as f:
        json.dump(result, f, indent=2)
    det.save(out_dir / "model.pt")

    # Save a few qualitative overlays (anomalous test images) for visual inspection.
    # Note: dataset images are normalized, so we invert the normalization before
    # drawing (and clip — extreme normalized values would otherwise wrap around).
    saved = 0
    for i in range(len(test)):
        if saved >= args.save_overlays:
            break
        item = test[i]
        if item["label"] != 1:
            continue
        _, amap = det.predict(item["image"])
        img = item["image"].permute(1, 2, 0).numpy()  # CHW -> HWC for OpenCV/viz
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        img = np.clip((img * std + mean) * 255, 0, 255).astype(np.uint8)
        save_overlay(img, amap, str(out_dir / f"overlay_{saved}.png"))
        saved += 1
    print(f"saved {saved} overlays + result.json + model.pt to {out_dir}")


if __name__ == "__main__":
    main()
