# Autoencoder baseline

Code: `src/anomalab/models/autoencoder.py` (model + detector), `scripts/run_autoencoder.py`
(train + evaluate), tests in `tests/test_autoencoder.py`.

## Architecture
Input 256x256 RGB (ImageNet-normalized). Four stride-2 conv blocks
(3→32→64→128→256 channels, BatchNorm + ReLU) downsample to a 16x16x256 bottleneck;
a symmetric decoder with bilinear upsampling + conv produces the reconstruction.
We use upsample+conv instead of ConvTranspose to avoid checkerboard artifacts.
Loss: MSE (mean squared error) between input and reconstruction. Optimizer: Adam, lr 1e-3.

## Why reconstruction error indicates anomalies
The network only ever sees defect-free training images, so it learns the manifold of
normal appearance — a compact code from which normal images can be reconstructed.
A defect (scratch, missing piece, contamination) lies off that manifold; the decoder,
forced through the bottleneck, "fills in" normal content instead, producing a large
error exactly at the defect. Per-pixel MSE → anomaly map; max of the Gaussian-smoothed
map → image score.

## Limitations (observed, not just theoretical)
1. **High-frequency content is systematically blurred**, so error fires on every sharp
   edge — visible in `outputs/autoencoder/grid/overlay_*.png`, where all grid wires
   glow, not just the defect. This is why pixel metrics are much weaker than image
   metrics on texture categories.
2. **Over-generalization**: AEs can reconstruct anomalies they never saw.
3. **Score scale is dataset-dependent** → thresholds must be recalibrated per category.

## Results (measured, see evaluation/experiments.md)
| category | image AUROC | image AP | pixel AUROC | AUPRO | latency (ms/img) |
|---|---|---|---|---|---|
| grid | 0.967 | 0.988 | 0.689 | 0.499 | 1.78 |
| bottle | 0.858 | 0.955 | 0.786 | 0.509 | 2.02 |
| transistor | 0.565 | 0.542 | 0.610 | 0.398 | 2.05 |

Fit time 160–280 s per category (50 epochs, data loading dominates — not yet
optimized). Transistor is near chance at image level: reconstruction quality barely
differs between good and defective boards.

## Deviations from "classic" AE baselines
None major; single-scale error map, no skip connections, no perceptual loss — kept
deliberately simple as required.
