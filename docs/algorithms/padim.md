# PaDiM (implementation notes vs. paper)

Code: `src/anomalab/models/padim.py` (detector), `src/anomalab/models/features.py`
(shared backbone), `scripts/run_padim.py` (train + evaluate), `tests/test_padim.py`.

## Pipeline
1. **Feature extraction.** Frozen ImageNet-pretrained WideResNet-50-2; forward hooks
   capture outputs of residual blocks `layer2` (32x32 @ 256px input) and `layer3`
   (16x16). Multi-scale features are bilinearly merged at layer-2 resolution, so each
   of the 32x32 = 1024 spatial cells is a *patch embedding* of 1536 channels
   (512 + 1024).
2. **Dimension reduction.** Per the paper, a seeded random subset of channels is kept
   (`n_dims=200`); random projection doubles as a mild ensemble.
3. **Gaussian estimation.** For each patch location l independently, the training
   embeddings x_l are assumed ~ N(mu_l, Sigma_l). mu_l is the sample mean; Sigma_l the
   sample covariance over the defect-free training images, regularized as
   Sigma + 0.01*I (paper's constant) so the inverse exists and is stable.
4. **Scoring.** Mahalanobis distance D(x) = sqrt((x-mu_l)^T Sigma_l^-1 (x-mu_l)).
   Unlike Euclidean distance, this measures atypicality in units of the *joint*
   variability of features: if two features always vary together, varying along that
   direction is cheap; varying against it is expensive.
5. **Maps & scores.** The 32x32 distance map is bilinearly upsampled to the input
   resolution; image score = map maximum (paper convention).

## Tensor shapes (at 256px input, defaults)
- backbone layer2: (B, 512, 32, 32); layer3: (B, 1024, 16, 16)
- merged: (B, 1536, 32, 32) -> projected (B, 200, 32, 32)
- fit: (N, 200, 32, 32) -> (L=1024, N, 200); mu (1024, 200); cov/inv (1024, 200, 200)
- predict: diff (1, 1024, 200) -> d2 via einsum -> map (32, 32) -> (256, 256)

## Deviations from arXiv:2011.08785
- layers {1,2,3} -> {2,3} (memory ~4x lower, anomalib default behavior).
- merge at largest (layer1) resolution -> layer2 resolution (4x fewer Gaussians).
- 550 -> 200 kept dims (scales with the smaller channel count).
- Everything else (random subset selection, 0.01 covariance regularization,
  Mahalanobis scoring, max aggregation) follows the paper.

## Complexity / memory
Fit: one backbone pass over N training images + covariance per location:
O(L * D^2 * N). Predict: one backbone pass + O(L * D^2) per image.
Stored model: L*D^2 floats = 1024*200*200*4 B ≈ 164 MB per category.

## Results
Measured on grid/bottle/transistor (2026-12-07, full details in
`evaluation/experiments.md`):

| category | image AUROC | pixel AUROC | AUPRO | fit s | lat ms/img |
|---|---|---|---|---|---|
| grid | 0.965 | 0.968 | 0.912 | 3.3 | 7.0 |
| bottle | 0.995 | 0.981 | 0.938 | 2.8 | 7.3 |
| transistor | 0.976 | 0.974 | 0.928 | 5.3 | 7.5 |

Overlays show tight hotspots on defects (e.g. `outputs/padim/grid/overlay_0.png`).
Latency is dominated by the per-image backbone forward (batching would reduce it);
fit is a single backbone pass + covariance estimation.
