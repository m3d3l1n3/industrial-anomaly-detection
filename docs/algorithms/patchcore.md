# PatchCore (implementation notes vs. paper)

Code: `src/anomalab/models/patchcore.py` (detector), `scripts/run_patchcore.py`,
tests in `tests/test_patchcore.py`. Paper: Roth et al., CVPR 2022 (arXiv:2106.08265).

## Pipeline
1. **Locally aware patch features (§3.1).** WRN-50-2 blocks `layer2` + `layer3`.
   Each block output is average-pooled over a 3x3 neighbourhood (stride 1, padding 1)
   so every spatial cell aggregates local context (bigger receptive field, robustness
   to small shifts, without losing resolution). The pooled layer3 map is bilinearly
   resized to layer2 resolution and concatenated → per-cell embedding, 1536 dims.
2. **Memory bank (Eq. 4).** All patch embeddings of all defect-free training images:
   (N_train * h * w, 1536).
3. **Greedy coreset (§3.2, Alg. 1).** Minimax k-center: repeatedly add the bank
   point maximizing the distance to its nearest already-selected point. Preserves
   feature-space coverage far better than random subsampling (paper Fig. 3), at
   ratio 0.1 by default.
4. **Scoring (Eq. 6).** Per test patch: distance to the *nearest* bank entry; the
   image is anomalous if *any* patch is far from everything normal ("total recall").
   Segmentation map: per-patch distances realigned, bilinearly upsampled, Gaussian
   smoothed (sigma=4, paper's value). Image score = max of the smoothed map.

## Why it usually beats PaDiM
- The bank is shared across locations: any normal patch anywhere in training data
  can vouch for a test patch → more nominal context, less sensitivity to alignment.
- No distribution assumption (Gaussians) — distances are non-parametric.
- Locally aware aggregation adds context PaDiM's single-cell embeddings lack.

## Memory / compute trade-offs
- Full bank (grid, 264 train imgs): 270k x 1536 x 4 B ≈ 1.7 GB.
- Coreset-10%: ~166 MB storage; per-image NN search 1024 x 27k matmul ≈ few ms.
- k-center fit cost: O(M * k) distance updates — the dominant fit cost (seconds to
  a minute on GPU); random subsampling would be near-instant but loses coverage.

## Deviations from the paper
- Eq. 7 softmax re-weighting of the max score: not implemented (plain max).
- Johnson-Lindenstrauss projection inside coreset selection: skipped (banks small).
- Everything else (hierarchies 2+3, 3x3 aggregation, greedy k-center, sigma=4
  smoothing, max aggregation) follows the paper.

## Results (2026-12-07, full details in `evaluation/experiments.md`)

| category | image AUROC | pixel AUROC | AUPRO | fit s | lat ms/img |
|---|---|---|---|---|---|
| grid | 0.993 | 0.979 | 0.922 | 380 | 33.1 |
| bottle | 1.000 | 0.987 | 0.944 | 256 | 28.2 |
| transistor | 1.000 | 0.975 | 0.948 | 244 | 31.1 |

Best method of the three on almost every metric. Latency is ~4-5x PaDiM's because of
the 27k-entry NN search per image (no approximate index); fit time is dominated by
the greedy k-center loop. Both are documented trade-offs, not errors.
