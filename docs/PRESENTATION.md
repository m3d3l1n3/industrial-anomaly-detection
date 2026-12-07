# Presentation & defense material

Story: **learn normality → flag deviations**. Cold-start industrial inspection:
only defect-free training images; defects are rare, diverse, unlabelled.

## 1. Problem motivation
- Industrial QA: miss a defect → faulty product ships; false alarm → wasted product.
- Cannot collect/label every defect type → classic supervised classification fails.
- Setting: one-class / cold-start anomaly detection (MVTec AD protocol).

## 2. Objectives
Image-level score + classification, pixel-level localization + heatmap overlay,
honest evaluation (no leakage), comparison of three method families.

## 3. Dataset
MVTec AD: 15 categories × ~normal-only train / labelled test with pixel masks.
We benchmark 7: 3 textures (grid, carpet, leather) + 4 objects (bottle,
transistor, cable, capsule). Numbers: `docs/datasets/mvtec_ad.md`.

## 4. Methods (one slide each; details in docs/algorithms/)
1. **Autoencoder** — reconstruct normals; error = anomaly. Weakness: blurs sharp
   detail → error fires on edges, not defects; fails on stochastic texture.
2. **PaDiM** — per-patch multivariate Gaussian on pretrained WRN-50 features;
   Mahalanobis distance. Fast fit, strong localization; per-location models miss
   global inconsistencies (cable_swap!).
3. **PatchCore** — memory bank of all normal patch embeddings, greedy k-center
   coreset, nearest-neighbour distance. Best quality; pays in fit time + latency.

## 5. Evaluation methodology
- Threshold-free: image/pixel AUROC, AP, AUPRO (PRO integrated to FPR 0.3).
- Classification: threshold = 99th percentile of held-out *training-normal* scores
  (test set never used → no leakage).
- Latency: per-image wall time on RTX 4070 Ti SUPER; fit time measured.

## 6. Results (7-category means, 2026-12-07 runs)
| method | image AUROC | pixel AUROC | AUPRO | latency | fit |
|---|---|---|---|---|---|
| autoencoder | 0.713 | 0.715 | 0.479 | ~2 ms | 3–6 min |
| PaDiM | 0.957 | 0.979 | 0.930 | ~7 ms | 3–6 s |
| PatchCore | 0.995 | 0.985 | 0.941 | 28–39 ms | 4–7 min |

Full table + figure: `docs/evaluation/experiments.md`, `outputs/benchmark/summary_7cat.png`.

## 7. Failure cases (from actual analysis)
- AE on carpet: AUROC 0.53 = chance (texture defects reconstruct "well enough").
- PaDiM on cable_swap: locally-normal wire arrangement, globally wrong → 0.887
  vs PatchCore 0.996 (shared memory bank catches it).
- PatchCore FP on carpet: unusual but valid yarn patterns score high.

## 8. Limitations & improvements
- PatchCore latency (no approximate NN index), fit cost (k-center).
- No distribution adaptation (features are ImageNet-frozen); EfficientAD-style
  distillation or flow-based adaptation could help (reference only).
- Robustness to lighting/camera changes untested (extension).

## 9. Likely questions & suggested answers
- **Why does the AE fail?** Bottleneck preserves low-frequency structure; high-freq
  defects get reconstructed away or error diffuses over edges → poor pixel metrics.
- **Why is PatchCore better than PaDiM?** Non-parametric, shared across locations,
  keeps full-dim embeddings ("total recall"), coreset keeps coverage.
- **Is your threshold tuned on test data?** No — 99th percentile of validation
  normals (split from train), disjoint from fit and test.
- **Why is AUPRO needed?** Pixel AUROC is dominated by easy background; AUPRO
  requires each connected defect region to be found.
- **Deviations from the papers?** Documented per method in docs/algorithms/
  (layers 2+3, 200 dims, no Eq. 7 reweighting, no JL projection).
