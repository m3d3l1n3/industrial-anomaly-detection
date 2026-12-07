# Roadmap

Prioritized. Work top-to-bottom; a working end-to-end slice beats partial sophistication.
Status keywords: [todo] [doing] [done] [blocked]

## Phase 1 — Foundation & dataset
- [done] Inspect environment: Python 3.13.14, RTX 4070 (16 GB, driver CUDA 13.5), 16 cores.
- [done] Environment: venv `.venv/` with torch 2.11.0+cu128 / torchvision 0.26.0+cu128,
  CUDA verified on RTX 4070 Ti SUPER; remaining deps (opencv, scipy, scikit-learn,
  matplotlib, pytest, tqdm) installed. `requirements.txt` pinned.
- [done] Download MVTec AD: official archive obtained (form-gated; user downloaded),
  extracted to `data/mvtec_ad/` (15 categories) via `scripts/download_mvtec.py`;
  counts verified against expectations, visualizations generated
  (`outputs/explore_mvtec.png`).
- [done] Dataset module `src/anomalab/dataset.py`: layout discovery with leakage
  guards (train must be `good`-only), ImageNet-normalized tensors, binary masks,
  deterministic train fit/val split for threshold calibration.
- [done] Visualization script `scripts/explore_dataset.py`: per-split stats +
  image | mask | overlay grids (verified on the synthetic fixture).
- [done] Leakage guard: only `train/` (normal) feeds fitting; test used exclusively for eval.

## Phase 2 — Evaluation infrastructure
- [done] Metrics: image AUROC, pixel AUROC, AP, AUPRO (documented definition), P/R/F1 at
  calibrated threshold. Latency measurement still to be added with benchmarking.
- [done] Threshold calibration from held-out normal training data only
  (`calibrate_threshold`, q=0.99 quantile of val-normal scores).
- [done] Heatmap + overlay utilities (`src/anomalab/viz.py`).
- [done] Unit tests with analytically known expected values (20/20 pass).

## Phase 3 — Autoencoder baseline
- [ ] Simple conv AE; MSE reconstruction loss; error map → anomaly map.
- [ ] Document why reconstruction error indicates anomalies + its limitations.

## Phase 4 — PaDiM
- [ ] WideResNet-50 features, patch embeddings, per-patch multivariate Gaussian,
  covariance regularization, Mahalanobis distance, anomaly map + upsampling.

## Phase 5 — PatchCore
- [ ] Patch embeddings, memory bank, coreset subsampling, k-NN scoring, maps.
- [ ] Document memory/compute trade-offs.

## Phase 6 — Benchmarking
- [ ] grid, bottle, transistor first; extend categories if time allows.
- [ ] Compare detection, localization, latency, fit time, memory, failure cases.
- [ ] VisA as secondary dataset (cross-dataset, not zero-shot claims).

## Phase 7 — Demo & finalization
- [ ] Gradio UI: method + category selection, upload, score, class, heatmap/overlay, latency.
- [ ] README polish, final docs, presentation rehearsal.

Optional (only after core is done): more categories, lighting robustness, custom photos,
speed optimization, extra methods.
