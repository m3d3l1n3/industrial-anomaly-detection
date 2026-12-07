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
- [done] Simple conv AE; MSE reconstruction loss; error map → anomaly map.
- [done] Document why reconstruction error indicates anomalies + its limitations.
- [done] Verified on grid/bottle/transistor (results in evaluation/experiments.md).

## Phase 4 — PaDiM
- [done] WideResNet-50-2 features (layer2+3), per-patch multivariate Gaussian,
  0.01 covariance regularization, Mahalanobis distance, anomaly map + upsampling.
- [done] Documented deviations from the paper (docs/algorithms/padim.md).
- [done] Verified on grid/bottle/transistor; clearly beats the AE baseline.

## Phase 5 — PatchCore
- [done] Locally aware patch embeddings (3x3 avg-pool), memory bank, greedy k-center
  coreset (coverage test vs random), k-NN scoring, maps.
- [done] Memory/compute trade-offs documented (docs/algorithms/patchcore.md).
- [done] Verified on grid/bottle/transistor; best method overall in our benchmark.

## Phase 6 — Benchmarking
- [done] 7 categories (grid, bottle, transistor, carpet, leather, cable, capsule),
  3 methods, consistent protocol (seed 0, 256px, q=0.99 val threshold).
- [done] Detection, localization, latency, fit time compared; plots in
  `outputs/benchmark/summary_7cat.png`.
- [done] Failure-case analysis (worst FP/FN grids) on cable (PaDiM swap blind spot),
  carpet (AE at chance), capsule, PatchCore/carpet.
- [ ] VisA as secondary dataset (optional; defer behind demo if time is short).

## Phase 7 — Demo & finalization
- [done] Gradio demo (`scripts/demo.py`): method + category selectors, upload,
  score/classification/heatmap/overlay/latency; verified serving + predictions.
- [done] README.md (setup, usage, results, layout).
- [ ] Final presentation rehearsal material (PRESENTATION.md is drafted).

Optional (only after core is done): more categories, lighting robustness, custom photos,
speed optimization, extra methods.
