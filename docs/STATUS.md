# Status

Last updated: 2026-12-07 (Phases 1–2 complete)

## Completed
- Environment: Windows, Python 3.13.14, `.venv/` with torch 2.11.0+cu128 /
  torchvision 0.26.0+cu128 (CUDA verified, RTX 4070 Ti SUPER 16 GB), opencv, scipy,
  scikit-learn, matplotlib, pytest, tqdm. `requirements.txt` pinned.
- Docs tree + AGENTS.md; repo initialized (2 commits).
- Phase 1 — dataset: `src/anomalab/dataset.py` (layout discovery, leakage guards,
  ImageNet-normalized tensors, binary masks, seeded fit/val split),
  `scripts/make_synthetic_mvtec.py`, `scripts/explore_dataset.py`,
  `scripts/download_mvtec.py`. Real MVTec AD extracted at `data/mvtec_ad/`
  (15 categories, counts verified: grid 264/57, bottle 209/83, transistor 213/100).
  Visualization: `outputs/explore_mvtec.png`.
- Phase 2 — evaluation: `src/anomalab/metrics.py` (image AUROC/AP, pixel AUROC/AP,
  AUPRO with documented definition, P/R/F1 at threshold, quantile-based threshold
  calibration from held-out *train* normals), `src/anomalab/viz.py` (heatmap/overlay).
- Tests: 20/20 passing (`tests/test_dataset.py`, `tests/test_metrics.py`, `tests/test_viz.py`).

## Current state
- Phases 1–2 done. No anomaly detection model implemented yet.

## Known issues
- None blocking.

## Next recommended action
- Phase 3: conv autoencoder baseline (`src/anomalab/models/autoencoder.py` +
  training script), then Phase 4 PaDiM.

## How to verify
```bash
# from repo root, Git Bash
.venv/Scripts/python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available())"
.venv/Scripts/python.exe -m pytest tests/ -q
.venv/Scripts/python.exe scripts/explore_dataset.py data/mvtec_ad --categories grid bottle transistor
```
