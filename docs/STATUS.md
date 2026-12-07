# Status

Last updated: 2026-12-07 (Phases 1–4 complete: AE + PaDiM benchmarked on 3 categories)

## Completed
- Environment + docs + repo (see git log).
- Phase 1 — dataset pipeline (real MVTec AD in `data/mvtec_ad/`, leakage guards).
- Phase 2 — metrics (AUROC/AP/AUPRO, threshold calibration) + heatmap viz; 27+ tests.
- Phase 3 — autoencoder baseline (`src/anomalab/models/autoencoder.py`): grid/bottle/
  transistor verified; image AUROC 0.97/0.86/0.56, pixel AUROC 0.69/0.79/0.61.
- Phase 4 — PaDiM (`src/anomalab/models/padim.py`, shared WRN-50-2 feature extractor
  in `features.py`): grid/bottle/transistor verified; image AUROC 0.96/1.00/0.98,
  pixel AUROC 0.97/0.98/0.97, AUPRO 0.91/0.94/0.93, fit 3–5 s, latency ~7 ms/img.
  Compare: `python scripts/compare_results.py --methods autoencoder padim --categories grid bottle transistor`
- All results logged in `docs/evaluation/experiments.md` (no fabricated numbers).

## Current state
- Two of three required methods implemented, tested, and benchmarked on real data.

## Known issues
- AE fit is slow (~3–5 min/category) due to unoptimized data loading — acceptable
  for a baseline; PaDiM fit is seconds.
- Per-image predict calls don't batch the backbone forward (latency could improve).

## Next recommended action
- Phase 5 — PatchCore: memory bank of patch embeddings, coreset subsampling (greedy
  k-center or random), k-NN scoring. Reuse `BackboneFeatures`; typically the best of
  the three methods. Then Phase 6 benchmarking (more categories, failure cases).

## How to verify
```bash
.venv/Scripts/python.exe -m pytest tests/ -q
.venv/Scripts/python.exe scripts/compare_results.py --methods autoencoder padim --categories grid bottle transistor
```

