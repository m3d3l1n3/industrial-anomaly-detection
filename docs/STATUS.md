# Status

Last updated: 2026-12-07 (Phases 1–7 core complete — project definition of done met)

## Completed
- Phases 1–6 (dataset, metrics, AE/PaDiM/PatchCore, 7-category benchmark, failure
  analysis, plots) — see experiments.md and git log.
- Phase 7 core — Gradio demo (`scripts/demo.py`, verified serving + correct
  predictions on a real defect image) and README.md.

## Definition-of-done checklist
- [x] Reproducible setup + dataset preparation (README, scripts/download_mvtec.py)
- [x] ≥2 meaningful approaches implemented and compared (3, own implementations)
- [x] Scores, classifications, localized heatmaps produced by all methods
- [x] Actual quantitative benchmarks (7 categories, logged, no fabrication)
- [x] Evaluation avoids leakage (val split from train only)
- [x] Working demo interface (Gradio)
- [x] Setup/usage/architecture/algorithm documentation (README + docs/)
- [x] Learning + presentation material (LEARNING_NOTES, PRESENTATION with Q&A)

## Current state
- Core project is complete and committable as a portfolio piece.

## Optional extensions (not required for completion)
- VisA secondary dataset; remaining 8 MVTec categories; lighting robustness;
  PatchCore Eq. 7 reweighting; batched inference; EfficientAD (reference only).

## How to verify
```bash
.venv/Scripts/python.exe -m pytest tests/ -q
.venv/Scripts/python.exe scripts/compare_results.py --methods autoencoder padim patchcore --categories grid bottle transistor carpet leather cable capsule
.venv/Scripts/python.exe scripts/demo.py   # UI at http://127.0.0.1:7860
```




