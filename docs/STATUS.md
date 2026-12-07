# Status

Last updated: 2026-12-07 (Phases 1–5 complete: all three methods benchmarked)

## Completed
- Environment + docs + repo (see git log).
- Phase 1 — dataset pipeline (real MVTec AD in `data/mvtec_ad/`, leakage guards).
- Phase 2 — metrics (AUROC/AP/AUPRO, threshold calibration) + heatmap viz; 32 tests.
- Phase 3 — autoencoder baseline. grid/bottle/transistor image AUROC 0.97/0.86/0.56.
- Phase 4 — PaDiM. image AUROC 0.96/1.00/0.98, AUPRO 0.91/0.94/0.93, fit 3–5 s.
- Phase 5 — PatchCore (k-center coreset, coverage-tested). image AUROC
  0.99/1.00/1.00, AUPRO 0.92/0.94/0.95 — best overall; latency 28–33 ms, fit 4–6 min
  (k-center dominated).
- All results in `docs/evaluation/experiments.md`; comparison table via:
  `python scripts/compare_results.py --methods autoencoder padim patchcore --categories grid bottle transistor`

## Current state
- All three required methods implemented, tested (32/32), benchmarked on 3 categories.

## Known issues
- PatchCore latency (NN search, no approximate index) and fit time (k-center) are the
  main costs; documented trade-offs.
- Per-image predict calls don't batch the backbone forward.

## Next recommended action
- Phase 6 — extend benchmarking: a few more categories (e.g. carpet, leather, cable,
  capsule), failure-case analysis (worst-scored images per method), benchmark plots.
  Optional: VisA as secondary dataset.
- Phase 7 — Gradio demo (method + category selection, upload, score/heatmap/latency),
  README, presentation material.

## How to verify
```bash
.venv/Scripts/python.exe -m pytest tests/ -q
.venv/Scripts/python.exe scripts/compare_results.py --methods autoencoder padim patchcore --categories grid bottle transistor
```


