# Status

Last updated: 2026-12-07 (Phases 1–6 core complete: 7-category, 3-method benchmark)

## Completed
- Phases 1–5 (see previous entries + git log): dataset, metrics, AE, PaDiM,
  PatchCore — all tested and benchmarked on grid/bottle/transistor.
- Phase 6 core — extended benchmark: carpet, leather, cable, capsule added
  (7 categories × 3 methods). 7-category means: image AUROC
  AE 0.713 / PaDiM 0.957 / PatchCore 0.995; AUPRO 0.479 / 0.930 / 0.941.
  Summary figure `outputs/benchmark/summary_7cat.png`; full numbers in
  `docs/evaluation/experiments.md`.
- Failure analysis on cable (PaDiM swap blind spot), carpet (AE at chance),
  capsule, PatchCore/carpet — grids under `outputs/<method>/<cat>/failures.png`.
- PRESENTATION.md fleshed out with results + Q&A.

## Current state
- Core benchmarking done. Remaining: Phase 7 (Gradio demo, README), optional
  VisA extension, final presentation prep.

## Known issues
- PatchCore latency/fit cost (documented trade-offs); no approximate NN index.

## Next recommended action
1. Phase 7 — Gradio demo (`scripts/demo.py`): method + category selectors, image
   upload, score/class/heatmap/overlay/latency. Load fitted detectors from
   `outputs/<method>/<category>/model.pt|pth`.
2. README.md for GitHub.
3. Optional: VisA (secondary dataset), remaining 8 MVTec categories.

## How to verify
```bash
.venv/Scripts/python.exe -m pytest tests/ -q
.venv/Scripts/python.exe scripts/compare_results.py --methods autoencoder padim patchcore --categories grid bottle transistor carpet leather cable capsule
```



