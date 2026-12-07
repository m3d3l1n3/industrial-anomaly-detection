# Decisions log

Format: date — decision — rationale — consequences.

- 2026-12-07 — Use Python 3.13 venv at `.venv/` with PyTorch CUDA 12.8 wheels.
  Rationale: system Python is 3.13.14; RTX 4070 driver (CUDA 13.5) is backward-compatible
  with cu128 wheels. Consequence: torch ≥2.6 required; verify `torch.cuda.is_available()`.
- 2026-12-07 — Own implementation of core algorithms in `src/anomalab/`.
  Rationale: project requires implementing PaDiM/PatchCore ourselves; anomalib only
  as a validation reference.
- 2026-12-07 — Synthetic MVTec-layout fixture for tests/smoke runs.
  Rationale: official download is form-gated and cannot be scripted; the fixture keeps
  the pipeline testable. It must never produce benchmark numbers.
- 2026-12-07 — Threshold calibration split comes from `train/` (deterministic, seeded),
  disjoint from fitting data and from `test/`. Rationale: test set must never influence
  thresholds (leakage).
- 2026-12-07 — AUPRO integrates the PRO-vs-FPR curve up to FPR=0.3, normalized by 0.3.
  Rationale: convention from MVTec official evaluation / anomalib; documented in
  `evaluation/metrics.md`. A naive full-range integration would dilute differences.
