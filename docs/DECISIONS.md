# Decisions log

Format: date — decision — rationale — consequences.

- 2026-12-07 — Use Python 3.13 venv at `.venv/` with PyTorch CUDA 12.8 wheels.
  Rationale: system Python is 3.13.14; RTX 4070 driver (CUDA 13.5) is backward-compatible
  with cu128 wheels. Consequence: torch ≥2.6 required; verify `torch.cuda.is_available()`.
- 2026-12-07 — Own implementation of core algorithms in `src/anomalab/`.
  Rationale: project requires implementing PaDiM/PatchCore ourselves; anomalib only
  as a validation reference.
