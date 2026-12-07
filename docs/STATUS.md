# Status

Last updated: 2026-12-07 (session 1, foundation)

## Completed
- Environment inspection: Windows, Python 3.13.14, pip 26.1.2, git 2.49.0,
  GPU NVIDIA RTX 4070 Ti SUPER (16 GB, driver CUDA 13.5), 16 CPU cores, ~68 GB free disk.
- Repo skeleton: `AGENTS.md`, `.gitignore`, `docs/` tree, `src/`, `tests/`, `scripts/`, `data/`.
- Environment: `.venv/` with torch 2.11.0+cu128 + torchvision 0.26.0+cu128 (CUDA verified),
  opencv-python, scipy, scikit-learn, matplotlib, pytest, tqdm. `requirements.txt` written.
- Phase 1 code: `src/anomalab/dataset.py` (MVTec layout, leakage guards, masks,
  deterministic fit/val split), `scripts/make_synthetic_mvtec.py` (test fixture),
  `scripts/explore_dataset.py` (stats + image/mask/overlay grids),
  `scripts/download_mvtec.py` (extract + verify official archive).
- Tests: `tests/test_dataset.py`, 6/6 passing (counts, layout guards, tensor
  shapes/ranges, split determinism, train/test disjointness).

## Current state
- All Phase 1 code works against the synthetic fixture; real MVTec AD not yet
  obtained (download is form-gated; waiting on user).

## Known issues
- None blocking. Python 3.13 required torch >= 2.6; we have 2.11, fine.

## Next recommended action
1. User: fill the form at https://www.mvtec.com/research-teaching/datasets/mvtec-ad,
   download the archive (~5 GB), then run:
   `python scripts/download_mvtec.py <archive> --dest data/mvtec_ad`
2. Then: `python scripts/explore_dataset.py data/mvtec_ad --categories grid bottle transistor`
3. Proceed to Phase 2 (evaluation infrastructure: metrics + threshold calibration).

## How to verify
```bash
# from repo root, Git Bash
.venv/Scripts/python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available())"
.venv/Scripts/python.exe -m pytest tests/ -q
.venv/Scripts/python.exe scripts/make_synthetic_mvtec.py data/synth_mvtec
.venv/Scripts/python.exe scripts/explore_dataset.py data/synth_mvtec --out outputs/explore_synth.png
```
