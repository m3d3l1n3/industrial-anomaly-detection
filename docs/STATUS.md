# Status

Last updated: 2026-12-07 (session 1, foundation)

## Completed
- Environment inspection: Windows, Python 3.13.14, pip 26.1.2, git 2.49.0,
  GPU NVIDIA RTX 4070 (16 GB, driver CUDA 13.5), 16 CPU cores, ~68 GB free disk.
- Repo skeleton: `AGENTS.md`, `.gitignore`, `docs/` tree, `src/`, `tests/`, `scripts/`, `data/`.
- venv created at `.venv/` (Python 3.13.14).

## Current state
- PyTorch + torchvision (CUDA 12.8 wheels) installing in background — verify before use.
- No dataset downloaded yet. No code yet.

## Known issues
- Python 3.13 is recent; if any dependency lacks wheels, prefer upgrading the dependency
  over downgrading Python (Python 3.13 works with torch ≥2.6).

## Next recommended action
1. Verify `python -c "import torch; print(torch.__version__, torch.cuda.is_available())"`
   inside `.venv`.
2. Run the MVTec AD download script (`scripts/download_mvtec.py` — to be written).
3. Implement `src/anomalab/dataset.py` + a visualization script.

## Reproduce current results
```bash
# from repo root, Git Bash
.venv/Scripts/python.exe -c "import torch, torchvision; print(torch.__version__, torchvision.__version__, torch.cuda.is_available())"
```
