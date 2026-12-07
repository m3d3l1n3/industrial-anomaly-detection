# Industrial Visual Anomaly Detection and Defect Localization

Learn-a-normal-model quality inspection: given **only defect-free training images**
of a product category, detect and localize visual defects the system has never seen.

- Image-level anomaly scores + normal/anomalous classification
- Pixel-level anomaly maps with heatmap overlays
- Three methods compared on MVTec AD: convolutional autoencoder (baseline),
  [PaDiM](https://arxiv.org/abs/2011.08785), [PatchCore](https://arxiv.org/abs/2106.08265)
- Honest evaluation: thresholds calibrated on held-out **training** normals only —
  the test set never influences fitting or classification thresholds

## Results (7 MVTec AD categories, means)

| method | image AUROC | pixel AUROC | AUPRO | latency | fit |
|---|---|---|---|---|---|
| autoencoder (baseline) | 0.713 | 0.715 | 0.479 | ~2 ms/img | 3–6 min |
| PaDiM | 0.957 | 0.979 | 0.930 | ~7 ms/img | 3–6 s |
| PatchCore | **0.995** | **0.985** | **0.941** | 28–39 ms/img | 4–7 min |

Full numbers, plots and failure-case analysis: [`docs/evaluation/experiments.md`](docs/evaluation/experiments.md),
figure: `outputs/benchmark/summary_7cat.png` (regenerate with the scripts below).
All code in `src/anomalab/` is our own implementation (anomalib/official repos were
used only as references).

## Setup

```bash
python -m venv .venv
.venv/Scripts/python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.venv/Scripts/python.exe -m pip install -r requirements.txt
```

MVTec AD (CC BY-NC-SA 4.0) requires a form request at
[mvtec.com](https://www.mvtec.com/research-teaching/datasets/mvtec-ad). Then:

```bash
.venv/Scripts/python.exe scripts/download_mvtec.py <archive> --dest data/mvtec_ad
```

## Usage

```bash
PY=.venv/Scripts/python.exe
# train + evaluate one method on one category (writes outputs/<method>/<category>/)
$PY scripts/run_autoencoder.py --category bottle
$PY scripts/run_padim.py --category bottle
$PY scripts/run_patchcore.py --category bottle
# comparison table + benchmark figure
$PY scripts/compare_results.py --methods autoencoder padim patchcore \
    --categories grid bottle transistor carpet leather cable capsule
$PY scripts/make_benchmark_plots.py --categories grid bottle transistor carpet leather cable capsule
# worst false positives / negatives for a method x category
$PY scripts/analyze_failures.py --method padim --category cable
# demo UI (method + category selection, upload -> score/class/heatmap/latency)
$PY scripts/demo.py
# tests
$PY -m pytest tests/ -q
```

## Project layout

```
src/anomalab/        dataset, metrics, viz, models (autoencoder, padim, patchcore, features)
scripts/             runnable entry points (train/eval/compare/plots/demo/failures)
tests/               unit tests (32) incl. analytically exact metric tests
docs/                project docs: algorithms, datasets, evaluation, presentation
outputs/             fitted models, result.json files, overlays, figures (gitignored)
data/                MVTec AD (gitignored)
```

Concepts explained for the defense (intuition → math → worked examples):
[`docs/LEARNING_NOTES.md`](docs/LEARNING_NOTES.md). Method internals and paper
deviations: [`docs/algorithms/`](docs/algorithms/).

## Notes

- CUDA is used when available; all code falls back to CPU.
- Random seeds are fixed in the run scripts; cuDNN nondeterminism still applies.
- Datasets and model weights are not committed to Git.
