# Project

**Industrial Visual Anomaly Detection and Defect Localization** — UVT Computer Vision lab project.

## Goal

Build a system that learns what *normal* manufactured products look like from defect-free
images only, then flags novel defects it has never seen:

- image-level anomaly score (continuous),
- normal/anomalous classification (thresholded score),
- pixel-level anomaly map,
- heatmap overlay for human inspection,
- quantitative detection + localization benchmarks,
- a small demo UI (Gradio/Streamlit).

## Why this is interesting

Industrial defects are rare and diverse; you cannot collect labelled examples of every defect
type. Methods that model *normality* and score deviations sidestep that problem entirely.
MVTec AD (Bergmann et al., 2021) is the standard benchmark for this setting.

## Methods (in build order)

1. **Convolutional autoencoder baseline** (reconstruction error as anomaly signal).
2. **PaDiM** (Bergmann et al., 2020) — multivariate Gaussian per patch embedding.
3. **PatchCore** (Roth et al., 2022) — coreset memory bank + k-NN.
   EfficientAD is a research reference only (optional stretch).

## Constraints

- Python + PyTorch + torchvision, OpenCV, NumPy, SciPy, scikit-learn, Matplotlib, pytest.
- Core algorithm code written by us; anomalib/official repos only as references.
- CUDA when available, CPU fallback everywhere.
- No leakage: test data/ground truth never used for fitting or threshold calibration.
- No fabricated numbers; every result logged in `evaluation/experiments.md`.

## Definition of done

See `../AGENTS.md` and the project brief. In short: reproducible pipeline, ≥2 real methods
compared with honest benchmarks, scores + maps + UI, solid docs the student can defend from.
