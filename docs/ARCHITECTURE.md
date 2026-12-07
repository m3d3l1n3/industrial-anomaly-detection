# Architecture

## System overview

```
image (RGB)
   │  resize 256x256, ImageNet-normalize        (src/anomalab/dataset.py)
   ▼
preprocessing ──► detector.predict() ──► (score, anomaly map 256x256)
                     │                       │
   three detectors  │                       ├─ threshold (calibrated on
   (same interface) │                       │   held-out train normals)
                     │                       ▜─ classification NORMAL/ANOMALOUS
   ├─ AutoencoderDetector   reconstruction MSE map
   ├─ PaDiMDetector         per-patch Mahalanobis distance (Gaussian model)
   └─ PatchCoreDetector     distance to nearest memory-bank patch (k-NN)
                     │
                     ▼
   upsampled, smoothed anomaly map ──► heatmap / overlay (src/anomalab/viz.py)
```

All detectors expose `fit(train_dataset)` (defect-free images only) and
`predict(image) -> (score, map)`; benchmarking and the demo build on this shared
contract.

## Module map

| Module | Role |
|---|---|
| `dataset.py` | MVTec AD layout discovery, leakage guards, ImageNet-normalized tensors, seeded fit/val split of training normals |
| `metrics.py` | image/pixel AUROC, AP, AUPRO, P/R/F1 at threshold, quantile threshold calibration |
| `viz.py` | anomaly map upsampling, JET colorization, overlay blending |
| `models/features.py` | frozen WRN-50-2 with hooks; multi-layer feature extraction + merging (PaDiM, PatchCore) |
| `models/autoencoder.py` | conv encoder-decoder; MSE; error map scoring |
| `models/padim.py` | per-patch multivariate Gaussians, covariance shrinkage 0.01I, Mahalanobis scoring |
| `models/patchcore.py` | locally aware patch bank, greedy k-center coreset, nearest-neighbour scoring |

## Data flow notes
- Test data and ground truth flow only into `metrics.py` — never into `fit` or
  threshold calibration (`split_train_val` draws from `train/good` exclusively).
- PaDiM/PatchCore share the backbone instance per process; fitted state is saved to
  `outputs/<method>/<category>/model.pt|pth` and reloaded by the demo and analysis
  scripts.
- Evaluation scripts report per-image latency (wall time, CUDA-synchronized) and fit
  time alongside quality metrics in one `result.json` per method x category.

## Design choices (full rationales in docs/DECISIONS.md)
- Flat modules, single shared detector interface, dataclass-free configs carried by
  argparse — kept simple on purpose; no framework abstractions.
- Established libraries (sklearn, scipy, OpenCV) used for standard operations
  (AUROC ranks, connected components, resizing); the anomaly logic is ours.
