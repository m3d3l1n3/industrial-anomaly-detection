# Metrics

Implementations: `src/anomalab/metrics.py`. Tests with analytically known expected
values: `tests/test_metrics.py`. Visualization: `src/anomalab/viz.py`.

## Image-level
- **AUROC** (`image_auroc`): P(random anomalous image scores higher than random normal
  image). Threshold-free; 1.0 = perfect ranking, 0.5 = chance. Rank-based via sklearn.
- **AP** (`image_ap`): area under the precision–recall curve (sklearn). More sensitive
  to the top of the ranking than AUROC.
- **Classification at threshold** (`classification_at_threshold`): precision, recall,
  F1, accuracy given a threshold.

## Pixel-level (localization)
- **Pixel AUROC** (`pixel_auroc`): AUROC over all pixels of all test maps vs binary GT.
- **Pixel AP** (`pixel_ap`): AP over all pixels.
- **AUPRO** (`aupro`, MVTec-style per-region overlap): for threshold t,
  PRO(t) = mean over GT connected components C of |{p ∈ C : map(p) ≥ t}| / |C|, and
  FPR(t) = fraction of *background* pixels with map ≥ t. We integrate the PRO-vs-FPR
  curve for FPR ∈ [0, 0.3] and normalize by 0.3 (max score 1.0). Rationale: pixel AUROC
  is dominated by easy background pixels; AUPRO requires *each defect region* to be
  found, so one large hit cannot mask many missed small defects.

## Threshold calibration (`calibrate_threshold`)
Image-level threshold = q-th quantile (default q=0.99) of anomaly scores on a
**held-out split of the defect-free training set** (see `dataset.split_train_val`).
The test set never influences it. With few validation images the quantile lands just
below the max normal score.

## Latency
Measured per method in the benchmarking phase as wall time per image (mean over the
test set, after warmup), reported in `experiments.md`.
