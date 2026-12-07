# Learning notes

Progressive explanations. Audience: strong programmer, learning CV/ML.
Each entry: intuition → math → worked example → how it appears in our code.

## AUROC (Area Under the ROC Curve)

**Intuition.** If I take a random anomalous image and a random normal image, how often
does the anomalous one get the higher anomaly score? That probability is the AUROC.
1.0 = perfect separation; 0.5 = the model is no better than a coin flip.

**Math.** Sort all N images by score. For each threshold t, define
TPR(t) = P(score ≥ t | anomalous) and FPR(t) = P(score ≥ t | normal). The ROC curve
plots TPR vs FPR as t sweeps from high to low; AUROC is its area. A rank-equivalent
formula: AUROC = (sum of ranks of anomalous scores − n_anom(n_anom+1)/2) / (n_anom·n_norm)
(Mann–Whitney U statistic). This is what sklearn computes for us.

**In our code.** `image_auroc` in `src/anomalab/metrics.py`; `pixel_auroc` flattens
maps and masks and runs the same computation over pixels.

## Average Precision (AP)

**Intuition.** AUROC averages over *all* thresholds, spending most of its attention on
regions where both TPR and FPR are high. In anomaly detection we care about the
*operating region with few false alarms*. AP is the area under the precision–recall
curve: precision = TP/(TP+FP), recall = TP/(TP+FN). It rewards methods whose top-ranked
scores are actually anomalous.

**Math.** AP = Σ_n (R_n − R_{n−1}) · P_n over the curve, or equivalently the weighted
mean of precisions at each threshold.

## AUPRO (per-region overlap)

**Intuition.** Pixel AUROC can look great even if the model finds only the biggest
defect and misses ten small ones — background pixels dominate the count. AUPRO asks a
fairer question: for every *connected defect region* in the ground truth, what fraction
of it did we catch? Average that over regions, sweep the threshold, plot against the
false-positive rate, and integrate up to FPR = 0.3 (the convention; see
`evaluation/metrics.md` for our exact definition).

**Worked example.** One defect region, map covers half of it while warming 10 of 240
background pixels: the PRO-vs-FPR curve is (0,0)→(0,0.5)→(1/24,0.5)→(1/24,1)→(1,1);
area to FPR 0.3 = 67/240, normalized AUPRO = 67/72 ≈ 0.93. This exact case is
`test_aupro_partial_coverage` in `tests/test_metrics.py`.

## Threshold calibration

**Intuition.** AUROC tells you the ranking is good, but to *classify* you must pick a
number: score above it → "anomalous". Picking it on the test set is cheating
(leakage), so we pick it on held-out **normal training** images: flag anything that
scores above the 99th percentile of normal validation scores. Normal images almost
never exceed it; anomalies almost always do.

**In our code.** `split_train_val` (seeded, from `train/good` only) +
`calibrate_threshold` in `src/anomalab/metrics.py`.
