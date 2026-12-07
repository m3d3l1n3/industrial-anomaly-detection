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

## Autoencoders and reconstruction-based anomaly detection

**Intuition.** Train a network to compress an image to a small code and expand it back
(reconstruct). If you only ever show it *normal* products, it becomes good at
reconstructing normal products. A defective input cannot be faithfully reconstructed
through the bottleneck — the error is largest where the defect is.

**Architecture in our project.** Encoder: four stride-2 convolutions
(256x256 -> 16x16, channels 3->256). Decoder mirrors it. The bottleneck (16x16x256)
forces the network to keep only what's typical.

**From error to score.** Per-pixel squared error -> anomaly map; smooth it with a
Gaussian (defects are regions, not single pixels) and take the maximum -> image score.

**Where it breaks (our grid overlays show this).** The AE *blurs* fine detail it
cannot encode — every sharp wire edge in the grid gets high error, defect or not.
Metrics tell the same story: grid image AUROC 0.97 but pixel AUROC only 0.69 —
ranking whole images works, localizing pixels fails. Feature-embedding methods
(PaDiM, PatchCore) fix this by comparing *semantic features* instead of raw pixels.

## Threshold calibration

**Intuition.** AUROC tells you the ranking is good, but to *classify* you must pick a
number: score above it → "anomalous". Picking it on the test set is cheating
(leakage), so we pick it on held-out **normal training** images: flag anything that
scores above the 99th percentile of normal validation scores. Normal images almost
never exceed it; anomalies almost always do.

**In our code.** `split_train_val` (seeded, from `train/good` only) +
`calibrate_threshold` in `src/anomalab/metrics.py`.

## Multivariate Gaussians (PaDiM)

**Intuition.** For one image patch location (say "the patch 3 cells right, 2 down"),
collect its CNN embeddings across all *normal* training images. Each embedding is a
point in a 200-dim space. Normal patches cluster somewhere; a defective patch's
embedding falls outside the cluster. A Gaussian models the cluster: a center (mean)
and an ellipsoidal shape (covariance).

**Math.** mu = average embedding; Sigma = covariance matrix: Sigma[i,j] tells how
features i and j vary *together* (large positive = they rise and fall in sync).

## Mahalanobis distance

**Intuition.** Euclidean distance treats all directions equally. But if two features
always change together (e.g., "greenness" and "leaf-ness"), moving along that joint
direction is perfectly normal and should be cheap. Mahalanobis distance stretches
space so that directions with *small* variance become expensive to move along and
directions with large variance become cheap:
D(x) = sqrt( (x - mu)^T Sigma^{-1} (x - mu) ).
A test patch far from mu in a direction normals never vary = large D = anomaly.

**In our code.** Estimated per patch location in `PaDiMDetector.fit`, applied with an
einsum in `predict`. The `0.01 * I` regularization ("shrinkage") guarantees Sigma is
invertible even with few training images per location.

## Memory banks, k-NN, and coresets (PatchCore)

**Memory bank.** Instead of summarizing normality with a parametric model (a Gaussian
per location, as in PaDiM), just *store* the patch embeddings of every normal training
image. At test time, embed the test patch and ask: "is there any normal patch like
this?" — the distance to the nearest stored patch is the anomaly score. Non-parametric:
no distribution assumption, and every normal training patch can vouch for a test patch.

**k-NN scoring.** Formally 1-nearest-neighbour: s(patch) = min over bank of
||patch - bank_i||. One anomalous patch → anomalous image (why the max over patches).

**Why subsample.** The bank grows with dataset size (grid: 270k patches x 1536 dims
≈ 1.7 GB) and every test patch must search it. Storing fewer, better-chosen patches
keeps inference fast.

**Coreset (greedy k-center).** Pick the point farthest from everything chosen so far,
repeat k times. This "farthest-point sampling" guarantees the selected set covers the
feature space: every original point is close to some selected point. Random subsampling
instead loses whole clusters (paper Fig. 3) — test patches from a missing cluster get
wrongly flagged. Our `test_greedy_kcenter_covers_better_than_random` verifies the
coverage property on toy clustered data.

**Trade-off.** k-center costs O(M*k) distance computations at fit time; random is
instant. With our dataset sizes k-center takes seconds-to-minutes on GPU — worth it.
