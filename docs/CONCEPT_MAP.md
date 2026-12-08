# Concept map

Every computer vision / ML concept used in the project, with an explanation and its
exact location. Companion to `LEARNING_NOTES.md` (intuition → math → worked examples
for the deeper topics). File paths are relative to the repo root.

---

## 1. Representation learning & pretrained backbones

### Transfer learning / pretrained CNN
**What it is:** Using a neural network already trained on a huge task (ImageNet
classification, 1.2M images) as a fixed feature extractor. The layers learn generic
visual detectors (edges → textures → parts → objects) that transfer to new domains.
**Where:** `src/anomalab/models/features.py` (`BackboneFeatures`) — a frozen
ImageNet-pretrained WideResNet-50-2; no gradient ever flows through it.
**Why:** We have only ~200–300 normal images per category — far too few to train a
deep network from scratch. Pretrained features are the entire foundation both
embedding methods stand on.

### Intermediate feature maps (feature hierarchy)
**What it is:** A CNN processes an image through blocks that progressively downsample;
each block's output is a "feature map" — a grid where every cell encodes what the
network sees at that location at a certain level of abstraction (early = edges,
late = object parts).
**Where:** `features.py` captures `layer2` (32×32 cells) and `layer3` (16×16) via
forward hooks.
**Why:** Mid-level layers are the sweet spot for defects: early layers are too generic
(every texture looks like edges), final layers are biased toward ImageNet object
classes. This choice is verified against the PaDiM/PatchCore papers.

### Receptive field
**What it is:** The region of the original image that influences one cell of a feature
map. A cell in layer2 "sees" roughly a 30–50 px patch of the input — that patch *is*
the local image region our "patch embedding" describes.
**Where:** implicit in `features.py`; discussed in `docs/algorithms/patchcore.md` §1.
**Why:** Anomaly decisions are made per-patch, so knowing how much context each
embedding covers tells you the smallest defect the system can localize.

---

## 2. Image preprocessing

### Resize + normalization
**What it is:** Resizing makes every image the same spatial size (256×256, bilinear);
normalization subtracts the dataset mean and divides by std per channel so pixel
values are centered and comparable.
**Where:** `src/anomalab/dataset.py` (`MVTecDataset._load_image`) — uses *ImageNet's*
mean/std, because the frozen backbone expects inputs in that distribution.
**Why:** CNNs need fixed-size inputs, and a pretrained network only behaves
pretrained if fed data that looks like its training data.

### Nearest-neighbor mask resize
**What it is:** Masks are label maps (0 = background, 1 = defect). Resizing them with
nearest-neighbor keeps values binary instead of inventing fractional labels.
**Where:** `dataset.py::_load_mask`.
**Why:** Interpolating a mask (e.g. bilinear) would create "0.37-defect" pixels —
meaningless for evaluation against ground truth.

---

## 3. Autoencoder baseline (reconstruction approach)

### Encoder–decoder with a bottleneck
**What it is:** A network that compresses the image through progressively smaller
layers (encoder) and expands it back (decoder). The narrowest point (here 16×16×256)
forces the image through a compact code.
**Where:** `src/anomalab/models/autoencoder.py` (`ConvAutoencoder`).
**Why:** Trained only on normal images, the network learns which information is
predictable (normality) — unusual content gets lost in the bottleneck and
reconstructed wrong.

### Upsampling + conv (vs transposed convolution)
**What it is:** Two ways to increase spatial resolution in a decoder. Transposed
convolutions can produce checkerboard artifacts; "resize-then-conv" avoids them.
**Where:** `_up_block` in `autoencoder.py`.
**Why:** A documented micro-decision that keeps reconstruction errors spatially
clean (cheap to justify if asked).

### MSE reconstruction loss
**What it is:** Mean squared error — average squared pixel difference between input
and reconstruction. The training objective.
**Where:** `autoencoder.py::fit`.
**Why:** It's the simplest measure of "how badly did we fail to reproduce this
image", and its per-pixel version becomes the anomaly map.

### Per-pixel error map → anomaly map
**What it is:** Reshaping the reconstruction error from a single number into the
image grid: each pixel gets its own error value.
**Where:** `autoencoder.py::predict`.
**Why:** Anomalies are localized — the error is *where* the defect is, not just *that*
it exists.

### Gaussian smoothing of maps
**What it is:** Convolving a map with a Gaussian kernel — a weighted local average
that blurs out single-pixel spikes while preserving region structure.
**Where:** `autoencoder.py::predict` (σ=4); also `patchcore.py::predict` (σ=4, the
PatchCore paper's value).
**Why:** Defects are regions; isolated hot pixels are noise. Taking the max of a
smoothed map is a stable image-level score.

---

## 4. PaDiM (statistical approach)

### Patch embedding
**What it is:** A fixed-length vector describing one image patch, produced by reading
off the CNN feature cells.
**Where:** `src/anomalab/models/padim.py::_embed` — merge layer2+layer3 (resized to
one grid), giving 1536 values per cell.
**Why:** Turns "is this patch normal?" into a vector-geometry question.

### Multi-layer feature fusion
**What it is:** Concatenating feature vectors from different network depths (after
resizing their grids to match), so one cell holds both fine and coarse information.
**Where:** `src/anomalab/models/features.py::merge_multi_layer`.
**Why:** Fine defects need high-res features; structural anomalies need semantic
ones — fusing both covers both failure modes.

### Dimensionality reduction (random projection)
**What it is:** Keeping a random subset of feature dimensions (200 of 1536, seeded so
it's reproducible) instead of all of them.
**Where:** `padim.py::_embed`.
**Why:** Covariance estimation gets unstable in high dimensions with few samples;
fewer dims → stable, invertible covariance, at negligible accuracy cost (PaDiM paper
technique).

### Multivariate Gaussian estimation
**What it is:** Modeling a cloud of vectors as an ellipsoidal distribution: a mean
(center) and a covariance matrix (shape/orientation — how dimensions vary together).
**Where:** `padim.py::fit` — one Gaussian per patch location, from the training
images' embeddings.
**Why:** "Normal" is a region of feature space; the Gaussian gives it a principled
shape rather than a single point.

### Covariance regularization (shrinkage)
**What it is:** Adding a small multiple of the identity matrix to the covariance
(`Σ + 0.01·I`) before inversion.
**Where:** `padim.py::fit`.
**Why:** A covariance from few samples can be singular or nearly so → numerically
explodes when inverted. The ridge term guarantees stability (paper value 0.01).

### Mahalanobis distance
**What it is:** A distance to the Gaussian's center measured in units of the
distribution's own spread along each direction:
D(x) = √((x−μ)ᵀ Σ⁻¹ (x−μ)). Moving along a direction normals vary a lot is cheap;
moving along a tight direction is expensive.
**Where:** `padim.py::predict` (computed with an einsum over all locations at once).
**Why:** It's the score that makes "unusual in context" precise — the core of PaDiM.

---

## 5. PatchCore (instance-based approach)

### Memory bank
**What it is:** A database holding *all* patch embeddings from all normal training
images, instead of a parametric summary.
**Where:** `src/anomalab/models/patchcore.py::fit` — (N_train × 1024, 1536) matrix.
**Why:** Non-parametric "total recall": every normal patch ever seen can vouch for a
test patch. No distribution assumption, immune to Gaussian mis-modeling.

### Greedy coreset / farthest-point sampling (k-center)
**What it is:** An iterative subset selection: repeatedly add the point farthest from
everything already selected, until reaching a target size (10%).
**Where:** `patchcore.py::_greedy_kcenter`.
**Why:** Full banks are slow to search and large to store. Coresets preserve
feature-space coverage — random subsampling instead loses whole clusters, so patches
from missing regions get false-flagged (verified by `tests/test_patchcore.py`).

### k-nearest-neighbor distance
**What it is:** The distance from a query vector to its closest entry in a dataset
(here k=1: plain nearest neighbor).
**Where:** `patchcore.py::predict` — computed as squared norms minus twice the dot
product (an algebraic trick avoiding slow per-pair loops).
**Why:** The anomaly score: a test patch that looks like *some* remembered normal
patch is normal; a patch with no close neighbor is novel.

### Max aggregation over patches
**What it is:** The image score is the *maximum* of per-patch scores — one anomalous
patch makes the whole image anomalous.
**Where:** `patchcore.py::predict` (and analogously `padim.py`).
**Why:** Industrial logic: a single defect anywhere rejects the product.

### Bilinear upsampling of score maps
**What it is:** Interpolating a low-resolution grid (32×32 patch scores) back to
image resolution (256×256) using weighted averages of the 4 nearest cells.
**Where:** `patchcore.py::predict`, `padim.py::predict`, `src/anomalab/viz.py`.
**Why:** Patch scores live on the feature grid; humans and pixel metrics need
image-sized maps.

---

## 6. Evaluation & methodology

### ROC curve / AUROC
**What it is:** Sweeping the decision threshold and plotting true-positive vs
false-positive rate; the area under it = probability a random anomaly outranks a
random normal. 1.0 perfect, 0.5 chance.
**Where:** `src/anomalab/metrics.py::image_auroc`, `pixel_auroc` (sklearn's rank-based
computation).
**Why:** Threshold-free ranking quality — the standard first number to report.

### Precision–recall curve / Average Precision
**What it is:** Precision (of the flagged, how many are real?) vs recall (of the
real, how many caught?) across thresholds; area = AP.
**Where:** `metrics.py::image_ap`, `pixel_ap`.
**Why:** With rare anomalies, the interesting operating region is low false-alarm —
PR curves surface that region better than ROC.

### AUPRO (per-region overlap)
**What it is:** For each threshold, compute per *connected defect region* the fraction
of its pixels detected, average over regions (PRO), plot against pixel false-positive
rate, integrate to FPR 0.3 (convention).
**Where:** `metrics.py::aupro`; connected components via `scipy.ndimage.label`.
**Why:** Pixel AUROC is dominated by easy background pixels; AUPRO penalizes missing
entire small defects — a localization metric that matches inspection needs.

### Threshold calibration without leakage
**What it is:** Choosing the classification cutoff as the 99th percentile of anomaly
scores on a held-out split of *training normals* — never touching test data.
**Where:** `metrics.py::calibrate_threshold` + `dataset.py::split_train_val` (seeded).
**Why:** The difference between an honest evaluation and a contaminated one; examiners
love this question.

### Segmentation masks as ground truth
**What it is:** Binary images marking exactly which pixels are defective, drawn by
dataset authors; the reference for all localization metrics.
**Where:** loaded in `dataset.py::_load_mask`; consumed by all `scripts/run_*.py`.
**Why:** Without pixel-level truth you can only claim detection, not localization.
