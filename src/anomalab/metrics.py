"""Evaluation metrics for anomaly detection and localization.

Definitions implemented here:

- **Image-level AUROC**: probability that a random anomalous image scores higher than a
  random normal image. Computed with scikit-learn's rank-based implementation.
- **Average precision (AP)**: area under the precision-recall curve (sklearn).
- **Pixel-level AUROC**: same as above over flattened anomaly maps vs binary GT masks.
- **AUPRO** (area under the per-region overlap curve, MVTec-style): for a threshold t,
  the per-region overlap PRO(t) is the average, over all GT connected components C, of
  the fraction of C's pixels where the map >= t. The false positive rate FPR(t) is the
  fraction of *background* (non-defect) pixels where the map >= t. AUPRO is the area
  under PRO(t) vs FPR(t), integrating FPR only up to ``fpr_limit`` (default 0.3, the
  convention used by MVTec's official evaluation and anomalib) and normalizing by that
  limit, so a perfect model scores 1.0. Unlike pixel AUROC, AUPRO does not let one huge
  correctly-detected defect compensate for many missed small ones.
- **Precision/recall/F1** at a fixed threshold, for both images (score vs label) and
  pixels (map vs mask).

All functions take numpy arrays; anomaly maps and masks must have identical shapes.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage
from sklearn.metrics import average_precision_score, roc_auc_score

__all__ = [
    "image_auroc",
    "image_ap",
    "pixel_auroc",
    "pixel_ap",
    "aupro",
    "classification_at_threshold",
    "pixel_stats_at_threshold",
    "calibrate_threshold",
]


# ---------------------------------------------------------------- image level

def image_auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    """AUROC from binary labels (0 normal, 1 anomalous) and anomaly scores.

    AUROC = P(score(anomalous) > score(normal)) over all pairs. Interpretation:
    1.0 = perfect separation, 0.5 = the scores carry no signal (chance). We delegate
    the rank-based computation to sklearn (equivalent to the Mann-Whitney U formula,
    but battle-tested); the value-add of this wrapper is input validation.
    """
    labels, scores = _as_1d(labels), _as_1d(scores)
    _check_binary_labels(labels)
    # AUROC is undefined with a single class (nothing to rank against).
    if len(np.unique(labels)) < 2:
        raise ValueError("AUROC needs both classes present")
    return float(roc_auc_score(labels, scores))


def image_ap(labels: np.ndarray, scores: np.ndarray) -> float:
    """Average precision from binary labels and anomaly scores.

    AP = area under the precision-recall curve. Unlike AUROC it concentrates on the
    low-false-alarm operating region, which is what matters when anomalies are rare.
    """
    labels, scores = _as_1d(labels), _as_1d(scores)
    _check_binary_labels(labels)
    return float(average_precision_score(labels, scores))


# ---------------------------------------------------------------- pixel level

def pixel_auroc(maps: np.ndarray, masks: np.ndarray) -> float:
    """Pixel AUROC over flattened maps/maps-binary-masks. Inputs: (N,H,W).

    The idea: treat EVERY PIXEL of EVERY image as one "sample" whose score is the
    anomaly-map value and whose label is the GT mask. The resulting AUROC measures
    how well the map ranks defect pixels above background pixels.
    """
    maps, masks = _flatten_pairs(maps, masks)
    return float(roc_auc_score(masks, maps))


def pixel_ap(maps: np.ndarray, masks: np.ndarray) -> float:
    """Pixel average precision. Inputs: (N,H,W). Same flattening as pixel_auroc."""
    maps, masks = _flatten_pairs(maps, masks)
    return float(average_precision_score(masks, maps))


def aupro(maps: np.ndarray, masks: np.ndarray, fpr_limit: float = 0.3) -> float:
    """Area under the per-region overlap curve (see module docstring).

    Inputs: ``maps`` (N,H,W) float anomaly maps and ``masks`` (N,H,W) binary GT.

    Implementation strategy (single sorted sweep — O(P log P) for P pixels):
    1. Label every connected defect region with a unique id across all images.
    2. Sort ALL pixels by map value (descending). Sweeping this order from high to
       low values is equivalent to lowering the threshold t from +inf to -inf: at
       each step a new group of pixels becomes "positive" (map >= t).
    3. While sweeping, keep running counters: for each region, how many of its pixels
       are positive yet (region_hits); how many background pixels are positive yet
       (bg_fp). From those, PRO(t) = mean over regions of hits/size, and
       FPR(t) = bg_fp / n_background.
    4. Integrate the (FPR, PRO) curve with trapezoids up to fpr_limit.
    """
    maps, masks = np.asarray(maps, dtype=np.float64), (np.asarray(masks) > 0.5)
    if maps.shape != masks.shape:
        raise ValueError(f"shape mismatch: {maps.shape} vs {masks.shape}")

    # --- Step 1: label connected components -------------------------------
    # ndimage.label finds connected runs of True pixels per image and numbers them
    # 1..n (0 = background). We offset the ids per image so regions stay unique when
    # images are concatenated into one big pool of pixels.
    vals, region_ids = [], []
    next_id = 0
    for m, g in zip(maps, masks):
        labeled, n = ndimage.label(g)
        ids = labeled.astype(np.int64)
        # Offset component ids so they are unique across images; 0 stays background.
        ids[ids > 0] += next_id
        next_id += n
        vals.append(m.ravel())
        region_ids.append(ids.ravel())
    vals = np.concatenate(vals)
    region_ids = np.concatenate(region_ids)
    is_bg = region_ids == 0  # True where the pixel is NOT part of any defect region

    # Region sizes and background size. Component ids are 1-based (0 = background),
    # so shift to 0-based before bincount to keep arrays exactly next_id long.
    # bincount(x) counts how many times each value occurs -> exactly the per-region
    # pixel counts we need.
    region_sizes = np.bincount(region_ids[region_ids > 0] - 1, minlength=next_id)
    n_bg = int(is_bg.sum())
    if next_id == 0 or n_bg == 0:
        raise ValueError("AUPRO needs at least one GT component and background pixels")

    # --- Step 2: sort all pixels by map value, descending -------------------
    # argsort with negated values = descending order; "stable" keeps ties in their
    # original order so the sweep is deterministic.
    order = np.argsort(-vals, kind="stable")
    sorted_vals = vals[order]
    sorted_regions = region_ids[order]
    sorted_bg = is_bg[order]

    # --- Step 3: sweep thresholds -------------------------------------------
    # The curve runs from t=+inf (FPR=0, PRO=0) to t=-inf (FPR=1, PRO=1); both PRO
    # and FPR are non-decreasing as the threshold lowers, because lowering t only
    # ADDS positive pixels.
    region_hits = np.zeros(next_id, dtype=np.int64)
    bg_fp = 0
    pros, fprs = [0.0], [0.0]  # t = +inf: nothing positive
    # Group consecutive equal values (sorted_vals is descending, so each group is
    # exactly the set of pixels that newly become positive when the threshold
    # passes their value). Handling equal values as one block avoids ambiguous
    # mid-tie states.
    i, n_vals = 0, len(sorted_vals)
    while i < n_vals:
        j = i
        while j < n_vals and sorted_vals[j] == sorted_vals[i]:
            j += 1
        block_regions = sorted_regions[i:j]
        block_bg = sorted_bg[i:j]
        # Count, per region, how many of this block's pixels belong to it.
        hits = np.bincount(block_regions[block_regions > 0] - 1, minlength=next_id)
        region_hits += hits
        bg_fp += int(block_bg.sum())
        pros.append(float((region_hits / region_sizes).mean()))  # fraction of each region covered, averaged
        fprs.append(bg_fp / n_bg)                                # fraction of background falsely positive
        i = j
    # t = -inf: everything positive -> PRO=1 and FPR=1.
    pros.append(1.0)
    fprs.append(1.0)

    # --- Step 4: integrate the PRO-FPR curve up to fpr_limit ---------------
    pros = np.asarray(pros)
    fprs = np.asarray(fprs)
    # Integrate only up to fpr_limit, normalizing so max possible score is 1.
    limit = min(fpr_limit, 1.0)
    within = fprs <= limit
    # The curve may jump past the limit between two sample points; include the
    # segment crossing the limit by linearly interpolating PRO at fpr=limit
    # (standard trapezoidal treatment of a partial last segment).
    if not within.all():
        first_out = int(np.argmax(~within))  # first curve point beyond the limit
        prev = first_out - 1
        if fprs[first_out] > fprs[prev]:
            frac = (limit - fprs[prev]) / (fprs[first_out] - fprs[prev])
            interp_pro = pros[prev] + frac * (pros[first_out] - pros[prev])
        else:
            interp_pro = pros[first_out]
        fprs_c = np.append(fprs[within], limit)
        pros_c = np.append(pros[within], interp_pro)
    else:
        fprs_c, pros_c = fprs, pros
    # np.trapezoid(y, x) integrates y over x; dividing by the limit normalizes
    # so a perfect model (PRO=1 everywhere below the limit) scores exactly 1.0.
    return float(np.trapezoid(pros_c, fprs_c) / limit)


# ---------------------------------------------------------------- thresholds

def classification_at_threshold(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    """Precision/recall/F1/accuracy for image-level classification at a threshold.

    Compares each score against the threshold (>= = predicted anomalous) and counts
    the four outcomes of binary decision theory:
    - TP: anomalous, correctly flagged      - FP: normal, wrongly flagged
    - FN: anomalous, missed                 - TN: normal, correctly passed
    From the counts, precision = TP/(TP+FP) ("of my alarms, how many real?"),
    recall = TP/(TP+FN) ("of the defects, how many caught?"), F1 = their harmonic
    mean (single number balancing both).
    """
    labels, scores = _as_1d(labels).astype(bool), _as_1d(scores)
    pred = scores >= threshold
    tp = int((pred & labels).sum())
    fp = int((pred & ~labels).sum())
    fn = int((~pred & labels).sum())
    tn = int((~pred & ~labels).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0  # guard against division by zero
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "threshold": float(threshold),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": precision, "recall": recall, "f1": f1,
        "accuracy": (tp + tn) / max(len(labels), 1),
    }


def pixel_stats_at_threshold(maps: np.ndarray, masks: np.ndarray, threshold: float) -> dict:
    """Pixel precision/recall/F1/IoU for binarized maps at a threshold.

    Same confusion-matrix logic as the image-level version, but per pixel: the
    anomaly map is binarized (>= threshold) and compared against the GT mask.
    IoU ("intersection over union", TP/(TP+FP+FN)) is the classic segmentation
    overlap measure — stricter than F1 because it counts false positives AND
    false negatives in the denominator.
    """
    maps_f, masks_f = _flatten_pairs(maps, masks)
    pred = maps_f >= threshold
    gt = masks_f > 0.5
    tp = int((pred & gt).sum())
    fp = int((pred & ~gt).sum())
    fn = int((~pred & gt).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    iou = tp / (tp + fp + fn) if tp + fp + fn else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "iou": iou}


def calibrate_threshold(val_scores: np.ndarray, q: float = 0.99) -> float:
    """Image-level threshold from *validation normal* scores only.

    Strategy: the q-th quantile of the normal-score distribution. Scores above it are
    flagged anomalous. Validation data is a held-out split of the defect-free training
    set, so the test set never influences the threshold. With few validation images a
    high q lands just below the observed maximum, which tolerates the heaviest-tailed
    normal scores; the min() guards only against numerical overshoot.

    Rationale in one line: pick the cutoff such that ~99% of known-normal images pass
    it — anything scoring higher is rarer than almost anything we've seen, hence
    suspicious.
    """
    val_scores = _as_1d(val_scores)
    if len(val_scores) == 0:
        raise ValueError("no validation scores provided")
    t = float(np.quantile(val_scores, q))
    return min(t, float(val_scores.max()))


# ---------------------------------------------------------------- internals

def _as_1d(x) -> np.ndarray:
    """Convert any array-like to a flat (1-D) numpy array."""
    return np.asarray(x).ravel()


def _check_binary_labels(labels: np.ndarray) -> None:
    """Reject labels that are not exactly {0, 1} — silently scoring 2s would
    produce nonsense metrics rather than an error."""
    if not set(np.unique(labels)) <= {0, 1}:
        raise ValueError("labels must be binary (0/1)")


def _flatten_pairs(maps: np.ndarray, masks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Validate shapes and flatten (N,H,W) map/mask pairs into 1-D arrays for
    pixel-level metric computation. Masks are binarized (>0.5) so any convention
    (0/255 stored as float, etc.) is normalized to 0/1."""
    maps = np.asarray(maps, dtype=np.float64)
    masks = (np.asarray(masks) > 0.5).astype(np.int32)
    if maps.shape != masks.shape:
        raise ValueError(f"shape mismatch: {maps.shape} vs {masks.shape}")
    return maps.ravel(), masks.ravel()
