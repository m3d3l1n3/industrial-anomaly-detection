# Research notes

> Convention: sections titled "Paper findings" summarize published work (with citation).
> Sections titled "Our findings" describe results we measured ourselves (logged in
> `evaluation/experiments.md`). Never mix the two.

## MVTec AD (Bergmann et al., IJCV 2021) — paper findings
https://link.springer.com/article/10.1007/s11263-020-01400-4
Benchmark of 15 industrial categories (textures + objects), 5,354 images; 1,725 test.
Protocol: train on defect-free images only; test images carry binary labels and
pixel ground-truth masks. Metrics: image AUROC, pixel AUROC, PRO. Established
reconstruction-based methods (AE, VAE) underperform embedding-based methods —
consistent with what we measured in Phase 3. (Summary from the paper's abstract and
evaluation protocol sections.)

## PaDiM (Bergmann et al., 2020) — paper findings
https://arxiv.org/abs/2011.08785
- Problem: anomaly detection + localization from defect-free training images only.
- Approach: per-image-location patch embeddings from a frozen pretrained CNN
  (multi-layer, random-dimension reduction); each location modeled as a multivariate
  Gaussian estimated on normal training data; score = Mahalanobis distance.
- Key concepts: multivariate Gaussian, covariance regularization (shrinkage),
  Mahalanobis distance, per-patch independence assumption.
- Findings: state-of-the-art on MVTec AD at publication; covariance regularization
  and dimension reduction matter for stability.
- Limitations noted by follow-ups (PatchCore paper): per-location Gaussians limit
  usable nominal context and require aligned, same-size inputs.
- Relevance: our Phase 4 implementation; deviations documented in
  `algorithms/padim.md`.

## PatchCore (Roth et al., CVPR 2022) — paper findings
https://arxiv.org/abs/2106.08265 (full text read via ar5iv, 2026-12-07)
- Approach: memory bank of *all* nominal patch embeddings (locally aware: 3x3
  neighbourhood average pooling; hierarchies 2+3 of WRN-50), reduced by greedy
  minimax coreset subsampling; score = max over patches of nearest-neighbour
  distance (Eq. 6), softmax re-weighting variant (Eq. 7); segmentation upsampled +
  Gaussian-smoothed (sigma=4).
- Findings (paper): MVTec AD image AUROC up to 99.6% (full bank 99.1%, coreset-10%
  99.0%); pixel AUROC ~98.1%, PRO ~93.5; inference 0.17–0.6 s/img in their setup.
  Coreset keeps performance while cutting memory/inference ~10x; random subsampling
  degrades coverage (their Fig. 3).
- Limitations: memory bank scales with dataset size; NN search cost without coresets.
- Relevance: our Phase 5 implementation; deviations (no Eq. 7, no JL projection)
  documented in `algorithms/patchcore.md`.

## EfficientAD (Batzner et al., WACV 2024) — paper findings
https://openaccess.thecvf.com/content/WACV2024/html/Batzner_EfficientAD_Accurate_Visual_Anomaly_Detection_at_Millisecond-Level_Latencies_WACV_2024_paper.html
(to be summarized; reference only — not a mandatory implementation)

## Survey + metrics papers
(to be summarized; note here any references that could not be accessed rather
than guessing their content)
