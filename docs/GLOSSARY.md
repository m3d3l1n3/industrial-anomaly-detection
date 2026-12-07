# Glossary

- **Anomaly detection (AD)**: flagging samples that deviate from learned normality.
- **Localization**: pixel-level indication of *where* a defect is.
- **AUROC**: area under the ROC curve; threshold-free ranking quality (1.0 = perfect).
- **AP**: average precision; area under precision–recall curve.
- **AUPRO**: area under the per-region-overlap curve (localization metric; see
  `evaluation/metrics.md` for our exact definition).
- **Memory bank**: stored set of "normal" feature vectors used at inference (PatchCore).
- **Coreset**: small representative subset of a large feature set.
- **Mahalanobis distance**: distance to a Gaussian, accounting for feature covariance.
- **Receptive field**: image region a feature vector "sees" in the original image.
