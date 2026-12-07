"""Anomaly detection models. Each detector exposes:

- ``fit(train_dataset, val_dataset=None)`` — learn from defect-free data only.
- ``predict(image) -> (score, amap)`` — image-level score and (H, W) anomaly map
  at the model input resolution.

Both PaDiM and PatchCore follow the same interface so benchmarking can treat
methods uniformly.
"""
