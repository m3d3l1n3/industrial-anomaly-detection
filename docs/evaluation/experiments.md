# Experiment log

Every benchmark run gets a dated entry: command, config (seed, backbone, image size,
threshold strategy), environment, and results. **No numbers may appear elsewhere in
the docs unless they trace back to an entry here.**

## 2026-12-07 — Autoencoder baseline, grid (first real run)
- Command: `python scripts/run_autoencoder.py --category grid`
- Config: epochs=50, image_size=256, seed=0, val_ratio=0.1, threshold q=0.99 on val normals
- Environment: RTX 4070 Ti SUPER, torch 2.11.0+cu128
- Results: image AUROC 0.9666, image AP 0.9881, pixel AUROC 0.6894, pixel AP 0.0691,
  AUPRO 0.4992; classification at calibrated threshold (t=0.2947): P 1.000 R 0.509 F1 0.674;
  pixel P/R/F1 0.075/0.246/0.115; fit 180s, latency 1.78±0.57 ms/img.
- Observation: reconstruction error fires on all sharp grid edges, not just defects —
  image ranking works, localization poor. Overlay: `outputs/autoencoder/grid/overlay_0.png`.
- Raw: `outputs/autoencoder/grid/result.json`
