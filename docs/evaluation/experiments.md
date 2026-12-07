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

## 2026-12-07 — Autoencoder baseline, bottle + transistor
- Command: `python scripts/run_autoencoder.py --category {bottle,transistor}` (same config as above)
- bottle: image AUROC 0.8579, image AP 0.9554, pixel AUROC 0.7863, pixel AP 0.2078,
  AUPRO 0.5091; clf at t: P 1.000 R 0.603 F1 0.752; pixel P/R/F1 0.700/0.028/0.053;
  fit 159s, latency 2.02±0.69 ms/img.
- transistor: image AUROC 0.5646 (~chance), image AP 0.5416, pixel AUROC 0.6102,
  AUPRO 0.3983; clf at t: P 0.727 R 0.200 F1 0.314; pixel P/R/F1 0.190/0.012/0.022;
  fit 283s, latency 2.05±0.71 ms/img.
- Observation: AE fails hardest on transistor (small rigid object, subtle defects) —
  its blurry reconstructions barely differ between good and defective boards.
- Raw: `outputs/autoencoder/{bottle,transistor}/result.json`

## 2026-12-07 — PaDiM, grid + bottle + transistor
- Command: `python scripts/run_padim.py --category {grid,bottle,transistor}`
- Config: image_size=256, layers (layer2, layer3), n_dims=200, seed=0,
  val_ratio=0.1, threshold q=0.99 on val normals
- grid: image AUROC 0.9649, pixel AUROC 0.9676, AUPRO 0.9121; clf P 1.000 R 0.842
  F1 0.914; fit 3.3s, latency 7.03±1.26 ms/img.
- bottle: image AUROC 0.9952, pixel AUROC 0.9806, AUPRO 0.9383; clf P 0.984 R 0.984
  F1 0.984; fit 2.8s, latency 7.25±1.52 ms/img.
- transistor: image AUROC 0.9763, pixel AUROC 0.9743, AUPRO 0.9284; clf P 0.921
  R 0.875 F1 0.897; fit 5.3s, latency 7.46±1.56 ms/img.
- Observation vs autoencoder: PaDiM improves pixel AUROC by +0.28/+0.19/+0.36 and
  AUPRO by +0.41/+0.43/+0.53 on the three categories, with ~50x shorter fit; overlay
  hotspots are tight on defects instead of diffuse along edges.
- Raw: `outputs/padim/{grid,bottle,transistor}/result.json`

## 2026-12-07 — PatchCore, grid + bottle + transistor
- Command: `python scripts/run_patchcore.py --category {grid,bottle,transistor}`
- Config: image_size=256, layers (layer2, layer3), coreset_ratio=0.1, pool 3x3,
  seed=0, val_ratio=0.1, threshold q=0.99 on val normals
- grid: image AUROC 0.9933, pixel AUROC 0.9792, AUPRO 0.9217; clf P 0.982 R 0.965
  F1 0.973; fit 379.8s (k-center dominated), latency 33.07±1.81 ms/img.
- bottle: image AUROC 1.0000, pixel AUROC 0.9874, AUPRO 0.9437; clf P 1.000 R 0.984
  F1 0.992; fit 256.0s, latency 28.20±1.60 ms/img.
- transistor: image AUROC 0.9996, pixel AUROC 0.9747, AUPRO 0.9480; clf P 0.800
  R 1.000 F1 0.889; fit 243.8s, latency 31.12±4.90 ms/img.
- Observation: PatchCore is best on nearly all metrics — image AUROC +0.028/+0.005/+0.023
  and AUPRO +0.010/+0.005/+0.020 over PaDiM — at ~4-5x PaDiM's latency and ~100x its
  fit time (greedy k-center + per-image NN search are the costs).
- Raw: `outputs/patchcore/{grid,bottle,transistor}/result.json`

## 2026-12-07 — Extended benchmark: carpet, leather, cable, capsule (all 3 methods)
- Commands: `python scripts/run_{autoencoder,padim,patchcore}.py --category {carpet,leather,cable,capsule}`
(same configs as above; ~58 min total, sequential for clean latency)
- Results (image AUROC / pixel AUROC / AUPRO / latency ms / fit s):
  - carpet: AE 0.532/0.567/0.241/2.5/370 | PaDiM 0.996/0.988/0.943/7.0/6.5 | PC 0.985/0.989/0.933/39.4/424
  - leather: AE 0.935/0.834/0.632/2.3/272 | PaDiM 1.000/0.991/0.977/6.8/5.1 | PC 1.000/0.992/0.975/37.4/429
  - cable: AE 0.569/0.684/0.384/3.4/324 | PaDiM 0.887/0.970/0.897/7.1/5.7 | PC 0.996/0.986/0.940/38.8/376
  - capsule: AE 0.568/0.837/0.692/2.0/309 | PaDiM 0.880/0.982/0.915/7.9/5.5 | PC 0.989/0.989/0.927/35.3/284
- 7-category means (grid, bottle, transistor + the four above):
  image AUROC — AE 0.713, PaDiM 0.957, PatchCore 0.995.
  pixel AUROC — AE 0.715, PaDiM 0.979, PatchCore 0.985.
  AUPRO — AE 0.479, PaDiM 0.930, PatchCore 0.941.
- Failure analysis (`scripts/analyze_failures.py`):
  - PaDiM on cable: worst false negatives are `cable_swap` defects (scores ~37 vs
    good ~82) — wires swapped between positions look locally normal; per-location
    Gaussians miss the global inconsistency. PatchCore fixes this (0.996) because its
    memory bank is shared across locations. See `outputs/padim/cable/failures.png`.
  - AE on carpet: image AUROC 0.53 (chance) — reconstruction error does not
    separate defects on stochastic texture. See `outputs/autoencoder/carpet/failures.png`.
  - PaDiM on capsule (0.880 img AUROC): misranks structurally plausible defects.
  - PatchCore on carpet (0.985) FPs: good carpets with unusual yarn patterns.
- Figures: `outputs/benchmark/summary_7cat.png` (all metrics, latency, fit time).
- Raw: `outputs/{autoencoder,padim,patchcore}/{carpet,leather,cable,capsule}/result.json`
