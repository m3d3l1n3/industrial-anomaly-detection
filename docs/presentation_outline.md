# Slide deck outline (for the defense)

Target: 12–15 slides, ~12 min + questions. Numbers all trace to
`docs/evaluation/experiments.md`. Suggested visuals in *italics.

1. **Title** — Industrial Visual Anomaly Detection & Defect Localization. Name,
   UVT CV lab, date.
2. **Motivation** — industrial QA needs defect detection; defects are rare/diverse/
   unlabelled → can't train a classifier per defect. *One figure: MVTec examples with
   masks (outputs/explore_mvtec.png).*
3. **Problem setting** — cold-start / one-class: train on defect-free only; deliver
   score + classification + pixel map. Protocol & leakage rules.
4. **Dataset** — MVTec AD: 15 categories, we benchmark 7 (3 textures + 4 objects);
   train/test/mask structure.
5. **Method 1: Autoencoder baseline** — architecture sketch (4 conv blocks,
   bottleneck), MSE; error map = anomaly map. *Overlay showing edge-error failure.*
6. **Method 2: PaDiM** — WRN-50 features, per-patch Gaussian, Mahalanobis distance;
   *map overlay with tight hotspot (outputs/padim/grid/overlay_0.png).*
7. **Method 3: PatchCore** — memory bank + greedy k-center coreset + k-NN;
   *coreset-vs-random coverage intuition figure.*
8. **Evaluation methodology** — AUROC/AP/AUPRO definitions (one line each);
   threshold = 99th percentile of held-out *training* normals → no leakage.
9. **Results** — the 7-category means table; *summary_7cat.png figure.*
10. **Failure analysis** — AE chance-level on carpet; PaDiM cable_swap blind spot
    (locals fine, globally wrong) vs PatchCore 0.996; *failures.png grids.*
11. **Trade-offs** — quality vs latency vs fit time; when to pick which method.
12. **Demo** — live Gradio demo or screen recording: upload → score/class/heatmap.
13. **Limitations & future work** — ImageNet-frozen features, PatchCore latency,
    lighting robustness, EfficientAD direction.
14. **Conclusion** — three-method progression, honest numbers, reproducible repo.

## Rehearsal checklist
- [ ] Can you derive AUROC and Mahalanobis distance on the whiteboard? (LEARNING_NOTES)
- [ ] Can you justify each documented deviation from the papers? (docs/algorithms/)
- [ ] Can you explain why AUPRO exists and its exact definition? (metrics.md)
- [ ] Live demo path: `python scripts/demo.py`, pick patchcore/bottle, upload a
      broken bottle test image → expect ANOMALOUS with hotspot on the defect.
- [ ] Anticipated questions + answers: docs/PRESENTATION.md §9.
