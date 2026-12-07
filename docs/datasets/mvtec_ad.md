# MVTec AD

## Acquisition (as of 2026-12)
The official archive is **form-gated**: request it at
https://www.mvtec.com/research-teaching/datasets/mvtec-ad (name + email), download the
provided link (CC BY-NC-SA 4.0, ~5 GB `mvtec_anomaly_detection.tar.xz`), then:

```bash
python scripts/download_mvtec.py <archive> --dest data/mvtec_ad
```

Do not commit the dataset to Git (`data/` is ignored).

## Directory layout
```
<root>/<category>/
    train/good/*.png                # defect-free training images
    test/<defect_type>/*.png        # test images ("good" + defect types)
    ground_truth/<defect_type>/*_mask.png
```
15 categories (10 textures: grid, carpet, leather, tile, wood, ...; 5 objects:
bottle, transistor, cable, capsule, ...). Initial focus categories: **grid, bottle, transistor**.

## Leakage rules
- `train/` is defect-free (`good` only); `src/anomalab/dataset.py` raises if not.
- Fitting and threshold calibration may use `train/` + a held-out split of it only.
- `test/` and `ground_truth/` are for evaluation only.

## Verified counts (extracted 2026-12-07, official archive)
| category | train good | test good | test anomalous | defect types |
|---|---|---|---|---|
| grid | 264 | 21 | 57 | bent, broken, glue, metal_contamination, thread |
| bottle | 209 | 20 | 63 | broken_large, broken_small, contamination |
| transistor | 213 | 60 | 40 | bent_lead, cut_lead, damaged_case, misplaced |

Visualization (`outputs/explore_mvtec.png`) confirms images, masks and overlays align.
