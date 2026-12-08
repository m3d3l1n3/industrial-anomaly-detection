"""PatchCore: towards total recall in industrial anomaly detection.

Paper: Roth et al., CVPR 2022, arXiv:2106.08265.

Core idea: keep a memory bank of *all* patch embeddings from the defect-free training
images (not a per-location model like PaDiM). A test patch is scored by its distance
to the nearest memory-bank entry; the image score is the maximum patch score — one
bad patch makes the whole image anomalous. To keep the bank searchable it is reduced
by greedy coreset subsampling (minimax k-center): repeatedly add the point that is
farthest from all already-selected points, which best preserves feature-space
coverage (random subsampling loses whole clusters; see the paper's Fig. 3).

Pipeline (following the paper's §3):
1. **Locally aware patch features.** For each block output, average-pool over a
   p x p neighbourhood (stride 1, pad to keep resolution) so each cell aggregates
   local context; then merge two adjacent hierarchies (layer2 + layer3) at the
   higher resolution. Each spatial cell = one patch embedding.
2. **Memory bank.** All patch embeddings of all training images, L2 layout (M, C).
3. **Coreset.** Greedy minimax k-center subsampling to ``coreset_ratio`` of M.
4. **Scoring.** Per patch: squared distance to nearest bank entry (Eq. 6 of the
   paper). Segmentation map = distances realigned spatially, bilinearly upsampled,
   Gaussian-smoothed (sigma=4, paper's value). Image score = max of the smoothed map.

Deviations from the paper (documented):
- Eq. 7 re-weighting of the max score (softmax over the b nearest bank entries) is
  not implemented; we use the plain maximax patch score.
- The paper applies a Johnson-Lindenstrauss random projection inside coreset
  selection for speed; our memory banks are small enough to run k-center in the
  full 1536-dim space.
- Images are resized to 256x256 (paper resizes + center-crops; ours keep aspect
  by construction of the dataset transform).
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .features import BackboneFeatures, merge_multi_layer

__all__ = ["PatchCoreDetector"]


class PatchCoreDetector:
    """PatchCore detector: coreset-reduced memory bank + nearest-neighbour scoring.

    Fitted state:
    - bank: the coreset of patch embeddings, (K, C) — this IS the model
    - map_size: (h, w) of the patch grid, needed to realign scores into a map
    """

    def __init__(
        self,
        image_size: int = 256,
        layers: tuple[str, ...] = ("layer2", "layer3"),
        coreset_ratio: float = 0.1,
        pool_size: int = 3,
        backbone: BackboneFeatures | None = None,
        device: str | None = None,
    ):
        self.image_size = image_size
        self.layers = layers
        self.coreset_ratio = coreset_ratio  # target fraction of the bank to keep
        self.pool_size = pool_size          # neighbourhood aggregation side (3 = 3x3)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.backbone = backbone or BackboneFeatures(layers, device=self.device)
        self.bank: torch.Tensor | None = None  # (K, C) coreset patch embeddings
        self.map_size: tuple[int, int] | None = None

    # ------------------------------------------------------------------ fit
    @torch.no_grad()
    def _patch_embeddings(self, images: torch.Tensor) -> torch.Tensor:
        """images (B,3,H,W) -> patch embeddings (B, C, h, w).

        Two steps beyond plain feature extraction (this is what "locally aware"
        means in the paper):
        1. 3x3 average pooling, stride 1: every feature cell is replaced by the mean
           of its 3x3 neighbourhood. Same grid size (padding=1), but each cell now
           encodes local context — bigger receptive field without downsampling.
        2. Merge layer2+layer3 at layer2 resolution -> 1536-dim descriptor per cell.
        """
        feats = self.backbone.extract(images)
        p, pad = self.pool_size, self.pool_size // 2
        pooled = [F.avg_pool2d(f, kernel_size=p, stride=1, padding=pad) for f in feats]
        merged = merge_multi_layer(pooled, (feats[0].shape[2], feats[0].shape[3]))
        self.map_size = (merged.shape[2], merged.shape[3])
        return merged

    @torch.no_grad()
    def fit(self, train_dataset: Dataset, batch_size: int = 8, seed: int = 0, **_unused) -> dict:
        """Build the memory bank, then compress it with the greedy coreset.

        Shape journey (256px input, 264 train images): per batch (B, 1536, 32, 32)
        -> per batch flattened (B*1024, 1536) -> full bank (270k, 1536)
        -> coreset (27k, 1536) moved to CPU for storage.
        """
        loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
        parts = []
        for batch in loader:
            e = self._patch_embeddings(batch["image"].to(self.device))  # (B, C, h, w)
            # Rearrange to a flat (patches, channels) matrix: each ROW is one patch's
            # embedding — the layout k-center and k-NN both operate on.
            parts.append(e.permute(0, 2, 3, 1).reshape(-1, e.shape[1]))  # (B*h*w, C)
        bank = torch.cat(parts)  # (M, C) memory bank
        m = bank.shape[0]
        k = max(1, int(round(m * self.coreset_ratio)))
        coreset = self._greedy_kcenter(bank, k, seed)
        # Stored on CPU: 27k x 1536 floats ~ 166 MB; moved to GPU only during predict.
        self.bank = coreset.cpu()
        return {"memory_bank": m, "coreset": k, "dims": bank.shape[1]}

    @staticmethod
    def _greedy_kcenter(bank: torch.Tensor, k: int, seed: int) -> torch.Tensor:
        """Greedy minimax k-center (farthest-point sampling).

        bank: (M, C) on GPU. Returns the selected (k, C) rows.

        Algorithm: keep a running "distance to nearest selected point" for every
        bank entry (d2min). Repeat k times: select the point with the LARGEST such
        distance (it is the least-covered point), then shrink everyone's d2min with
        the distance to the new center. The first center is random (seeded).

        Cost: each iteration is one (M, C) @ (C,) matvec -> O(M*C); total O(M*C*k),
        which runs in seconds-to-minutes on a GPU for our sizes.
        """
        norms = bank.square().sum(dim=1)  # (M,) squared L2 norms, reused every iteration
        d2min = torch.full((bank.shape[0],), float("inf"), device=bank.device)
        g = torch.Generator().manual_seed(seed)
        selected = torch.empty(k, dtype=torch.long)
        for i in range(k):
            # Iteration 0: random start (avoids bias toward index order); after that,
            # always extend the cover at its worst-covered point.
            idx = int(torch.randint(bank.shape[0], (1,), generator=g)) if i == 0 else int(d2min.argmax())
            selected[i] = idx
            c = bank[idx]
            # Squared distance from EVERY bank row to the new center, via the identity
            # ||a - b||^2 = ||a||^2 + ||b||^2 - 2 a.b — one matmul instead of a loop.
            # Note c.square().sum() is the scalar ||c||^2 (c is one vector).
            d2 = (norms + c.square().sum() - 2.0 * bank @ c).clamp_min_(0)
            torch.minimum(d2min, d2, out=d2min)  # keep, per point, the best cover so far
        return bank[selected]

    # -------------------------------------------------------------- predict
    @torch.no_grad()
    def predict(self, image: torch.Tensor) -> tuple[float, np.ndarray]:
        """image (3,H,W) normalized -> (score, (H, W) anomaly map)."""
        self._check_fitted()
        e = self._patch_embeddings(image.unsqueeze(0))  # (1, C, h, w)
        c, h, w = e.shape[1], e.shape[2], e.shape[3]
        queries = e.reshape(c, -1).T.contiguous()  # (L, C): L = h*w query patches
        bank = self.bank.to(self.device)
        # Squared L2 from every query patch to every bank entry, in one matmul:
        # ||q - b||^2 = ||q||^2 + ||b||^2 - 2 q.b, applied row-wise -> (L, K).
        d2 = (
            queries.square().sum(dim=1, keepdim=True)
            + bank.square().sum(dim=1)
            - 2.0 * queries @ bank.T
        ).clamp_min_(0)  # (L, K)
        # Nearest-neighbour distance per patch = min over the bank; sqrt recovers the
        # true Euclidean distance (we worked in squared space for the algebra).
        patch_scores = d2.min(dim=1).values.sqrt().reshape(h, w).cpu().numpy()
        up = cv2.resize(patch_scores, (self.image_size, self.image_size), interpolation=cv2.INTER_LINEAR)
        smooth = cv2.GaussianBlur(up, (0, 0), 4)  # sigma=4, paper's value
        return float(smooth.max()), smooth

    def _check_fitted(self) -> None:
        if self.bank is None:
            raise RuntimeError("PatchCoreDetector is not fitted")

    # ---------------------------------------------------------------- persist
    def save(self, path: str | Path) -> None:
        """Save the coreset bank + config. The bank already lives on the CPU."""
        self._check_fitted()
        torch.save(
            {
                "image_size": self.image_size,
                "layers": self.layers,
                "coreset_ratio": self.coreset_ratio,
                "pool_size": self.pool_size,
                "bank": self.bank,
                "map_size": self.map_size,
            },
            path,
        )

    @classmethod
    def load(cls, path: str | Path, device: str | None = None) -> "PatchCoreDetector":
        """Rebuild a fitted PatchCore from a checkpoint (mirrors save())."""
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        det = cls(
            image_size=ckpt["image_size"],
            layers=tuple(ckpt["layers"]),
            coreset_ratio=ckpt["coreset_ratio"],
            pool_size=ckpt["pool_size"],
            device=device,
        )
        det.bank = ckpt["bank"]
        det.map_size = tuple(ckpt["map_size"])
        return det
