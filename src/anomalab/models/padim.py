"""PaDiM: a Patch Distribution Modeling framework for anomaly detection.

Paper: Bergmann et al., "PaDiM: a Patch Distribution Modeling Framework for Anomaly
Detection and Localization", arXiv:2011.08785.

Core idea: split the image into a grid of patches (one per spatial cell of the
resized feature maps). Each patch is embedded by a frozen pretrained CNN (multi-layer
features merged at one resolution). We assume the embeddings of *normal* patches at
each location follow a multivariate Gaussian, estimate its mean and covariance from
the defect-free training set, and score test patches by Mahalanobis distance:
    D(x) = sqrt( (x - mu)^T Sigma^{-1} (x - mu) )
D is large when the patch embedding is atypical in *correlated* feature space —
unlike Euclidean distance it accounts for how features vary together.

Deviations from the paper (documented):
- Paper concatenates layers 1+2+3 of WRN-50 (1792 ch) and randomly keeps 550 dims;
  we use layers 2+3 (512+1024=1536 ch) and keep ``n_dims=200``. Skipping layer 1 cuts
  memory ~4x with negligible quality change and matches common practice (anomalib
  default).
- We merge features at layer-2 resolution (32x32 for 256px input) instead of the
  largest (layer-1, 64x64): 4x fewer per-patch Gaussians, proportionally less memory.
- Covariance regularization constant 0.01 on the diagonal (paper's value).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .features import BackboneFeatures, merge_multi_layer

__all__ = ["PaDiMDetector"]


class PaDiMDetector:
    """PaDiM detector: per-patch multivariate Gaussians + Mahalanobis scoring.

    Fitted state:
    - projection: which of the 1536 merged channels we randomly kept (n_dims,)
    - mu: per-location Gaussian means, (L, n_dims) where L = h*w patch locations
    - inv_cov: per-location inverse covariances, (L, n_dims, n_dims)
    """

    def __init__(
        self,
        image_size: int = 256,
        layers: tuple[str, ...] = ("layer2", "layer3"),
        n_dims: int = 200,
        backbone: BackboneFeatures | None = None,
        device: str | None = None,
    ):
        self.image_size = image_size
        self.layers = layers
        self.n_dims = n_dims
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        # `backbone` can be injected so PaDiM and PatchCore share one network instance
        # (same weights, one memory footprint) when benchmarking both.
        self.backbone = backbone or BackboneFeatures(layers, device=self.device)
        self.projection: torch.Tensor | None = None  # (n_dims,) selected channel indices
        self.mu: torch.Tensor | None = None  # (L, n_dims) per-patch Gaussian means
        self.inv_cov: torch.Tensor | None = None  # (L, n_dims, n_dims) inverses
        self.map_size: tuple[int, int] | None = None  # (h, w) feature resolution

    # ------------------------------------------------------------------ fit
    @torch.no_grad()
    def _embed(self, images: torch.Tensor) -> torch.Tensor:
        """images (B,3,H,W) -> patch embeddings (B, n_dims, h, w).

        Runs the frozen backbone, merges layer2+layer3 at layer2's resolution, and
        keeps only the randomly selected `n_dims` channels (created once, then reused
        — the seed makes the choice identical across fit and predict).
        """
        feats = self.backbone.extract(images)
        # Merge at the resolution of the first (highest-resolution) requested layer.
        target = (feats[0].shape[2], feats[0].shape[3])
        merged = merge_multi_layer(feats, target)  # (B, C_total, h, w)
        if self.projection is None:
            # Random dimension selection (PaDiM paper): pick n_dims random channels.
            # Fewer dims -> covariance estimation is stable and invertible with the
            # few training images we have. Seeded generator => reproducible choice.
            g = torch.Generator().manual_seed(0)
            perm = torch.randperm(merged.shape[1], generator=g)
            self.projection = perm[: self.n_dims].to(self.device)
        self.map_size = target
        # Indexing with a LongTensor on dim 1 selects exactly those channels.
        return merged[:, self.projection, :, :]

    @torch.no_grad()
    def fit(self, train_dataset: Dataset, batch_size: int = 16, **_unused) -> dict:
        """Estimate per-patch Gaussians from defect-free training images.

        Shape journey (256px input, defaults): backbone gives (B, 200, 32, 32) per
        batch -> concatenated (N, 200, 32, 32) -> rearranged to (L=1024, N, 200):
        for EACH of the 1024 patch locations we stack the N training embeddings.
        Then per location: mean over N (mu), sample covariance over N (Sigma),
        regularize, invert. No gradient anywhere — this is pure statistics.
        """
        loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
        embeddings = [self._embed(batch["image"].to(self.device)) for batch in loader]
        e = torch.cat(embeddings)  # (N, D, h, w)
        n, d, h, w = e.shape
        # permute(2, 3, 0, 1): (N, D, h, w) -> (h, w, N, D), then merge h,w into L.
        # Now dim 0 indexes patch LOCATION, dim 1 indexes the training image.
        e = e.permute(2, 3, 0, 1).reshape(h * w, n, d)  # (L, N, D)

        mu = e.mean(dim=1)  # (L, D): average embedding per location
        centered = e - mu.unsqueeze(1)  # broadcast subtract each location's mean
        # Sample covariance per location: sum_n centered[n] outer centered[n] / (n-1).
        # einsum "lnd,lne->lde": for every location l, (D x N) @ (N x D) -> (D x D).
        cov = torch.einsum("lnd,lne->lde", centered, centered) / (n - 1)  # (L, D, D)
        # Shrinkage regularization: add 0.01 on the diagonal. Without it, covariance
        # matrices from few samples can be near-singular and the inverse explodes.
        cov += 0.01 * torch.eye(d, device=self.device)  # regularization (paper value)
        # We store the INVERSE because predict only ever needs Sigma^{-1} in the
        # Mahalanobis formula — inverting once here saves recomputing it per image.
        self.mu, self.inv_cov = mu, torch.linalg.inv(cov)
        return {"n_train": n, "locations": h * w, "dims": d}

    # -------------------------------------------------------------- predict
    @torch.no_grad()
    def predict(self, image: torch.Tensor) -> tuple[float, np.ndarray]:
        """image (3,H,W) normalized -> (score, (H, W) anomaly map at image resolution).

        Mahalanobis distance per patch location:
            d2 = (x - mu) @ Sigma^{-1} @ (x - mu)^T
        computed for all L locations at once with one einsum.
        """
        self._check_fitted()
        e = self._embed(image.unsqueeze(0))  # (1, D, h, w)
        l = e.shape[2] * e.shape[3]
        # Flatten spatial dims into locations and put features last: (1, L, D).
        x = e.flatten(2).transpose(1, 2)  # (1, L, D)
        diff = x - self.mu.unsqueeze(0)  # (1, L, D): deviation from normal mean
        # "bld,ldm,blm->bl": for each batch item b and location l,
        # d2[b,l] = sum_{d,m} diff[b,l,d] * inv_cov[l,d,m] * diff[b,l,m].
        d2 = torch.einsum("bld,ldm,blm->bl", diff, self.inv_cov, diff)
        amap = d2.sqrt().reshape(1, *self.map_size)[0].cpu().numpy()  # (h, w)
        # Upsample the L=h*w distance grid to image resolution so the map aligns
        # with pixels for visualization and pixel-level metrics.
        up = F.interpolate(
            torch.from_numpy(amap)[None, None], size=(self.image_size, self.image_size),
            mode="bilinear", align_corners=False,
        )[0, 0].numpy()
        return float(up.max()), up

    def _check_fitted(self) -> None:
        if self.mu is None or self.inv_cov is None:
            raise RuntimeError("PaDiMDetector is not fitted")

    # ---------------------------------------------------------------- persist
    def save(self, path: str | Path) -> None:
        """Save the fitted statistical model (projection + mu + inv_cov).

        Unlike the autoencoder there are no neural weights here — the "model" IS
        the set of per-location Gaussians, ~164 MB of floats at default settings.
        Tensors are moved to CPU before saving for portability.
        """
        self._check_fitted()
        torch.save(
            {
                "image_size": self.image_size,
                "layers": self.layers,
                "n_dims": self.n_dims,
                "projection": self.projection.cpu(),
                "mu": self.mu.cpu(),
                "inv_cov": self.inv_cov.cpu(),
                "map_size": self.map_size,
            },
            path,
        )

    @classmethod
    def load(cls, path: str | Path, device: str | None = None) -> "PaDiMDetector":
        """Rebuild a fitted PaDiM from a checkpoint (mirrors save())."""
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        det = cls(
            image_size=ckpt["image_size"],
            layers=tuple(ckpt["layers"]),
            n_dims=ckpt["n_dims"],
            device=device,
        )
        det.projection = ckpt["projection"].to(det.device)
        det.mu = ckpt["mu"].to(det.device)
        det.inv_cov = ckpt["inv_cov"].to(det.device)
        det.map_size = tuple(ckpt["map_size"])
        return det
