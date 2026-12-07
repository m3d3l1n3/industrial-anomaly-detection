"""Convolutional autoencoder baseline for anomaly detection.

**Why reconstruction error indicates anomalies.** The autoencoder is trained with
MSE to reconstruct *defect-free* images. It learns the manifold of normal appearance;
an input that deviates from it (a scratch, a missing part) is reconstructed poorly,
so the per-pixel error spikes at defect locations. The per-pixel MSE error map is
therefore our anomaly map, and its maximum (after Gaussian smoothing) is the
image-level score.

**Known limitations** (documented for the defense):
- The AE can generalize too well and reconstruct anomalies it has never seen,
  especially uniform-texture or large anomalies.
- MSE conflates "wrong texture" with "wrong position": a one-pixel shift of a sharp
  edge yields large error everywhere along the edge, so localization is blurry.
- Score scale is dataset-dependent, so thresholds must be recalibrated per category.

Architecture: four stride-2 conv blocks (256 -> 16 spatial, 3 -> 256 channels),
symmetric decoder with bilinear upsampling + conv (avoids ConvTranspose checkerboard
artifacts). Trained with Adam on MSE for ``epochs`` epochs.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

__all__ = ["ConvAutoencoder", "AutoencoderDetector"]


def _conv_block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, kernel_size=3, stride=2, padding=1),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


def _up_block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
        nn.Conv2d(cin, cout, kernel_size=3, padding=1),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class ConvAutoencoder(nn.Module):
    """256x256 input -> 16x16x256 bottleneck -> 256x256 reconstruction."""

    def __init__(self, base: int = 32):
        super().__init__()
        self.encoder = nn.Sequential(
            _conv_block(3, base),
            _conv_block(base, base * 2),
            _conv_block(base * 2, base * 4),
            _conv_block(base * 4, base * 8),
        )
        self.decoder = nn.Sequential(
            _up_block(base * 8, base * 4),
            _up_block(base * 4, base * 2),
            _up_block(base * 2, base),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(base, 3, kernel_size=3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


class AutoencoderDetector:
    """Trains the AE on defect-free data; scores by smoothed reconstruction error."""

    def __init__(self, image_size: int = 256, base: int = 32, device: str | None = None):
        self.image_size = image_size
        self.base = base
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = ConvAutoencoder(base=base).to(self.device)
        self.map_sigma = 4  # Gaussian smoothing (pixels) before taking the max

    # ------------------------------------------------------------------ fit
    def fit(
        self,
        train_dataset: Dataset,
        val_dataset: Dataset | None = None,
        epochs: int = 50,
        batch_size: int = 16,
        lr: float = 1e-3,
        seed: int = 0,
        verbose: bool = True,
    ) -> dict:
        torch.manual_seed(seed)
        np.random.seed(seed)
        loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
        val_loader = (
            DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
            if val_dataset is not None and len(val_dataset) > 0
            else None
        )
        opt = torch.optim.Adam(self.model.parameters(), lr=lr)
        history: list[dict] = []
        for epoch in range(1, epochs + 1):
            self.model.train()
            train_loss, n = 0.0, 0
            for batch in loader:
                img = batch["image"].to(self.device)
                rec = self.model(img)
                loss = F.mse_loss(rec, img)
                opt.zero_grad()
                loss.backward()
                opt.step()
                train_loss += loss.item() * len(img)
                n += len(img)
            entry = {"epoch": epoch, "train_mse": train_loss / n}
            if val_loader is not None:
                entry["val_mse"] = self._eval_mse(val_loader)
            history.append(entry)
            if verbose and (epoch == 1 or epoch % 10 == 0):
                msg = f"epoch {epoch:3d} train_mse={entry['train_mse']:.5f}"
                if "val_mse" in entry:
                    msg += f" val_mse={entry['val_mse']:.5f}"
                print(msg)
        return {"history": history}

    @torch.no_grad()
    def _eval_mse(self, loader: DataLoader) -> float:
        self.model.eval()
        total, n = 0.0, 0
        for batch in loader:
            img = batch["image"].to(self.device)
            total += F.mse_loss(self.model(img), img).item() * len(img)
            n += len(img)
        return total / n

    # -------------------------------------------------------------- predict
    @torch.no_grad()
    def predict(self, image: torch.Tensor) -> tuple[float, np.ndarray]:
        """image: (3,H,W) normalized tensor -> (score, (H,W) anomaly map)."""
        self.model.eval()
        x = image.unsqueeze(0).to(self.device)
        rec = self.model(x)
        mse = ((x - rec) ** 2).mean(dim=1)[0]  # (H, W)
        amap = mse.cpu().numpy()
        smooth = cv2.GaussianBlur(amap, (0, 0), self.map_sigma)
        return float(smooth.max()), amap

    # ---------------------------------------------------------------- persist
    def save(self, path: str | Path) -> None:
        torch.save(
            {
                "image_size": self.image_size,
                "base": self.base,
                "state_dict": self.model.state_dict(),
            },
            path,
        )

    @classmethod
    def load(cls, path: str | Path, device: str | None = None) -> "AutoencoderDetector":
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        det = cls(image_size=ckpt["image_size"], base=ckpt["base"], device=device)
        det.model.load_state_dict(ckpt["state_dict"])
        return det
