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
    """One encoder block: conv that HALVES the spatial size + normalization + activation.

    - kernel_size=3, stride=2, padding=1: output size = input/2 (e.g. 256 -> 128),
      standard "downsampling conv" pattern.
    - BatchNorm2d: normalizes each channel's activations across the batch, which
      stabilizes and speeds up training.
    - ReLU: introduces non-linearity; `inplace=True` reuses memory for the output.
    """
    return nn.Sequential(
        nn.Conv2d(cin, cout, kernel_size=3, stride=2, padding=1),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


def _up_block(cin: int, cout: int) -> nn.Sequential:
    """One decoder block: DOUBLE the spatial size + refine with a conv.

    We deliberately use nn.Upsample + a regular conv instead of ConvTranspose2d:
    transposed convolutions with overlapping strides produce checkerboard artifacts
    in the output, which would show up as structured error patterns in our anomaly
    maps. Resize-then-conv avoids that at the same cost.
    """
    return nn.Sequential(
        nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
        nn.Conv2d(cin, cout, kernel_size=3, padding=1),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class ConvAutoencoder(nn.Module):
    """256x256 input -> 16x16x256 bottleneck -> 256x256 reconstruction.

    `base` (default 32) is the channel multiplier: the network goes 3 -> 32 -> 64 ->
    128 -> 256 channels in the encoder and back in the decoder. The bottleneck is the
    16x16x256 tensor in the middle: everything the network keeps about an image must
    fit through there, which is what forces it to learn the "normal" sub-manifold.
    """

    def __init__(self, base: int = 32):
        super().__init__()
        # Encoder: 256x256 -> 128 -> 64 -> 32 -> 16 spatial; channels 3 -> base*8.
        self.encoder = nn.Sequential(
            _conv_block(3, base),
            _conv_block(base, base * 2),
            _conv_block(base * 2, base * 4),
            _conv_block(base * 4, base * 8),
        )
        # Decoder: mirror of the encoder. The final block has NO activation — its
        # output is the reconstructed image in normalized space (MSE targets are
        # unbounded, so squashing with ReLU/sigmoid would bias reconstructions).
        self.decoder = nn.Sequential(
            _up_block(base * 8, base * 4),
            _up_block(base * 4, base * 2),
            _up_block(base * 2, base),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(base, 3, kernel_size=3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, 3, 256, 256) -> reconstruction (B, 3, 256, 256)."""
        return self.decoder(self.encoder(x))


class AutoencoderDetector:
    """Trains the AE on defect-free data; scores by smoothed reconstruction error.

    Follows the shared detector contract: fit(train_dataset) learns from normals
    only; predict(image) returns (image score, anomaly map).
    """

    def __init__(self, image_size: int = 256, base: int = 32, device: str | None = None):
        self.image_size = image_size
        self.base = base  # kept for save/load: we must rebuild the same architecture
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
        """Train the autoencoder with plain MSE reconstruction loss.

        Standard supervised training loop (the "supervision" is the image itself):
        for each batch, reconstruct, measure MSE against the input, backpropagate,
        update weights with Adam. Seeds are fixed first so runs are reproducible.
        """
        torch.manual_seed(seed)
        np.random.seed(seed)
        # DataLoader batches the dataset into tensors. shuffle=True reshuffles the
        # order every epoch (good SGD practice); num_workers=0 loads in the main
        # process — simplest and fine for a few hundred images.
        loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
        # Validation loader only if a non-empty val split was provided; used purely
        # to monitor overfitting (reconstruction error on unseen NORMALS).
        val_loader = (
            DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
            if val_dataset is not None and len(val_dataset) > 0
            else None
        )
        opt = torch.optim.Adam(self.model.parameters(), lr=lr)
        history: list[dict] = []
        for epoch in range(1, epochs + 1):
            self.model.train()  # enables BatchNorm/Dropout training behavior
            train_loss, n = 0.0, 0
            for batch in loader:
                img = batch["image"].to(self.device)
                rec = self.model(img)
                loss = F.mse_loss(rec, img)  # mean squared pixel error: the objective
                opt.zero_grad()   # clear gradients from the previous step
                loss.backward()   # backpropagate: compute d(loss)/d(weights)
                opt.step()        # Adam update step
                # Accumulate epoch loss, weighting by batch size so the final
                # average is per-image, not per-batch.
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
        """Mean reconstruction MSE over a loader, without gradient computation.

        @torch.no_grad() disables autograd: less memory, faster. self.model.eval()
        switches BatchNorm to inference mode (uses running statistics, not batch
        statistics) — forgetting .eval() is a classic eval-time bug.
        """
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
        """image: (3,H,W) normalized tensor -> (score, (H,W) anomaly map).

        1. Run the (now eval-mode) model to get the reconstruction.
        2. Per-pixel MSE across channels = anomaly map: squared error averaged over
           the RGB channels, one value per pixel. `mean(dim=1)` is the channel dim.
        3. Gaussian-smooth the map (defects are regions; single-pixel spikes are
           noise) and take the MAX as the image score — if any region reconstructs
           badly, the whole product is suspicious.
        """
        self.model.eval()
        x = image.unsqueeze(0).to(self.device)  # add batch dim: (3,H,W) -> (1,3,H,W)
        rec = self.model(x)
        mse = ((x - rec) ** 2).mean(dim=1)[0]  # (1,3,H,W) -> (H, W); [0] drops batch dim
        amap = mse.cpu().numpy()
        smooth = cv2.GaussianBlur(amap, (0, 0), self.map_sigma)
        return float(smooth.max()), amap

    # ---------------------------------------------------------------- persist
    def save(self, path: str | Path) -> None:
        """Serialize the fitted detector to disk (torch checkpoint format).

        A state_dict is a dict mapping parameter names to tensors — the standard
        PyTorch way to save weights. We also store the constructor arguments
        (image_size, base) needed to rebuild the identical architecture on load.
        """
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
        """Rebuild a detector from a checkpoint saved by save().

        classmethod: called on the class, not an instance — we construct a fresh
        detector with the saved architecture, then copy the weights in.
        map_location="cpu" loads to CPU first (safe even if the checkpoint was saved
        from GPU); the constructor's device handling moves the model afterwards.
        """
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        det = cls(image_size=ckpt["image_size"], base=ckpt["base"], device=device)
        det.model.load_state_dict(ckpt["state_dict"])  # strict shape check is built in
        return det
