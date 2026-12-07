"""Pretrained backbone feature extraction shared by PaDiM and PatchCore.

We use torchvision's WideResNet-50-2 (ImageNet-pretrained) with its parameters frozen.
A forward hook captures the output of each requested residual block. Features from
different blocks are bilinearly resized to a common spatial size before being merged —
this is how a "patch" gets a multi-scale embedding tied to one image location.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
import torchvision

__all__ = ["BackboneFeatures", "IMAGENET_INPUT_SIZE"]


class BackboneFeatures:
    """Extracts intermediate feature maps from a frozen pretrained WRN-50-2.

    Example: ``BackboneFeatures(("layer2", "layer3"))`` returns, per forward pass,
    the two block outputs as (B, C, h, w) tensors.
    """

    def __init__(self, layers: tuple[str, ...] = ("layer2", "layer3"), device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.layers = layers
        self.model = torchvision.models.wide_resnet50_2(weights="IMAGENET1K_V2")
        self.model.eval().to(self.device)
        for p in self.model.parameters():
            p.requires_grad_(False)
        self._features: dict[str, torch.Tensor] = {}
        for name in layers:
            module = dict(self.model.named_modules())[name]
            module.register_forward_hook(self._hook(name))

    def _hook(self, name: str):
        def fn(_module, _inputs, output):
            self._features[name] = output

        return fn

    @torch.no_grad()
    def extract(self, images: torch.Tensor) -> list[torch.Tensor]:
        """images: (B, 3, H, W) normalized -> list of (B, C_i, h_i, w_i), in ``layers`` order."""
        self._features = {}
        self.model(images.to(self.device))
        return [self._features[name] for name in self.layers]


def merge_multi_layer(features: list[torch.Tensor], size: tuple[int, int]) -> torch.Tensor:
    """Resize each feature map to ``size`` (h, w) and concatenate channels.

    Returns (B, C_total, h, w): every spatial cell is a multi-scale patch embedding.
    """
    resized = [
        F.interpolate(f, size=size, mode="bilinear", align_corners=False) for f in features
    ]
    return torch.cat(resized, dim=1)
