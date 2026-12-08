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

__all__ = ["BackboneFeatures", "merge_multi_layer"]


class BackboneFeatures:
    """Extracts intermediate feature maps from a frozen pretrained WRN-50-2.

    Example: ``BackboneFeatures(("layer2", "layer3"))`` returns, per forward pass,
    the two block outputs as (B, C, h, w) tensors.

    How it works mechanically: PyTorch modules let you attach "forward hooks" —
    callbacks fired with a module's output every time it runs. We attach one hook
    per requested block; calling the full network once then lets us read the
    captured intermediate activations out of a dict.
    """

    def __init__(self, layers: tuple[str, ...] = ("layer2", "layer3"), device: str | None = None):
        # Default to GPU if one is available; the class is the CUDA/CPU fallback
        # point for all downstream code.
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.layers = layers
        # weights="IMAGENET1K_V2" downloads/loads the official ImageNet-pretrained
        # weights — torchvision caches them under ~/.cache/torch on first use.
        self.model = torchvision.models.wide_resnet50_2(weights="IMAGENET1K_V2")
        self.model.eval().to(self.device)
        # Freeze: we never train the backbone. requires_grad_(False) tells PyTorch
        # not to build gradient bookkeeping for these parameters, saving memory.
        for p in self.model.parameters():
            p.requires_grad_(False)
        # Storage for the most recent forward pass's captured activations.
        self._features: dict[str, torch.Tensor] = {}
        for name in layers:
            # named_modules() maps every submodule's dotted name ("layer2", ...) to
            # the module itself; we register a hook that records its output.
            module = dict(self.model.named_modules())[name]
            module.register_forward_hook(self._hook(name))

    def _hook(self, name: str):
        """Build the hook callback for block `name`.

        A forward hook receives (module, input, output); we only need the output —
        the block's feature map — which we stash in self._features under its name.
        """

        def fn(_module, _inputs, output):
            self._features[name] = output

        return fn

    @torch.no_grad()
    def extract(self, images: torch.Tensor) -> list[torch.Tensor]:
        """images: (B, 3, H, W) normalized -> list of (B, C_i, h_i, w_i), in ``layers`` order.

        @torch.no_grad() disables gradient computation for the whole call — we only
        ever do inference with this backbone, and skipping gradients cuts memory use
        substantially.
        """
        self._features = {}  # clear leftovers from any previous forward pass
        self.model(images.to(self.device))  # run the network; hooks capture features
        # Read the captured maps back out in the requested layer order. Note this
        # intentionally runs the FULL network even if we only want early blocks —
        # a hook can only observe blocks the execution actually reaches.
        return [self._features[name] for name in self.layers]


def merge_multi_layer(features: list[torch.Tensor], size: tuple[int, int]) -> torch.Tensor:
    """Resize each feature map to ``size`` (h, w) and concatenate channels.

    Different blocks output different grid resolutions (layer2 = 32x32, layer3 = 16x16
    for 256px input). To combine them into ONE descriptor per image location, we
    bilinearly resize the coarser maps up to the finest one's grid, then concatenate
    along the channel dimension.

    Returns (B, C_total, h, w): every spatial cell is a multi-scale patch embedding.
    """
    resized = [
        F.interpolate(f, size=size, mode="bilinear", align_corners=False) for f in features
    ]
    # dim=1 is the channel dimension in (B, C, H, W): concatenation stacks the
    # per-layer descriptors channel-wise, e.g. 512 + 1024 -> 1536 channels.
    return torch.cat(resized, dim=1)
