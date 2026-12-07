"""Gradio demo: pick a method + fitted category model, upload an image, get the
anomaly score, classification, heatmap and overlay, plus measured latency.

Detectors are loaded lazily from `outputs/<method>/<category>/model.pt|pth` (fitted
by the run_* scripts). Thresholds come from each result.json (calibrated on held-out
training normals — never on test data).

Run: python scripts/demo.py  (then open the printed local URL)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import gradio as gr
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from anomalab.dataset import IMAGENET_MEAN, IMAGENET_STD  # noqa: E402
from anomalab.models.autoencoder import AutoencoderDetector  # noqa: E402
from anomalab.models.padim import PaDiMDetector  # noqa: E402
from anomalab.models.patchcore import PatchCoreDetector  # noqa: E402
from anomalab.viz import colorize, overlay  # noqa: E402

RESULTS_DIR = Path("outputs")
LOADERS = {
    "autoencoder": (AutoencoderDetector, "model.pth"),
    "padim": (PaDiMDetector, "model.pt"),
    "patchcore": (PatchCoreDetector, "model.pt"),
}

_cache: dict = {}


def available_models() -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for method, (_cls, fname) in LOADERS.items():
        cats = sorted(
            p.parent.name
            for p in (RESULTS_DIR / method).glob(f"*/{fname}")
            if (p.parent / "result.json").exists()
        )
        out[method] = cats
    return out


def get_detector(method: str, category: str):
    key = (method, category)
    if key not in _cache:
        cls, fname = LOADERS[method]
        _cache[key] = cls.load(RESULTS_DIR / method / category / fname)
    return _cache[key]


def get_threshold(method: str, category: str) -> float:
    r = json.loads((RESULTS_DIR / method / category / "result.json").read_text())
    return float(r["classification"]["threshold"])


def predict(method: str, category: str, image: np.ndarray):
    if image is None:
        return [None] * 5
    det = get_detector(method, category)
    threshold = get_threshold(method, category)

    img = torch.from_numpy(image.astype(np.float32) / 255.0).permute(2, 0, 1)
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    img = (img - mean) / std

    t0 = time.perf_counter()
    score, amap = det.predict(img)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    latency_ms = (time.perf_counter() - t0) * 1000

    label = "ANOMALOUS" if score >= threshold else "NORMAL"
    heat = colorize(amap)
    over = overlay(image, amap)
    return (
        f"{score:.4f}  (threshold {threshold:.4f})",
        label,
        f"{latency_ms:.1f} ms",
        heat,
        over,
    )


def main() -> None:
    models = available_models()
    methods = [m for m, cats in models.items() if cats]
    if not methods:
        raise SystemExit("no fitted models found — run scripts/run_*.py first")

    with gr.Blocks(title="Industrial Anomaly Detection Demo") as app:
        gr.Markdown(
            "# Industrial Visual Anomaly Detection\n"
            "Learned from **defect-free images only** (MVTec AD). Pick a method and a "
            "fitted category model, upload an image, and inspect the score, "
            "classification, heatmap and overlay."
        )
        with gr.Row():
            method = gr.Dropdown(methods, value=methods[0], label="Method")
            category = gr.Dropdown(models[methods[0]], value=models[methods[0]][0], label="Category / model")
        image_in = gr.Image(label="Input image")
        with gr.Row():
            score_out = gr.Textbox(label="Anomaly score")
            class_out = gr.Textbox(label="Classification")
            latency_out = gr.Textbox(label="Latency")
        with gr.Row():
            heat_out = gr.Image(label="Anomaly heatmap")
            overlay_out = gr.Image(label="Overlay")

        method.change(lambda m: gr.Dropdown(choices=models[m], value=models[m][0]), method, category)
        image_in.change(predict, [method, category, image_in], [score_out, class_out, latency_out, heat_out, overlay_out])

    app.launch()


if __name__ == "__main__":
    main()
