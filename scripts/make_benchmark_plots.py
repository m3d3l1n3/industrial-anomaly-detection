"""Render benchmark plots from result.json files produced by the run_* scripts.

Six panels: three quality metrics (image AUROC, pixel AUROC, AUPRO) on top;
latency, fit time and image AP on the bottom. One grouped bar per category, one
color per method — the figure for the "Results" presentation slide.

Usage: python scripts/make_benchmark_plots.py --methods autoencoder padim patchcore
       --categories grid bottle transistor [more...] [--out outputs/benchmark/summary.png]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Which metrics get a panel, in display order.
METRIC_PLOTS = [
    ("image_auroc", "Image AUROC"),
    ("pixel_auroc", "Pixel AUROC"),
    ("aupro", "AUPRO"),
]


def load(results_dir: Path, methods: list[str], categories: list[str]) -> dict:
    """Read every available result.json into a (method, category) -> dict lookup."""
    data: dict = {}
    for m in methods:
        for c in categories:
            p = results_dir / m / c / "result.json"
            if p.exists():
                data[(m, c)] = json.loads(p.read_text())
    return data


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", type=Path, default=Path("outputs"))
    ap.add_argument("--methods", nargs="+", default=["autoencoder", "padim", "patchcore"])
    ap.add_argument("--categories", nargs="+", required=True)
    ap.add_argument("--out", type=Path, default=Path("outputs/benchmark/summary.png"))
    args = ap.parse_args()

    data = load(args.results_dir, args.methods, args.categories)
    # Bar layout: categories along the x axis; each method's bar is a slice of the
    # slot width so groups sit side by side without overlapping.
    x = np.arange(len(args.categories))
    width = 0.8 / len(args.methods)
    colors = plt.cm.tab10(np.linspace(0, 0.3, len(args.methods)))

    fig, axes = plt.subplots(2, 3, figsize=(20, 10))
    # Top row: the three quality metrics.
    for col, (key, title) in enumerate(METRIC_PLOTS):
        ax = axes[0][col]
        for i, m in enumerate(args.methods):
            # NaN for missing runs -> matplotlib draws a gap, the table shows "—".
            vals = [data[(m, c)][key] if (m, c) in data else np.nan for c in args.categories]
            bars = ax.bar(x + i * width - 0.4 + width / 2, vals, width, label=m, color=colors[i])
            ax.bar_label(bars, fmt="%.2f", fontsize=7)
        ax.set_ylim(0, 1.05)
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(args.categories, rotation=20)
        if col == 0:
            ax.legend(fontsize=8)
    # Bottom row: cost metrics + image AP.
    for col, (key, title) in enumerate([("latency_ms_mean", "Latency (ms/img)"), ("fit_time_s", "Fit time (s)"), ("image_ap", "Image AP")]):
        ax = axes[1][col]
        for i, m in enumerate(args.methods):
            vals = [data[(m, c)][key] if (m, c) in data else np.nan for c in args.categories]
            bars = ax.bar(x + i * width - 0.4 + width / 2, vals, width, label=m, color=colors[i])
            ax.bar_label(bars, fmt="%.1f", fontsize=7)
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(args.categories, rotation=20)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=130)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
