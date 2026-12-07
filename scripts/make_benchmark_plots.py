"""Render benchmark plots from result.json files produced by the run_* scripts.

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

METRIC_PLOTS = [
    ("image_auroc", "Image AUROC"),
    ("pixel_auroc", "Pixel AUROC"),
    ("aupro", "AUPRO"),
]


def load(results_dir: Path, methods: list[str], categories: list[str]) -> dict:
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
    x = np.arange(len(args.categories))
    width = 0.8 / len(args.methods)
    colors = plt.cm.tab10(np.linspace(0, 0.3, len(args.methods)))

    fig, axes = plt.subplots(2, 3, figsize=(20, 10))
    for col, (key, title) in enumerate(METRIC_PLOTS):
        ax = axes[0][col]
        for i, m in enumerate(args.methods):
            vals = [data[(m, c)][key] if (m, c) in data else np.nan for c in args.categories]
            bars = ax.bar(x + i * width - 0.4 + width / 2, vals, width, label=m, color=colors[i])
            ax.bar_label(bars, fmt="%.2f", fontsize=7)
        ax.set_ylim(0, 1.05)
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(args.categories, rotation=20)
        if col == 0:
            ax.legend(fontsize=8)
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
