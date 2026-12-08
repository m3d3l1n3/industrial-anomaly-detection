"""Aggregate per-category result.json files into a comparison table.

Reads the files written by the run_* scripts and prints a GitHub-flavored markdown
table (paste it straight into docs). Missing runs show as "—".

Usage: python scripts/compare_results.py --methods autoencoder padim --categories grid bottle transistor
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

# (json key, column header, format) — single place to edit when adding metrics.
COLUMNS = [
    ("image_auroc", "img AUROC", "{:.3f}"),
    ("image_ap", "img AP", "{:.3f}"),
    ("pixel_auroc", "px AUROC", "{:.3f}"),
    ("pixel_ap", "px AP", "{:.3f}"),
    ("aupro", "AUPRO", "{:.3f}"),
    ("latency_ms_mean", "lat ms", "{:.1f}"),
    ("fit_time_s", "fit s", "{:.0f}"),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", type=Path, default=Path("outputs"))
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--categories", nargs="+", required=True)
    args = ap.parse_args()

    header = "| method | category | " + " | ".join(label for _, label, _ in COLUMNS) + " |"
    sep = "|---|---|" + "---|" * len(COLUMNS)
    print(header)
    print(sep)
    for method in args.methods:
        for cat in args.categories:
            path = args.results_dir / method / cat / "result.json"
            if not path.exists():
                print(f"| {method} | {cat} | " + " | ".join("—" for _ in COLUMNS) + " |")
                continue
            r = json.loads(path.read_text())
            cells = [fmt.format(r[key]) for key, _, fmt in COLUMNS]
            print(f"| {method} | {cat} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
