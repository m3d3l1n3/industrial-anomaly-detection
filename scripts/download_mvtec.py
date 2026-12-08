"""Prepare MVTec AD from its official archive.

The archive is NOT freely fetchable by script: mvtec.com requires filling a form
(name + email) at https://www.mvtec.com/research-teaching/datasets/mvtec-ad and
using the download link they provide (CC BY-NC-SA 4.0 license).

This script verifies and extracts an archive you obtained that way:

    python scripts/download_mvtec.py path/to/mvtec_anomaly_detection.tar.xz

It extracts to data/mvtec_ad/ and sanity-checks the expected directory layout.
"""

from __future__ import annotations

import argparse
import sys
import tarfile
from pathlib import Path

# MVTec AD ships 15 categories; anything else means a wrong/corrupt archive.
EXPECTED_CATEGORIES = 15
# Minimal folders every category must contain for our loader to work.
REQUIRED_SUBDIRS = ("train/good", "test")


def check_layout(root: Path) -> list[str]:
    """Verify the extracted tree looks like MVTec AD; return the category names."""
    categories = sorted(p.name for p in root.iterdir() if p.is_dir())
    if len(categories) != EXPECTED_CATEGORIES:
        print(f"warning: expected {EXPECTED_CATEGORIES} categories, found {len(categories)}")
    # Spot-check the first few categories instead of walking everything.
    for cat in categories[:3]:
        for sub in REQUIRED_SUBDIRS:
            if not (root / cat / sub).is_dir():
                raise RuntimeError(f"unexpected layout: missing {root / cat / sub}")
    return categories


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("archive", type=Path)
    ap.add_argument("--dest", type=Path, default=Path("data/mvtec_ad"))
    args = ap.parse_args()

    if not args.archive.exists():
        sys.exit(f"archive not found: {args.archive}")

    args.dest.mkdir(parents=True, exist_ok=True)
    print(f"extracting {args.archive} -> {args.dest} (this takes a few minutes)...")
    # filter="data" (Python 3.12+ tar safety): strips absolute paths and ".." entries
    # from member names so a malicious archive can't write outside the destination.
    with tarfile.open(args.archive, "r:xz") as tar:
        tar.extractall(args.dest, filter="data")

    # The archive usually contains a single top-level folder; normalize so that
    # <dest>/<category> is the layout our dataset module expects.
    children = [p for p in args.dest.iterdir() if p.is_dir()]
    if len(children) == 1 and (children[0] / "bottle").is_dir():
        print(f"normalizing top-level folder: {children[0].name}")
        for p in children[0].iterdir():
            p.rename(args.dest / p.name)
        children[0].rmdir()

    categories = check_layout(args.dest)
    print(f"OK: {len(categories)} categories -> {args.dest}")
    print("first categories:", ", ".join(categories[:5]))


if __name__ == "__main__":
    main()
