"""Shared pytest fixtures: a tiny synthetic MVTec-layout dataset (generated once per
test session).

The synthetic fixture lets the whole test suite run without the real 5 GB MVTec AD
archive — fast, deterministic, and it exercises the exact same code paths
(find_samples -> MVTecDataset -> detectors).
"""

import sys
from pathlib import Path

import pytest

# Make both the repo root (for the scripts package) and src/ (for anomalab)
# importable when pytest collects tests from any directory.
_REPO_ROOT = Path(__file__).resolve().parent.parent
for p in (str(_REPO_ROOT), str(_REPO_ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from scripts.make_synthetic_mvtec import main as make_synthetic  # noqa: E402


@pytest.fixture(scope="session")
def synthetic_root(tmp_path_factory) -> Path:
    """Generate the synthetic dataset once per test session into a temp folder.

    `tmp_path_factory` gives a session-scoped temporary directory that pytest cleans
    up automatically. We shrink the default sizes (--n-train 10 --n-test 8) so the
    fixture stays instant.
    """
    root = tmp_path_factory.mktemp("mvtec_synth")
    import argparse

    # make_synthetic parses sys.argv, so we temporarily swap in our desired args.
    argv = sys.argv
    try:
        sys.argv = ["make_synthetic", str(root), "--n-train", "10", "--n-test", "8"]
        make_synthetic()
    finally:
        sys.argv = argv
    return root
