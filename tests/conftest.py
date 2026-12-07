"""Shared fixtures: a tiny synthetic MVTec-layout dataset (generated once per session)."""

import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent
for p in (str(_REPO_ROOT), str(_REPO_ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from scripts.make_synthetic_mvtec import main as make_synthetic  # noqa: E402


@pytest.fixture(scope="session")
def synthetic_root(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("mvtec_synth")
    import argparse

    argv = sys.argv
    try:
        sys.argv = ["make_synthetic", str(root), "--n-train", "10", "--n-test", "8"]
        make_synthetic()
    finally:
        sys.argv = argv
    return root
