"""Fixtures for colab/job.py. Run from the project root: .venv/bin/python -m pytest colab/tests"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest

COLAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(COLAB), str(COLAB.parent)]  # `import job`; `import pipeline` for the Mac side

from support import make_bundle, tiny_llama  # noqa: E402


@pytest.fixture(scope="session")
def tiny_weights(tmp_path_factory) -> Path:
    """WEIGHTS_DIR with tiny models for vintages 2013 and 2024."""
    root = tmp_path_factory.mktemp("weights")
    for seed, vintage in ((0, 2013), (1, 2024)):
        tiny_llama(root / f"datedgpt-{vintage}-instruct", seed)
    return root


@pytest.fixture(scope="session")
def bundle(tmp_path_factory, tiny_weights) -> tuple[Path, str]:
    return make_bundle(tmp_path_factory.mktemp("bundle"), tiny_weights)


@pytest.fixture
def env(tmp_path, bundle, tiny_weights) -> dict:
    """Settings for a TARGET=local run on the CPU, with its own Drive folder and VM disk."""
    folder, bundle_id = bundle
    drive = tmp_path / "drive"
    shutil.copytree(folder, drive / "bundles" / bundle_id)
    return {"TARGET": "local", "BUNDLE_ID": bundle_id, "DTYPE": "fp32", "DEVICE": "cpu",
            "DRIVE_ROOT": str(drive), "STATE_DIR": str(tmp_path / "vm"), "WEIGHTS_DIR": str(tiny_weights),
            "BATCH_TOKENS": "256", "MIN_FREE_GB": "0", "DRAIN_MIN": "0.1"}
