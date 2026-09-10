"""Pose-support probe: summarize unbiased ligand RMSD without a GPU rollout."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

_REPO = Path(__file__).resolve().parents[1]
_SCRIPT = _REPO / "scripts" / "probe_boltz_pose_support.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("probe_boltz_pose_support", _SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def mod():
    return _load_module()


def test_summarize_pose_support_reports_min_and_sub2a_fraction(mod):
    rmsd_a = np.array([0.8, 1.5, 4.2, 5.6, 6.1], dtype=np.float64)
    pocket_a = np.array([0.7, 0.9, 1.2, 1.4, 1.8], dtype=np.float64)
    summary = mod.summarize_pose_support(rmsd_a, pocket_a)
    assert summary["n"] == 5
    assert summary["min_rmsd_a"] == pytest.approx(0.8)
    assert summary["median_rmsd_a"] == pytest.approx(4.2)
    assert summary["frac_under_2a"] == pytest.approx(0.4)
    assert summary["recommendation"] == "proceed"


def test_summarize_pose_support_redirects_when_tail_is_4_to_8a(mod):
    rmsd_a = np.array([4.1, 5.0, 5.5, 6.2, 7.8], dtype=np.float64)
    pocket_a = np.ones(5, dtype=np.float64)
    summary = mod.summarize_pose_support(rmsd_a, pocket_a)
    assert summary["min_rmsd_a"] == pytest.approx(4.1)
    assert summary["frac_under_2a"] == pytest.approx(0.0)
    assert summary["recommendation"] == "redirect"
