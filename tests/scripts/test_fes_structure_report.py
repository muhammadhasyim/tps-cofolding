"""Unit tests for FES structure helpers in scripts/fes_structure_report.py."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

_REPO = Path(__file__).resolve().parents[2]
_SCRIPT = _REPO / "scripts" / "fes_structure_report.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("fes_structure_report", _SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def mod():
    return _load_module()


def test_count_local_minima_two_wells(mod):
    fes = np.ones((21, 21), dtype=np.float64) * 10.0
    fes[5, 5] = 0.0
    fes[15, 15] = 1.0
    # raise a ridge between them
    fes[10, :] = 8.0
    n, minima = mod._count_local_minima(fes, max_fes_kbt=12.0)
    assert n >= 2
    assert minima[0][2] == pytest.approx(0.0)


def test_barrier_between_two_deepest(mod):
    fes = np.ones((21, 21), dtype=np.float64) * 10.0
    fes[5, 5] = 0.0
    fes[15, 15] = 0.5
    fes[10, 10] = 4.0
    # fill a soft path
    for i in range(5, 16):
        fes[i, i] = min(fes[i, i], 4.0 if i == 10 else 1.0)
    minima = [(5, 5, 0.0), (15, 15, 0.5)]
    barrier = mod._barrier_between_two_deepest(fes, minima)
    assert barrier is not None
    assert barrier == pytest.approx(4.0, abs=0.5)


def test_count_local_minima_empty(mod):
    fes = np.full((5, 5), 20.0)
    n, minima = mod._count_local_minima(fes, max_fes_kbt=12.0)
    assert n == 0
    assert minima == []
