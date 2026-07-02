"""Workstream D bugfix tests for distribution_metrics.py."""

from __future__ import annotations

import numpy as np
import pytest

from tps_cofolding.evaluation.distribution_metrics import (
    _bures,
    torsion_js_distance,
    wasserstein_2_per_atom,
)


def test_bures_linalg_error_returns_nan(monkeypatch: pytest.MonkeyPatch) -> None:
    a = np.eye(3)
    b = np.eye(3)

    def _raise(*args, **kwargs):
        raise np.linalg.LinAlgError("singular")

    monkeypatch.setattr(np.linalg, "eigh", _raise)

    assert np.isnan(_bures(a, b))


def test_bures_linalg_error_does_not_return_trace_sum(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    a = 2.0 * np.eye(3)
    b = 3.0 * np.eye(3)

    def _raise(*args, **kwargs):
        raise np.linalg.LinAlgError("singular")

    monkeypatch.setattr(np.linalg, "eigh", _raise)

    fallback = float(np.trace(a) + np.trace(b))
    result = _bures(a, b)
    assert np.isnan(result)
    assert result != pytest.approx(fallback)


def test_torsion_js_distance_empty_returns_nan() -> None:
    assert np.isnan(torsion_js_distance(np.array([]), np.array([10.0, 20.0])))
    assert np.isnan(torsion_js_distance(np.array([10.0]), np.array([])))
    assert np.isnan(torsion_js_distance(np.array([]), np.array([])))


def test_torsion_js_distance_nonempty_still_finite() -> None:
    angles = np.linspace(-90.0, 90.0, 100)
    result = torsion_js_distance(angles, angles + 5.0)
    assert np.isfinite(result)
    assert 0.0 <= result <= 1.0


def test_wasserstein_2_per_atom_propagates_bures_nan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    coords_p = np.random.default_rng(0).normal(size=(5, 2, 3))
    coords_q = np.random.default_rng(1).normal(size=(5, 2, 3))

    def _nan_bures(a, b):
        return float("nan")

    monkeypatch.setattr(
        "tps_cofolding.evaluation.distribution_metrics._bures",
        _nan_bures,
    )
    out = wasserstein_2_per_atom(coords_p, coords_q)
    assert np.all(np.isnan(out["bures"]))
