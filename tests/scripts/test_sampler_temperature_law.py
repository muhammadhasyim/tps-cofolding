"""Harmonic temperature law of Algorithm 18 and our kernels (scripts/sampler_temperature_law.py)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))

import sampler_temperature_law as law  # noqa: E402


@pytest.fixture(scope="module")
def of3() -> law.Schedule:
    return law.Schedule.af3(4e-4)


def test_noise_free_tail_lengths() -> None:
    assert law.Schedule.af3(4e-4).n_noise_free == 40
    assert law.Schedule.af3(1e-4).n_noise_free == 46


def test_shell_temperature_closed_form() -> None:
    # eta = 1: m = 1/g, so T_shell = lambda^2 exactly.
    assert law.shell_temperature(1.0, lam=1.0) == pytest.approx(1.0)
    # eta = 1.5, g = 1.8: m = 1/3, T = 2.24 * (1/9) / (8/9) = 0.28.
    assert law.shell_temperature(1.5, lam=1.0) == pytest.approx(0.28)


@pytest.mark.parametrize("rms", [0.01, 0.1, 1.0, 10.0])
def test_noise_scale_knob_multiplies_temperature_by_c_squared(of3: law.Schedule, rms: float) -> None:
    a = rms * rms
    base = law.alg18_variance(a, of3)
    for c in (1.1, 1.3):
        assert law.alg18_variance(a, of3, c=c) / base == pytest.approx(c * c, rel=1e-4)


def test_native_sampler_is_stiffness_dependent_cooling(of3: law.Schedule) -> None:
    t = {r: law.alg18_variance(r * r, of3) / (r * r) for r in (0.01, 1.0, 30.0)}
    assert t[0.01] < 0.005 < 0.15 < t[1.0] < 0.25 < 0.45 < t[30.0] < 0.5


def test_tilt_heats_soft_modes_more_than_stiff(of3: law.Schedule) -> None:
    ratio = {
        r: law.alg18_variance(r * r, of3, tilt=-0.1) / law.alg18_variance(r * r, of3)
        for r in (0.1, 10.0)
    }
    assert 1.0 < ratio[0.1] < ratio[10.0]


def test_stochastic_heun_samples_at_unit_temperature() -> None:
    b2 = law.Schedule.af3(1e-4)
    for rms in (0.1, 1.0, 10.0):
        assert law.stochastic_heun_variance(rms * rms, b2) / (rms * rms) == pytest.approx(1.0, abs=2e-3)


def test_monte_carlo_matches_recursion(of3: law.Schedule) -> None:
    for kw in ({}, {"c": 1.2}, {"tilt": -0.1}):
        a = 1.0
        rec = law.alg18_variance(a, of3, **kw)
        mc = law.alg18_monte_carlo(a, of3, n=200_000, seed=1, **kw)
        assert mc == pytest.approx(rec, rel=0.01)
    assert np.isfinite(law.rsde_euler_variance(1.0, of3))
