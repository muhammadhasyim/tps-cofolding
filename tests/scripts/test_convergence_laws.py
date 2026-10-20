"""The coverage, error and two-term laws of scripts/progress_report/convergence_laws.py on synthetic samplers."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from scripts.progress_report import convergence_laws as cl


def test_coverage_law_matches_gumbel_quadrature():
    rng = np.random.default_rng(0)
    f = rng.gamma(2.0, 3.0, size=500)
    n = np.array([10.0, 100.0, 1e3, 1e4, 1e5])
    assert np.allclose(cl.coverage_law(f, n), cl.coverage_law_gumbel(f, n), atol=2e-3)


def test_coverage_law_matches_poisson_sampling():
    rng = np.random.default_rng(1)
    f = rng.gamma(2.0, 2.5, size=300)
    p = np.exp(-f) / np.exp(-f).sum()
    for n in (50, 500, 5000):
        seen = []
        for _ in range(400):
            counts = rng.poisson(n * p)
            seen.append(np.mean(counts > 0))
        se = np.std(seen) / np.sqrt(len(seen))
        assert abs(np.mean(seen) - float(cl.coverage_law(f, n))) < 4 * se + 1e-3


def test_exponential_density_of_states_gives_a_power_law():
    alpha = 0.3
    bins = np.arange(1, 200001, dtype=float)
    f = np.log(bins / bins.size) / alpha  # nu(f) = exp(alpha (f - f_max)) over the support
    n = np.geomspace(1e2, 1e6, 9)
    expo = cl.effective_exponent(n, cl.coverage_law(f, n))
    assert np.allclose(expo[2:-2], alpha, atol=0.03)


def test_harmonic_basin_gives_logarithmic_growth():
    x, y = np.meshgrid(np.linspace(-6, 6, 241), np.linspace(-6, 6, 241))
    f = 0.5 * (x ** 2 + y ** 2)
    # the normalized minimum is ln(sum exp(-f)) ~ 7.8, so growth starts near n ~ 3e3
    n = np.geomspace(1e4, 1e7, 7)
    c = cl.coverage_law(f, n)
    # equal increments per decade, and a falling local exponent
    steps = np.diff(c)
    assert np.allclose(steps, steps.mean(), rtol=0.15)
    expo = cl.effective_exponent(n, c)
    assert np.all(np.diff(expo) < 0)


def _error_metric(counts_cell, counts_ref, sigma, min_ref):
    """The free-energy error of convergence_agnostic on a toy grid (no cap: every resolved bin visited)."""
    ref = gaussian_filter(counts_ref, sigma, mode="constant")
    cell = gaussian_filter(counts_cell, sigma, mode="constant")
    omega = ref >= min_ref
    dev = -np.log(cell[omega] / cell.sum()) + np.log(ref[omega] / ref.sum())
    dev = dev - dev.mean()
    return float(np.mean(dev ** 2))


def test_error_law_matches_independent_sampling():
    rng = np.random.default_rng(2)
    x, y = np.meshgrid(np.linspace(-3, 3, 40), np.linspace(-3, 3, 40))
    p = np.exp(-0.5 * (x ** 2 + y ** 2) - 0.3 * x)
    p /= p.sum()
    n_ref, sigma, min_ref = 40000, 1.5, 20.0
    counts_ref = rng.multinomial(n_ref, p.ravel()).reshape(p.shape).astype(float)
    v = cl.smoothed_log_variance(counts_ref, sigma)
    omega = gaussian_filter(counts_ref, sigma, mode="constant") >= min_ref
    v_mean = float(np.mean(v[omega]))
    for n in (5000, 40000):
        e2 = [_error_metric(rng.multinomial(n, p.ravel()).reshape(p.shape).astype(float), counts_ref, sigma, min_ref)
              for _ in range(60)]
        predicted = float(cl.error_law(v_mean, n_ref, n)) ** 2
        # the cell's variance term is exact in expectation; the reference's own term is one draw of its
        # error, so compare against the cell term plus the realized reference deviation within 25%
        assert np.mean(e2) == pytest.approx(predicted, rel=0.25)


def test_two_term_fit_recovers_constants():
    n = np.geomspace(10, 1e5, 30)
    eps = np.sqrt(400.0 / n ** 2 + 3.0 / n + 1e-4)
    fit = cl.fit_two_term(n, eps)
    assert fit.a1 == pytest.approx(400.0, rel=1e-3)
    assert fit.a2 == pytest.approx(3.0, rel=1e-3)
    assert fit.floor == pytest.approx(1e-4, rel=1e-2)


def test_two_term_fit_on_an_ar1_chain():
    rng = np.random.default_rng(3)
    phi, n_steps, n_rep = 0.8, 20000, 200
    x = np.empty((n_rep, n_steps))
    x[:, 0] = 5.0  # far from stationarity: the transient term
    noise = rng.normal(size=(n_rep, n_steps)) * np.sqrt(1 - phi ** 2)
    for t in range(1, n_steps):
        x[:, t] = phi * x[:, t - 1] + noise[:, t]
    n = np.unique(np.geomspace(20, n_steps, 25).astype(int))
    mse = np.array([np.mean(x[:, :m].mean(axis=1) ** 2) for m in n])
    fit = cl.fit_two_term(n, np.sqrt(mse), floor=0.0)
    # asymptotic variance of the time average of a unit-variance AR(1): (1 + phi) / (1 - phi)
    assert fit.a2 == pytest.approx((1 + phi) / (1 - phi), rel=0.2)
    assert fit.a1 > 0


def test_biased_limits_cover_faster_than_independent_sampling():
    rng = np.random.default_rng(4)
    f = rng.gamma(3.0, 3.0, size=400)
    n = np.geomspace(10, 1e4, 5)
    iid = cl.coverage_law(f, n)
    biased = cl.biased_coverage_limits(f, n, biasfactor=10.0, barrier_kbt=16.0)
    assert np.all(biased >= iid - 1e-12)
