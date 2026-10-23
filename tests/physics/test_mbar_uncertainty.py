"""Asymptotic MBAR uncertainties (Shirts & Chodera 2008, Appendix D).

pymbar is not installed in the project environment, so the covariance is
checked four independent ways:

* against a literal transcription of pymbar's ``svd-ew`` / ``svd`` code on an
  explicit weight matrix (brute force: every zero-count state as a full
  column);
* against closed forms: the BAR asymptotic variance of two shifted unit
  Gaussians (by quadrature), Zwanzig's delta-method variance when only one
  state is sampled, and the delta-method variance of a self-normalised
  importance-sampling (SNIS) histogram / mean for a single biased state;
* against the spread of estimates over independent synthetic data sets;
* for the binned profile, against solving every bin at once.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy import integrate

from tps_cofolding.physics.mbar import (
    mbar_asymptotic_covariance,
    mbar_binned_free_energies,
    mbar_binned_free_energies_from_weights,
    mbar_covariance_from_gram,
    mbar_expectation,
    mbar_expectation_from_weights,
    mbar_free_energy_covariance,
    mbar_free_energy_uncertainties,
    mbar_log_weights,
    mbar_weight_matrix,
    solve_mbar_free_energies,
)


def _gaussian_states(mus, n_per, *, seed):
    """Unit-variance harmonic states ``u_k = (x - mu_k)^2 / 2``; equal partition functions."""
    rng = np.random.default_rng(seed)
    x = np.concatenate([rng.normal(mu, 1.0, size=int(n)) for mu, n in zip(mus, n_per)])
    u = np.stack([0.5 * (x - mu) ** 2 for mu in mus])
    return u, np.asarray(n_per, dtype=float), x


def _pymbar_pseudoinverse(a, tol=1.0e-10):
    """pymbar 3 ``MBAR._pseudoinverse``: sum of rank-one terms above a relative cutoff."""
    u, s, vt = np.linalg.svd(a)
    out = np.zeros_like(a)
    for k in range(a.shape[0]):
        if abs(s[k]) > tol * abs(s[0]):
            out += (1.0 / s[k]) * np.outer(u[:, k], vt[k, :]).T
    return out


def _pymbar_svd_ew(w, n_k):
    """pymbar 3 ``_computeAsymptoticCovarianceMatrix(method='svd-ew')``, transcribed."""
    k = w.shape[1]
    ndiag = np.diag(n_k)
    s2, v = np.linalg.eigh(w.T @ w)
    s2[s2 < 0.0] = 0.0
    sigma = np.diag(np.sqrt(s2))
    return v @ sigma @ _pymbar_pseudoinverse(np.eye(k) - sigma @ v.T @ ndiag @ v @ sigma) @ sigma @ v.T


def _bins(x, edges):
    b = np.searchsorted(edges, x, side="right") - 1
    b[(x < edges[0]) | (x >= edges[-1])] = -1
    return b


# --- the covariance itself ---------------------------------------------------


def test_weight_matrix_columns_are_normalised_including_unsampled_states() -> None:
    u, n, _ = _gaussian_states((0.0, 1.0, 2.5), (500, 400, 0), seed=1)
    sol = solve_mbar_free_energies(u, n, backend="numpy")
    w = mbar_weight_matrix(u, n, sol.free_energies)
    assert w.shape == (900, 3)
    np.testing.assert_allclose(w.sum(axis=0), 1.0, atol=1e-9)
    np.testing.assert_allclose(w @ n, 1.0, atol=1e-9)  # each sample: sum_k N_k W_nk = 1


def test_matches_transcribed_pymbar_and_the_svd_form() -> None:
    u, n, _ = _gaussian_states((0.0, 0.8, 1.7, 3.0), (300, 250, 0, 400), seed=2)
    sol = solve_mbar_free_energies(u, n, backend="numpy")
    w = mbar_weight_matrix(u, n, sol.free_energies)
    ref = _pymbar_svd_ew(w, n)
    np.testing.assert_allclose(mbar_asymptotic_covariance(w, n, method="svd-ew"), ref, atol=1e-12)
    np.testing.assert_allclose(mbar_asymptotic_covariance(w, n, method="svd"), ref, atol=1e-12)
    np.testing.assert_allclose(mbar_free_energy_covariance(u, n, sol.free_energies), ref, atol=1e-12)
    np.testing.assert_allclose(mbar_covariance_from_gram(w.T @ w, n), ref, atol=1e-12)
    d = mbar_free_energy_uncertainties(u, n, sol.free_energies)
    diag = np.diagonal(ref)
    np.testing.assert_allclose(d, np.sqrt(np.clip(diag[:, None] + diag[None, :] - 2 * ref, 0, None)), atol=1e-12)
    assert np.allclose(np.diagonal(d), 0.0)


def test_bar_variance_matches_quadrature_for_shifted_gaussians() -> None:
    """Two sampled states: the asymptotic BAR variance (Shirts et al. 2003, Eq. 6)."""
    shift, n_total = 1.5, 200_000
    u, n, _ = _gaussian_states((0.0, shift), (n_total // 2, n_total // 2), seed=3)
    sol = solve_mbar_free_energies(u, n, backend="numpy")
    se = mbar_free_energy_uncertainties(u, n, sol.free_energies)[0, 1]
    n0 = n1 = 0.5
    p0 = lambda y: np.exp(-0.5 * y * y) / np.sqrt(2.0 * np.pi)  # noqa: E731
    p1 = lambda y: np.exp(-0.5 * (y - shift) ** 2) / np.sqrt(2.0 * np.pi)  # noqa: E731
    overlap, _ = integrate.quad(lambda y: p0(y) * p1(y) / (n0 * p0(y) + n1 * p1(y)), -30, 30)
    analytic = np.sqrt((1.0 / (n0 * n1 * overlap) - 1.0 / n0 - 1.0 / n1) / n_total)
    assert se == pytest.approx(analytic, rel=0.02)


def test_one_sampled_state_reduces_to_zwanzig_delta_method() -> None:
    """``f_1 - f_0 = -log <e^{-du}>_0``: var = Var(e^{-du}) / (N <e^{-du}>^2) = (e^{d^2} - 1) / N."""
    shift, n0 = 0.8, 100_000
    u, n, _ = _gaussian_states((0.0, shift), (n0, 0), seed=4)
    sol = solve_mbar_free_energies(u, n, backend="numpy")
    se = mbar_free_energy_uncertainties(u, n, sol.free_energies)[0, 1]
    r = np.exp(-(u[1] - u[0]))
    sample_delta = np.sqrt((np.mean(r * r) / np.mean(r) ** 2 - 1.0) / n0)
    assert se == pytest.approx(sample_delta, rel=1e-8)
    assert se == pytest.approx(np.sqrt((np.exp(shift**2) - 1.0) / n0), rel=0.05)


def test_free_energy_error_matches_spread_over_independent_data_sets() -> None:
    mus, n_per = (0.0, 1.0, 2.0), (400, 300, 400)
    estimates, predicted = [], []
    for rep in range(150):
        u, n, _ = _gaussian_states(mus, n_per, seed=100 + rep)
        sol = solve_mbar_free_energies(u, n, backend="numpy")
        estimates.append(sol.free_energies[2] - sol.free_energies[0])
        predicted.append(mbar_free_energy_uncertainties(u, n, sol.free_energies)[0, 2])
    assert np.std(estimates, ddof=1) == pytest.approx(np.mean(predicted), rel=0.15)
    assert abs(np.mean(estimates)) < 3 * np.mean(predicted) / np.sqrt(len(estimates)) + 0.01


def test_statistical_inefficiency_scales_the_variance() -> None:
    u, n, _ = _gaussian_states((0.0, 1.0), (300, 300), seed=5)
    sol = solve_mbar_free_energies(u, n, backend="numpy")
    base = mbar_free_energy_uncertainties(u, n, sol.free_energies)
    np.testing.assert_allclose(
        mbar_free_energy_uncertainties(u, n, sol.free_energies, statistical_inefficiency=4.0), 2.0 * base,
    )


# --- expectations -----------------------------------------------------------


def test_single_state_expectation_matches_snis_delta_method() -> None:
    rng = np.random.default_rng(6)
    x = rng.normal(0.0, 1.0, 4000)
    bias = 0.6 * x**2 - 0.3 * x  # sampled under p0 e^{-bias}; target is the unbiased p0
    u = bias[None, :]
    n = np.array([x.size], dtype=float)
    sol = solve_mbar_free_energies(u, n)
    a = np.sin(x) + 0.2 * x**3
    mean, se = mbar_expectation(u, n, sol.free_energies, a)
    w = np.exp(bias - bias.max())
    w /= w.sum()
    assert mean == pytest.approx(float(w @ a), rel=1e-12)
    assert se == pytest.approx(float(np.sqrt(np.sum(w**2 * (a - w @ a) ** 2))), rel=1e-8)


def test_expectation_error_matches_spread_over_independent_data_sets() -> None:
    """<x^2> in state 0 from samples of states 0 and 1: analytic value 1."""
    means, predicted = [], []
    for rep in range(150):
        u, n, x = _gaussian_states((0.0, 1.2), (300, 300), seed=400 + rep)
        sol = solve_mbar_free_energies(u, n, backend="numpy")
        mean, se = mbar_expectation(u, n, sol.free_energies, x**2, u_target_n=u[0])
        means.append(mean)
        predicted.append(se)
    assert np.mean(means) == pytest.approx(1.0, abs=0.02)
    assert np.std(means, ddof=1) == pytest.approx(np.mean(predicted), rel=0.15)


def test_expectation_from_weights_is_shift_invariant() -> None:
    u, n, x = _gaussian_states((0.0, 1.0), (200, 200), seed=7)
    sol = solve_mbar_free_energies(u, n, backend="numpy")
    w_mat = mbar_weight_matrix(u, n, sol.free_energies)
    w = np.exp(mbar_log_weights(u, n, sol.free_energies, u[0], backend="numpy"))
    m1, s1 = mbar_expectation_from_weights(w_mat, n, w, x)
    m2, s2 = mbar_expectation_from_weights(w_mat, n, w, x + 50.0)
    assert m2 - m1 == pytest.approx(50.0, abs=1e-9)
    assert s2 == pytest.approx(s1, rel=1e-6)


# --- binned free energies ---------------------------------------------------


def test_single_state_profile_matches_snis_delta_method() -> None:
    rng = np.random.default_rng(8)
    x = rng.normal(0.0, 1.0, 5000)
    bias = 0.7 * x**2
    u = bias[None, :]
    n = np.array([x.size], dtype=float)
    sol = solve_mbar_free_energies(u, n)
    edges = np.linspace(-3.0, 3.0, 13)
    b = _bins(x, edges)
    res = mbar_binned_free_energies(u, n, sol.free_energies, b, 12)
    w = np.exp(bias - bias.max())
    w /= w.sum()
    for j in np.flatnonzero(res.counts):
        ind = (b == j).astype(float)
        p = float(w @ ind)
        assert res.p[j] == pytest.approx(p, rel=1e-12)
        assert res.f[j] == pytest.approx(-np.log(p), rel=1e-12)
        assert res.f_se[j] == pytest.approx(np.sqrt(np.sum(w**2 * (ind - p) ** 2)) / p, rel=1e-8)


def test_bin_by_bin_equals_all_bins_at_once() -> None:
    """The batched per-bin solve equals pymbar's construction with every bin a column."""
    u, n, x = _gaussian_states((0.0, 1.0, 2.0), (800, 0, 700), seed=9)
    sol = solve_mbar_free_energies(u, n, backend="numpy")
    w_mat = mbar_weight_matrix(u, n, sol.free_energies)
    w = np.exp(mbar_log_weights(u, n, sol.free_energies, u[0], backend="numpy"))
    w /= w.sum()
    edges = np.linspace(-2.0, 4.0, 10)
    b = _bins(x, edges)
    res = mbar_binned_free_energies_from_weights(w_mat, n, w, b, 9)
    cols = [w_mat, w[:, None]]
    occupied = np.flatnonzero(res.counts)
    for j in occupied:
        ind = (b == j).astype(float)
        cols.append((w * ind / (w @ ind))[:, None])
    aug = np.hstack(cols)
    theta = _pymbar_svd_ew(aug, np.concatenate([n, np.zeros(1 + occupied.size)]))
    t = 3
    col = {j: 4 + i for i, j in enumerate(occupied)}
    r = col[res.reference]
    for j in occupied:
        c = col[j]
        assert res.f_se[j] == pytest.approx(np.sqrt(theta[c, c] + theta[t, t] - 2 * theta[c, t]), rel=1e-7)
        rel = max(theta[c, c] + theta[r, r] - 2 * theta[c, r], 0.0)
        assert res.f_rel_se[j] == pytest.approx(np.sqrt(rel), rel=1e-6, abs=1e-12)
    assert res.f_rel_se[res.reference] == 0.0
    assert res.f_rel[res.reference] == 0.0


def test_profile_error_matches_spread_over_independent_data_sets() -> None:
    edges = np.linspace(-2.0, 3.0, 11)
    f_rel, se_rel = [], []
    for rep in range(150):
        u, n, x = _gaussian_states((0.0, 1.0), (500, 500), seed=700 + rep)
        sol = solve_mbar_free_energies(u, n, backend="numpy")
        res = mbar_binned_free_energies(
            u, n, sol.free_energies, _bins(x, edges), 10, u_target_n=u[0], reference=5,
        )
        f_rel.append(res.f_rel)
        se_rel.append(res.f_rel_se)
    f_rel, se_rel = np.array(f_rel), np.array(se_rel)
    for j in (1, 3, 7, 8):
        assert np.std(f_rel[:, j], ddof=1) == pytest.approx(np.mean(se_rel[:, j]), rel=0.2)
    # and the profile itself is unbiased against the analytic one, -(c_j^2 - c_5^2) / 2 + log mass ratio
    centres = 0.5 * (edges[1:] + edges[:-1])
    from scipy.stats import norm

    mass = norm.cdf(edges[1:]) - norm.cdf(edges[:-1])
    exact = -np.log(mass / mass[5])
    np.testing.assert_allclose(f_rel.mean(axis=0)[[1, 3, 7]], exact[[1, 3, 7]], atol=0.05)
    assert centres.shape == (10,)


def test_samples_outside_every_bin_still_normalise() -> None:
    u, n, x = _gaussian_states((0.0,), (2000,), seed=10)
    sol = solve_mbar_free_energies(u, n)
    edges = np.linspace(-1.0, 1.0, 5)
    res = mbar_binned_free_energies(u, n, sol.free_energies, _bins(x, edges), 4, u_target_n=u[0])
    inside = float(np.mean((x >= -1.0) & (x < 1.0)))
    assert res.p.sum() == pytest.approx(inside, rel=1e-12)
    assert np.all(np.isfinite(res.f_se))


def test_reference_none_leaves_relative_profile_empty() -> None:
    u, n, x = _gaussian_states((0.0,), (500,), seed=11)
    sol = solve_mbar_free_energies(u, n)
    res = mbar_binned_free_energies(u, n, sol.free_energies, _bins(x, np.linspace(-1, 1, 3)), 2,
                                    u_target_n=u[0], reference=None)
    assert res.reference == -1
    assert np.all(np.isnan(res.f_rel)) and np.all(np.isnan(res.f_rel_se))
    assert np.all(np.isfinite(res.f_se))


# --- the i.i.d. identity ----------------------------------------------------


def test_iid_single_state_mbar_is_uniform_snis() -> None:
    """One unbiased state: MBAR weights are uniform, i.e. SNIS with zero bias."""
    rng = np.random.default_rng(12)
    x = rng.normal(size=1000)
    u = np.zeros((1, x.size))
    n = np.array([x.size], dtype=float)
    sol = solve_mbar_free_energies(u, n)
    lw = mbar_log_weights(u, n, sol.free_energies, backend="numpy")
    np.testing.assert_allclose(np.exp(lw), 1.0 / x.size, rtol=1e-12)
    mean, se = mbar_expectation(u, n, sol.free_energies, x)
    assert mean == pytest.approx(x.mean(), rel=1e-12)
    assert se == pytest.approx(x.std(ddof=0) / np.sqrt(x.size), rel=1e-8)
