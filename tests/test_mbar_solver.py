"""Multi-state Bennett acceptance ratio solver.

The properties exercised here are the ones the TPS estimator leans on:

* invariance to a per-sample offset of the reduced potentials, which is what
  lets the pooled estimator drop the common ``-log P_0(Omega)`` and work with
  ``u~_i = log W_i + beta V_i`` alone;
* exact reduction to Zwanzig exponential averaging when only one state is
  sampled, which pins the normalisation convention;
* recovery of a known analytic free-energy difference.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.special import logsumexp

from tps_cofolding.physics.mbar import (
    mbar_log_weights,
    mbar_overlap_matrix,
    solve_mbar_free_energies,
)


def _gaussian_states(
    mus: tuple[float, ...],
    sigmas: tuple[float, ...],
    n_per_state: int,
    *,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Harmonic states ``u_k(x) = (x - mu_k)^2 / 2 sigma_k^2``.

    Their reduced free energies are analytic: ``exp(-f_k) = sigma_k sqrt(2 pi)``,
    so ``f_j - f_k = -log(sigma_j / sigma_k)`` regardless of the means.
    """
    rng = np.random.default_rng(seed)
    x_n = np.concatenate(
        [rng.normal(mu, sigma, size=n_per_state) for mu, sigma in zip(mus, sigmas)],
    )
    u_kn = np.stack(
        [((x_n - mu) ** 2) / (2.0 * sigma**2) for mu, sigma in zip(mus, sigmas)],
    )
    n_k = np.full(len(mus), n_per_state, dtype=float)
    return u_kn, n_k, x_n


def _analytic_free_energies(sigmas: tuple[float, ...]) -> np.ndarray:
    f = -np.log(np.asarray(sigmas) * np.sqrt(2.0 * np.pi))
    return f - f[0]


# --- correctness ----------------------------------------------------------


def test_recovers_analytic_gaussian_free_energies() -> None:
    sigmas = (1.0, 1.5, 0.7)
    u_kn, n_k, _ = _gaussian_states((0.0, 1.0, -0.5), sigmas, 4000, seed=11)
    solution = solve_mbar_free_energies(u_kn, n_k)

    assert solution.converged
    np.testing.assert_allclose(
        solution.free_energies, _analytic_free_energies(sigmas), atol=0.05,
    )


def test_solution_satisfies_the_self_consistency_equations() -> None:
    u_kn, n_k, _ = _gaussian_states((0.0, 0.8), (1.0, 1.2), 800, seed=3)
    solution = solve_mbar_free_energies(u_kn, n_k)
    f_k = solution.free_energies

    log_denominator = logsumexp(
        np.log(n_k)[:, None] + f_k[:, None] - u_kn, axis=0,
    )
    residual = f_k + logsumexp(-u_kn - log_denominator, axis=1)
    np.testing.assert_allclose(residual, 0.0, atol=1e-9)


def test_reduces_to_zwanzig_when_only_one_state_is_sampled() -> None:
    """With ``N_1 = 0`` the estimator equation *is* exponential averaging.

    This is not an approximation: it fixes the sign and normalisation
    conventions of ``u_kn`` beyond argument.
    """
    rng = np.random.default_rng(5)
    x_n = rng.normal(0.0, 1.0, size=2000)
    u_kn = np.stack([0.5 * x_n**2, 0.5 * ((x_n - 0.4) ** 2) / 1.3**2])
    n_k = np.array([float(x_n.size), 0.0])

    solution = solve_mbar_free_energies(u_kn, n_k)
    zwanzig = -logsumexp(-(u_kn[1] - u_kn[0])) + np.log(x_n.size)
    assert solution.free_energies[1] == pytest.approx(zwanzig, abs=1e-9)


def test_handles_an_unsampled_gauge_state() -> None:
    """The base state of a reweighting problem need not have been sampled."""
    rng = np.random.default_rng(71)
    x_n = rng.normal(0.5, 1.0, size=1500)
    u_kn = np.stack([0.5 * x_n**2, 0.5 * (x_n - 0.5) ** 2])
    n_k = np.array([0.0, float(x_n.size)])

    solution = solve_mbar_free_energies(u_kn, n_k)
    zwanzig = -logsumexp(-(u_kn[0] - u_kn[1])) + np.log(x_n.size)
    assert solution.free_energies[0] - solution.free_energies[1] == pytest.approx(
        zwanzig, abs=1e-9,
    )


def test_single_state_is_the_trivial_solution() -> None:
    u_kn = np.array([[0.3, 1.1, -0.2, 4.0]])
    solution = solve_mbar_free_energies(u_kn, np.array([4.0]))
    assert solution.free_energies == pytest.approx([0.0])


# --- invariances ----------------------------------------------------------


def test_per_sample_offsets_leave_the_free_energies_alone() -> None:
    """The property that lets the TPS estimator drop ``-log P_0(Omega)``.

    Every state's reduced potential shares that term, so shifting all of a
    sample's entries by the same amount must not move any ``f_k``.
    """
    u_kn, n_k, _ = _gaussian_states((0.0, 0.9), (1.0, 1.4), 600, seed=17)
    offsets = np.random.default_rng(2).normal(0.0, 5.0, size=u_kn.shape[1])

    base = solve_mbar_free_energies(u_kn, n_k).free_energies
    shifted = solve_mbar_free_energies(u_kn + offsets[None, :], n_k).free_energies
    np.testing.assert_allclose(shifted, base, atol=1e-8)


def test_per_state_offsets_shift_the_free_energies_by_the_same_amount() -> None:
    u_kn, n_k, _ = _gaussian_states((0.0, 0.9, -1.0), (1.0, 1.4, 0.8), 600, seed=19)
    shifts = np.array([0.0, 2.5, -1.25])

    base = solve_mbar_free_energies(u_kn, n_k).free_energies
    shifted = solve_mbar_free_energies(u_kn + shifts[:, None], n_k).free_energies
    np.testing.assert_allclose(shifted - shifts, base, atol=1e-8)


def test_state_order_does_not_change_the_answer() -> None:
    u_kn, n_k, _ = _gaussian_states((0.0, 0.9, -1.0), (1.0, 1.4, 0.8), 600, seed=23)
    base = solve_mbar_free_energies(u_kn, n_k).free_energies

    order = np.array([2, 0, 1])
    permuted = solve_mbar_free_energies(u_kn[order], n_k[order]).free_energies
    # Both are gauge-fixed to their own first state, so compare differences.
    np.testing.assert_allclose(
        permuted - permuted[np.argsort(order)[0]], base[order] - base[0], atol=1e-8,
    )


def test_first_state_is_the_gauge() -> None:
    u_kn, n_k, _ = _gaussian_states((0.0, 0.9), (1.0, 1.4), 400, seed=29)
    assert solve_mbar_free_energies(u_kn, n_k).free_energies[0] == 0.0


# --- weights --------------------------------------------------------------


def test_weights_are_normalised() -> None:
    u_kn, n_k, _ = _gaussian_states((0.0, 0.9), (1.0, 1.4), 500, seed=31)
    solution = solve_mbar_free_energies(u_kn, n_k)
    log_w = mbar_log_weights(u_kn, n_k, solution.free_energies, np.zeros(u_kn.shape[1]))
    assert logsumexp(log_w) == pytest.approx(0.0, abs=1e-12)


def test_weights_targeted_at_a_sampled_state_recover_its_free_energy() -> None:
    u_kn, n_k, _ = _gaussian_states((0.0, 0.9), (1.0, 1.4), 500, seed=37)
    solution = solve_mbar_free_energies(u_kn, n_k)
    log_w = mbar_log_weights(
        u_kn, n_k, solution.free_energies, u_kn[1], normalize=False,
    )
    assert logsumexp(log_w) == pytest.approx(-solution.free_energies[1], abs=1e-9)


def test_weights_estimate_a_known_gaussian_mean() -> None:
    """Reweighting to state 1 should recover its mean, not the pooled mean."""
    mus, sigmas = (0.0, 2.0), (1.0, 1.0)
    u_kn, n_k, x_n = _gaussian_states(mus, sigmas, 6000, seed=41)
    solution = solve_mbar_free_energies(u_kn, n_k)
    log_w = mbar_log_weights(u_kn, n_k, solution.free_energies, u_kn[1])
    assert float(np.sum(np.exp(log_w) * x_n)) == pytest.approx(mus[1], abs=0.05)


def test_target_defaults_to_the_zero_potential_base_state() -> None:
    u_kn, n_k, _ = _gaussian_states((0.0, 0.9), (1.0, 1.4), 400, seed=43)
    f_k = solve_mbar_free_energies(u_kn, n_k).free_energies
    np.testing.assert_allclose(
        mbar_log_weights(u_kn, n_k, f_k),
        mbar_log_weights(u_kn, n_k, f_k, np.zeros(u_kn.shape[1])),
    )


# --- overlap --------------------------------------------------------------


def test_overlap_rows_sum_to_one() -> None:
    u_kn, n_k, _ = _gaussian_states((0.0, 0.9, -1.0), (1.0, 1.4, 0.8), 500, seed=47)
    solution = solve_mbar_free_energies(u_kn, n_k)
    overlap = mbar_overlap_matrix(u_kn, n_k, solution.free_energies)
    np.testing.assert_allclose(overlap.sum(axis=1), 1.0, atol=1e-10)


def test_identical_states_overlap_uniformly() -> None:
    u_kn, n_k, _ = _gaussian_states((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), 400, seed=53)
    solution = solve_mbar_free_energies(u_kn, n_k)
    overlap = mbar_overlap_matrix(u_kn, n_k, solution.free_energies)
    np.testing.assert_allclose(overlap, 1.0 / 3.0, atol=1e-9)


def test_disjoint_states_do_not_overlap() -> None:
    """Separated by 40 standard deviations: the matrix must go diagonal."""
    u_kn, n_k, _ = _gaussian_states((0.0, 40.0), (1.0, 1.0), 300, seed=59)
    solution = solve_mbar_free_energies(u_kn, n_k)
    overlap = mbar_overlap_matrix(u_kn, n_k, solution.free_energies)
    np.testing.assert_allclose(overlap, np.eye(2), atol=1e-6)


# --- input handling -------------------------------------------------------


def test_rejects_mismatched_state_counts() -> None:
    with pytest.raises(ValueError, match="n_k"):
        solve_mbar_free_energies(np.zeros((3, 10)), np.ones(2))


def test_rejects_sample_count_mismatch() -> None:
    with pytest.raises(ValueError, match="sum"):
        solve_mbar_free_energies(np.zeros((2, 10)), np.array([4.0, 4.0]))


def test_rejects_non_finite_potentials() -> None:
    u_kn = np.zeros((2, 4))
    u_kn[1, 2] = np.inf
    with pytest.raises(ValueError, match="finite"):
        solve_mbar_free_energies(u_kn, np.array([2.0, 2.0]))


def test_rejects_a_ladder_with_no_samples_anywhere() -> None:
    with pytest.raises(ValueError, match="at least one"):
        solve_mbar_free_energies(np.zeros((2, 0)), np.array([0.0, 0.0]))


def test_reports_iteration_count_and_gradient() -> None:
    u_kn, n_k, _ = _gaussian_states((0.0, 0.9), (1.0, 1.4), 400, seed=61)
    solution = solve_mbar_free_energies(u_kn, n_k)
    assert solution.n_iterations > 0
    assert solution.gradient_norm < 1e-7


# --- external cross-check -------------------------------------------------


def test_matches_pymbar_when_available() -> None:
    pymbar = pytest.importorskip("pymbar")
    u_kn, n_k, _ = _gaussian_states((0.0, 1.0, -0.5), (1.0, 1.5, 0.7), 1500, seed=67)
    ours = solve_mbar_free_energies(u_kn, n_k).free_energies
    theirs = pymbar.MBAR(u_kn, n_k.astype(int)).f_k
    np.testing.assert_allclose(ours, theirs - theirs[0], atol=1e-6)


# --- Torch backend parity -------------------------------------------------


def _assert_torch_matches_numpy(
    u_kn: np.ndarray,
    n_k: np.ndarray,
    *,
    atol: float = 1.0e-8,
) -> None:
    """Compare Torch and NumPy solvers on free energies and log weights."""
    numpy_sol = solve_mbar_free_energies(u_kn, n_k, backend="numpy")
    torch_sol = solve_mbar_free_energies(u_kn, n_k, backend="torch", device="cpu")
    np.testing.assert_allclose(
        torch_sol.free_energies, numpy_sol.free_energies, atol=atol,
    )
    numpy_log_w = mbar_log_weights(u_kn, n_k, numpy_sol.free_energies)
    torch_log_w = mbar_log_weights(
        u_kn, n_k, torch_sol.free_energies, backend="torch", device="cpu",
    )
    np.testing.assert_allclose(torch_log_w, numpy_log_w, atol=atol)


def test_torch_backend_matches_numpy_two_state() -> None:
    u_kn, n_k, _ = _gaussian_states((0.0, 0.9), (1.0, 1.4), 400, seed=29)
    _assert_torch_matches_numpy(u_kn, n_k)


def test_torch_backend_matches_numpy_per_sample_offsets() -> None:
    u_kn, n_k, _ = _gaussian_states((0.0, 0.9), (1.0, 1.4), 600, seed=17)
    offsets = np.random.default_rng(2).normal(0.0, 5.0, size=u_kn.shape[1])
    _assert_torch_matches_numpy(u_kn + offsets[None, :], n_k)


def test_torch_backend_matches_numpy_state_permutation() -> None:
    u_kn, n_k, _ = _gaussian_states((0.0, 0.9, -1.0), (1.0, 1.4, 0.8), 600, seed=23)
    order = np.array([2, 0, 1])
    _assert_torch_matches_numpy(u_kn[order], n_k[order])


def test_torch_backend_matches_numpy_unsampled_state() -> None:
    rng = np.random.default_rng(5)
    x_n = rng.normal(0.0, 1.0, size=2000)
    u_kn = np.stack([0.5 * x_n**2, 0.5 * ((x_n - 0.4) ** 2) / 1.3**2])
    n_k = np.array([float(x_n.size), 0.0])
    _assert_torch_matches_numpy(u_kn, n_k)


def test_torch_medium_ladder_is_finite_and_close_to_numpy() -> None:
    """(K=32, N=4000) smoke: both backends finish and agree, no wall-time bound."""
    rng = np.random.default_rng(101)
    n_states, n_samples = 32, 4000
    n_per = n_samples // n_states
    mus = rng.normal(0.0, 1.0, size=n_states)
    sigmas = rng.uniform(0.7, 1.4, size=n_states)
    x_n = np.concatenate(
        [rng.normal(mu, sigma, size=n_per) for mu, sigma in zip(mus, sigmas)],
    )
    u_kn = np.stack([((x_n - mu) ** 2) / (2.0 * sigma**2) for mu, sigma in zip(mus, sigmas)])
    n_k = np.full(n_states, n_per, dtype=np.float64)
    numpy_sol = solve_mbar_free_energies(u_kn, n_k, backend="numpy")
    torch_sol = solve_mbar_free_energies(u_kn, n_k, backend="torch", device="cpu")
    assert np.all(np.isfinite(torch_sol.free_energies))
    np.testing.assert_allclose(
        torch_sol.free_energies, numpy_sol.free_energies, atol=1.0e-6,
    )


def test_rejects_unknown_mbar_backend() -> None:
    u_kn, n_k, _ = _gaussian_states((0.0, 0.9), (1.0, 1.4), 40, seed=3)
    with pytest.raises(ValueError, match="backend"):
        solve_mbar_free_energies(u_kn, n_k, backend="jax")
