"""Reduced potentials for pooled path reweighting.

The synthetic ladders here are honest rather than illustrative: samples really
are drawn from the biased tempered law of their rung, so the free energies MBAR
reports can be checked against closed form.

The construction is one churn step with unit step size and no drift, so a
sample is just a Gaussian vector ``eta``. Under rung ``c`` the untempered law
``N(0, I)`` becomes ``N(0, c^2 I)``, the recorded statistics collapse to
``E = ||eta||^2`` and ``D = dim``, and with a quadratic bias
``beta V = kappa s^2 / 2`` on ``s = eta_0`` the sampled law is Gaussian again.
Its normalisation is analytic,

    Z_c = E_{P_c}[e^{-beta V}] = (1 + kappa c^2)^{-1/2},

so ``f_c = 0.5 log(1 + kappa c^2)`` up to the gauge.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.special import logsumexp

from tps_cofolding.evaluation.tps.mbar_states import (
    MissingPathStatistics,
    build_reduced_potential_matrix,
    mbar_pooled_log_weights,
    solve_pooled_mbar,
)
from tps_cofolding.evaluation.tps.oneopes_fes import (
    ReplicaCVSample,
    reweight_log_weights_for_samples,
)
from tps_cofolding.physics.tilt import joint_tempering_log_weight_from_sums

DIM = 6


def _rung(replica_idx: int, c: float, *, bias_scale: float = 1.0) -> dict[str, float]:
    """A pure temperature rung: no drift shift, so ``gamma = 1 / c^2``."""
    return {
        "replica_idx": replica_idx,
        "gamma": 1.0 / (c * c),
        "c": c,
        "bias_scale": bias_scale,
    }


def _draw_rung(
    replica_idx: int,
    c: float,
    n_samples: int,
    *,
    kappa: float,
    seed: int,
) -> list[ReplicaCVSample]:
    """Sample the biased tempered law ``P_c e^{-kappa s^2 / 2}`` exactly."""
    rng = np.random.default_rng(seed)
    var_biased = c * c / (1.0 + kappa * c * c)
    eta = rng.normal(0.0, c, size=(n_samples, DIM))
    eta[:, 0] = rng.normal(0.0, np.sqrt(var_biased), size=n_samples)

    rows: list[ReplicaCVSample] = []
    for step, vec in enumerate(eta):
        s = float(vec[0])
        rows.append(
            ReplicaCVSample(
                replica_idx=replica_idx,
                mc_step=step,
                cv=(s,),
                explore_bias_kbt=0.5 * kappa * s * s,
                path_eps_quadratic=float(np.dot(vec, vec)),
                path_score_linear=0.0,
                path_score_quadratic=0.0,
                path_noise_dof=float(DIM),
                tempering_mode="noise_tempering_edm",
            ),
        )
    return rows


def _analytic_free_energies(cs: tuple[float, ...], kappa: float) -> np.ndarray:
    f = 0.5 * np.log1p(kappa * np.asarray(cs) ** 2)
    return f - f[0]


def _quadratic_bias_fn(kappa: float):
    def bias_kbt(_epoch: int, cv: np.ndarray) -> np.ndarray:
        return 0.5 * kappa * cv[:, 0] ** 2

    return bias_kbt


# --- the reduction that pins the convention -------------------------------


def test_single_state_reproduces_the_existing_pooled_estimator() -> None:
    """One rung, one epoch: MBAR must be today's estimator, not merely close.

    ``reweight_log_weights_for_samples`` forms ``beta V + log W``; single-state
    MBAR forms ``-log(N e^{f - u})`` with ``u = log W + beta V``. Those agree
    up to the additive constant that self-normalisation removes.
    """
    rows = _draw_rung(0, 1.3, 400, kappa=0.4, seed=1)
    # Score each sample at its own rung, which is what the sampler records.
    ladder = [_rung(0, 1.3)]
    mbar = mbar_pooled_log_weights(rows, ladder=ladder)

    rows_with_weight = [
        ReplicaCVSample(
            **{
                **row.__dict__,
                "log_path_weight": _log_w_at_rung(row, ladder[0]),
            },
        )
        for row in rows
    ]
    legacy = reweight_log_weights_for_samples(
        rows_with_weight, kbt0=1.0, tempering_mode="noise_tempering_edm",
    )

    np.testing.assert_allclose(
        mbar - logsumexp(mbar), legacy - logsumexp(legacy), atol=1e-10,
    )


def _log_w_at_rung(row: ReplicaCVSample, rung: dict[str, float]) -> float:
    return joint_tempering_log_weight_from_sums(
        row.stat_sums, score_scale=rung["gamma"], noise_scale=rung["c"],
    )


# --- multi-rung recovery --------------------------------------------------


def test_two_rung_ladder_recovers_the_analytic_free_energy() -> None:
    kappa, cs = 0.5, (1.0, 1.4)
    rows = _draw_rung(0, cs[0], 4000, kappa=kappa, seed=2)
    rows += _draw_rung(1, cs[1], 4000, kappa=kappa, seed=3)

    result = solve_pooled_mbar(
        rows,
        ladder=[_rung(0, cs[0]), _rung(1, cs[1])],
        bias_kbt_fn=_quadratic_bias_fn(kappa),
    )
    np.testing.assert_allclose(
        result.free_energies, _analytic_free_energies(cs, kappa), atol=0.05,
    )


def test_three_rung_ladder_recovers_the_analytic_free_energies() -> None:
    kappa, cs = 0.8, (1.0, 1.25, 1.5)
    rows: list[ReplicaCVSample] = []
    for idx, c in enumerate(cs):
        rows += _draw_rung(idx, c, 3000, kappa=kappa, seed=10 + idx)

    result = solve_pooled_mbar(
        rows,
        ladder=[_rung(idx, c) for idx, c in enumerate(cs)],
        bias_kbt_fn=_quadratic_bias_fn(kappa),
    )
    np.testing.assert_allclose(
        result.free_energies, _analytic_free_energies(cs, kappa), atol=0.06,
    )


def test_pooled_weights_estimate_a_base_state_expectation() -> None:
    """Base state is the untempered law, whose second moment is known."""
    kappa, cs = 0.5, (1.0, 1.45)
    rows = _draw_rung(0, cs[0], 4000, kappa=kappa, seed=4)
    rows += _draw_rung(1, cs[1], 4000, kappa=kappa, seed=5)

    log_w = mbar_pooled_log_weights(
        rows,
        ladder=[_rung(0, cs[0]), _rung(1, cs[1])],
        bias_kbt_fn=_quadratic_bias_fn(kappa),
    )
    s = np.asarray([row.cv[0] for row in rows])
    # Under the untempered unbiased law eta_0 ~ N(0, 1).
    assert float(np.sum(np.exp(log_w) * s**2)) == pytest.approx(1.0, abs=0.1)


def test_mbar_beats_equal_mass_pooling_on_an_imbalanced_ladder() -> None:
    """A far rung gets the weight it earns rather than a fixed 1/R share.

    Equal-mass pooling hands every rung the same total weight, so one rung with
    almost no overlap can dominate the pooled variance. MBAR sizes each rung's
    contribution by its actual information content.
    """
    kappa, cs = 0.5, (1.0, 1.08, 2.2)
    rows: list[ReplicaCVSample] = []
    for idx, c in enumerate(cs):
        rows += _draw_rung(idx, c, 1500, kappa=kappa, seed=20 + idx)

    mbar_logw = mbar_pooled_log_weights(
        rows,
        ladder=[_rung(idx, c) for idx, c in enumerate(cs)],
        bias_kbt_fn=_quadratic_bias_fn(kappa),
    )
    rows_with_weight = [
        ReplicaCVSample(
            **{
                **row.__dict__,
                "log_path_weight": _log_w_at_rung(row, _rung(row.replica_idx, cs[row.replica_idx])),
            },
        )
        for row in rows
    ]
    equal_mass = reweight_log_weights_for_samples(
        rows_with_weight,
        kbt0=1.0,
        tempering_mode="noise_tempering_edm",
        normalize_per_replica=True,
    )
    assert _ess_over_n(mbar_logw) > _ess_over_n(equal_mass)


def _ess_over_n(log_weights: np.ndarray) -> float:
    log_w = np.asarray(log_weights, dtype=np.float64)
    return float(
        np.exp(2.0 * logsumexp(log_w) - logsumexp(2.0 * log_w)) / log_w.size,
    )


# --- state bookkeeping ----------------------------------------------------


def test_states_are_the_product_of_rungs_and_epochs() -> None:
    kappa = 0.3
    rows = _draw_rung(0, 1.0, 20, kappa=kappa, seed=6)
    rows += _draw_rung(1, 1.2, 20, kappa=kappa, seed=7)
    epochs = [0] * 10 + [1] * 10 + [0] * 10 + [1] * 10

    states = build_reduced_potential_matrix(
        rows,
        ladder=[_rung(0, 1.0), _rung(1, 1.2)],
        sample_epochs=epochs,
        bias_kbt_fn=_quadratic_bias_fn(kappa),
    )
    assert states.u_kn.shape == (4, 40)
    assert states.replica_of_state == (0, 0, 1, 1)
    assert states.epoch_of_state == (0, 1, 0, 1)
    np.testing.assert_array_equal(states.n_k, [10, 10, 10, 10])


def test_sample_counts_match_the_state_assignment() -> None:
    rows = _draw_rung(0, 1.0, 7, kappa=0.3, seed=8)
    rows += _draw_rung(1, 1.2, 13, kappa=0.3, seed=9)
    states = build_reduced_potential_matrix(rows, ladder=[_rung(0, 1.0), _rung(1, 1.2)])
    np.testing.assert_array_equal(states.n_k, [7, 13])
    assert states.n_k.sum() == len(rows)


def test_base_state_potential_vanishes_for_the_untempered_unbiased_rung() -> None:
    """``u~_0 = 0`` is what makes the shifted potentials a valid MBAR input."""
    rows = _draw_rung(0, 1.0, 12, kappa=0.0, seed=12)
    states = build_reduced_potential_matrix(rows, ladder=[_rung(0, 1.0)])
    np.testing.assert_allclose(states.u_kn[0], 0.0, atol=1e-12)


def test_bias_scale_multiplies_the_recorded_bias() -> None:
    """Rungs that damped the bias were biased less, and must be scored so."""
    rows = _draw_rung(0, 1.0, 5, kappa=1.0, seed=13)
    full = build_reduced_potential_matrix(rows, ladder=[_rung(0, 1.0, bias_scale=1.0)])
    half = build_reduced_potential_matrix(rows, ladder=[_rung(0, 1.0, bias_scale=0.5)])
    np.testing.assert_allclose(half.u_kn[0], 0.5 * full.u_kn[0], atol=1e-12)


# --- error handling -------------------------------------------------------


def test_missing_statistics_name_the_fields() -> None:
    rows = [ReplicaCVSample(replica_idx=0, mc_step=0, cv=(0.0,), explore_bias_kbt=0.0)]
    with pytest.raises(MissingPathStatistics, match="path_score_linear"):
        build_reduced_potential_matrix(rows, ladder=[_rung(0, 1.0)])


def test_ladder_must_cover_every_replica() -> None:
    rows = _draw_rung(3, 1.0, 4, kappa=0.0, seed=14)
    with pytest.raises(ValueError, match="replica 3"):
        build_reduced_potential_matrix(rows, ladder=[_rung(0, 1.0)])


def test_multiple_epochs_require_a_bias_evaluator() -> None:
    rows = _draw_rung(0, 1.0, 4, kappa=0.0, seed=15)
    with pytest.raises(ValueError, match="bias_kbt_fn"):
        build_reduced_potential_matrix(
            rows, ladder=[_rung(0, 1.0)], sample_epochs=[0, 0, 1, 1],
        )


def test_epoch_labels_must_match_the_rows() -> None:
    rows = _draw_rung(0, 1.0, 4, kappa=0.0, seed=16)
    with pytest.raises(ValueError, match="sample_epochs"):
        build_reduced_potential_matrix(
            rows,
            ladder=[_rung(0, 1.0)],
            sample_epochs=[0, 0],
            bias_kbt_fn=_quadratic_bias_fn(0.0),
        )


def test_no_rows_is_an_error() -> None:
    with pytest.raises(ValueError, match="at least one sample"):
        build_reduced_potential_matrix([], ladder=[_rung(0, 1.0)])
