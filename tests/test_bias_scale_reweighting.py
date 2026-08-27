"""What ``bias_scale`` means to the sampler, and what each estimator does with it.

A rung with ``bias_scale = s`` runs under ``s V``:
:class:`~tps_cofolding.evaluation.tps.replica_exchange.ScaledExploreBias` raises
the OPES acceptance factor to the power ``s``, so its stationary law carries
``e^{-beta s V}`` and undoing it needs ``+beta s V``.

What a sample records is ``beta V``, unscaled:
:func:`~tps_cofolding.physics.bias.reweighting.evaluate_bias_kbt` short-circuits
the wrapper and reads the shared inner bias. Storing the unscaled potential is
the right choice -- the scale belongs to the rung, not to the configuration, and
one shared kernel set then serves every rung -- but it means ``explore_bias_kbt``
is not a log weight on a scaled rung, and the per-replica estimator spends it as
one. MBAR reapplies ``bias_scale`` per state and does not have that problem.

These tests pin both halves of the convention so neither can drift silently: the
recorded quantity is the unscaled potential (so MBAR's ``bias_scale * V`` is not
double counting), and the per-replica estimator is left short by
``(s - 1) beta V``, which varies sample to sample and so survives the
per-replica normalisation that precedes pooling.

Production ladders in ``data/campaigns/studies`` run ``bias_scale`` up to 1.6,
so this is a live discrepancy rather than a hypothetical one.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from tps_cofolding.evaluation.tps.mbar_states import (
    build_reduced_potential_matrix,
    mbar_pooled_log_weights,
)
from tps_cofolding.evaluation.tps.oneopes_fes import (
    ReplicaCVSample,
    reweight_log_weights_for_samples,
)
from tps_cofolding.evaluation.tps.replica_config import ReplicaConfig
from tps_cofolding.evaluation.tps.replica_exchange import (
    ReplicaState,
    ScaledExploreBias,
    _record_replica_sample,
)
from tps_cofolding.physics.bias.opes_gpu import TorchOPESBias
from tps_cofolding.physics.bias.reweighting import evaluate_bias_kbt

from tests.test_replica_exchange import _make_path
from tests.test_tps_loop import _terminal_x_cv

BIAS_SCALE = 1.5
KAPPA = 0.4
N_PER_RUNG = 20_000


def _shared_opes(*, kbt: float = 2.5) -> TorchOPESBias:
    """One deposited kernel, enough to give ``V(s)`` some shape."""
    bias = TorchOPESBias(ndim=1, kbt=kbt, barrier=5.0, biasfactor=10.0, device="cpu")
    bias._add_kernel(  # noqa: SLF001
        torch.tensor([0.4], dtype=torch.float64),
        torch.tensor([0.3], dtype=torch.float64),
        1.0,
    )
    return bias


# --- what the sampler ran under, and what it wrote down --------------------


def test_the_wrapper_scales_the_potential_the_dynamics_see() -> None:
    """``s`` multiplies the potential, so it multiplies ``beta V`` too."""
    inner = _shared_opes()
    scaled = ScaledExploreBias(inner, bias_scale=BIAS_SCALE)
    cv = torch.tensor([0.7], dtype=torch.float64)

    assert scaled.evaluate(cv) == pytest.approx(
        BIAS_SCALE * float(inner.evaluate(cv).reshape(()).item()),
    )
    # exp(-(V_new - V_old)/kbt) raised to s is exp(-s (V_new - V_old)/kbt):
    # the sampled law is the one biased by s V, not by V.
    old = torch.tensor([0.1], dtype=torch.float64)
    new = torch.tensor([0.9], dtype=torch.float64)
    assert float(scaled.compute_acceptance_factor(old, new).item()) == pytest.approx(
        float(inner.compute_acceptance_factor(old, new).item()) ** BIAS_SCALE,
    )


def test_evaluate_bias_kbt_reports_the_unscaled_potential() -> None:
    """The reweighting helper deliberately reads through the wrapper."""
    inner = _shared_opes()
    scaled = ScaledExploreBias(inner, bias_scale=BIAS_SCALE)
    cv = torch.tensor([0.7], dtype=torch.float64)

    unscaled = evaluate_bias_kbt(inner, cv)
    assert evaluate_bias_kbt(scaled, cv) == pytest.approx(unscaled)
    # Not a vacuous assertion: the two differ by the scale on this rung.
    assert unscaled != pytest.approx(BIAS_SCALE * unscaled)


def test_a_recorded_sample_carries_the_unscaled_potential() -> None:
    """``explore_bias_kbt`` on a scaled rung is ``beta V``, not ``beta s V``."""
    inner = _shared_opes()
    replica = ReplicaState(
        config=ReplicaConfig(kbt=2.5, bias_scale=BIAS_SCALE),
        path=_make_path(0.6),
        explore_bias=ScaledExploreBias(inner, bias_scale=BIAS_SCALE),
    )
    out: list[ReplicaCVSample] = []
    _record_replica_sample(
        replica, _terminal_x_cv, replica_idx=1, mc_step=10, leading_ndim=None, out=out,
    )

    (row,) = out
    expected = evaluate_bias_kbt(inner, torch.tensor(row.cv, dtype=torch.float64))
    assert row.explore_bias_kbt == pytest.approx(expected)
    assert row.explore_bias_kbt != pytest.approx(BIAS_SCALE * expected)


# --- what each estimator makes of it ---------------------------------------


def _draw_rung(
    replica_idx: int,
    bias_scale: float,
    *,
    seed: int,
    n_samples: int = N_PER_RUNG,
) -> list[ReplicaCVSample]:
    """Sample ``N(0, 1) e^{-s kappa x^2 / 2}`` exactly, at an untempered rung.

    Both rungs sit at ``(gamma, c) = (1, 1)``, so the path weight is identically
    zero and ``bias_scale`` is the only thing separating them. The base law is
    ``N(0, 1)``, so the unbiased second moment of the CV is exactly one.
    """
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, np.sqrt(_sampled_variance(bias_scale)), size=n_samples)
    return [
        ReplicaCVSample(
            replica_idx=replica_idx,
            mc_step=step,
            cv=(float(value),),
            explore_bias_kbt=0.5 * KAPPA * float(value) ** 2,
            log_path_weight=0.0,
            replica_score_scale=1.0,
            tempering_mode="score_tempering",
            path_eps_quadratic=float(value) ** 2,
            path_score_linear=0.0,
            path_score_quadratic=0.0,
            path_noise_dof=1.0,
        )
        for step, value in enumerate(x)
    ]


def _sampled_variance(bias_scale: float) -> float:
    """Variance of ``N(0, 1) e^{-s kappa x^2 / 2}``."""
    return 1.0 / (1.0 + bias_scale * KAPPA)


def _under_corrected_variance(bias_scale: float) -> float:
    """Variance left after spending only ``e^{+kappa x^2 / 2}`` on that rung."""
    return 1.0 / (1.0 + (bias_scale - 1.0) * KAPPA)


def _rung(replica_idx: int, bias_scale: float) -> dict[str, float]:
    return {
        "replica_idx": replica_idx,
        "gamma": 1.0,
        "c": 1.0,
        "bias_scale": bias_scale,
    }


def _weighted_second_moment(rows: list[ReplicaCVSample], log_w: np.ndarray) -> float:
    cv = np.asarray([row.cv[0] for row in rows], dtype=np.float64)
    weights = np.exp(log_w - float(np.max(log_w)))
    return float(np.sum(weights * cv**2) / np.sum(weights))


def test_the_per_replica_estimator_is_short_by_the_scale_deficit() -> None:
    """Its log weight misses ``(s - 1) beta V``, and that term is not a constant.

    A constant offset would be harmless: pooling normalises each rung's weights
    anyway. This one depends on the sample, so it reshapes the rung's ensemble.
    """
    rows = _draw_rung(1, BIAS_SCALE, seed=3, n_samples=256)
    legacy = reweight_log_weights_for_samples(
        rows, kbt0=1.0, tempering_mode="score_tempering",
    )
    correct = np.asarray(
        [BIAS_SCALE * row.explore_bias_kbt for row in rows], dtype=np.float64,
    )

    deficit = correct - legacy
    expected = (BIAS_SCALE - 1.0) * np.asarray(
        [row.explore_bias_kbt for row in rows], dtype=np.float64,
    )
    np.testing.assert_allclose(deficit, expected, rtol=1e-12, atol=1e-12)
    assert float(np.std(deficit)) > 1e-3, "a constant deficit would cancel in pooling"


def test_mbar_reduced_potentials_reapply_the_rung_scale() -> None:
    """``u~_i = log W_i + s_i beta V``, which is what rung ``i`` sampled."""
    rows = _draw_rung(0, 1.0, seed=4, n_samples=64) + _draw_rung(
        1, BIAS_SCALE, seed=5, n_samples=64,
    )
    states = build_reduced_potential_matrix(
        rows, ladder=[_rung(0, 1.0), _rung(1, BIAS_SCALE)],
    )

    recorded = np.asarray([row.explore_bias_kbt for row in rows], dtype=np.float64)
    np.testing.assert_allclose(states.u_kn[0], recorded, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        states.u_kn[1], BIAS_SCALE * recorded, rtol=1e-12, atol=1e-12,
    )


def test_pooling_a_scaled_rung_shrinks_the_reweighted_ensemble() -> None:
    """The under-correction is a real bias in an observable, not a bookkeeping nit.

    Rung ``s`` samples ``N(0, 1/(1 + s kappa))`` and the per-replica estimator
    pays back only ``e^{+kappa x^2/2}``, landing on ``N(0, 1/(1 + (s-1) kappa))``
    instead of the base ``N(0, 1)``. Equal-mass pooling then averages one honest
    rung with one shrunken one. MBAR pays back ``e^{+s kappa x^2/2}`` and lands
    on the base law.
    """
    rows = _draw_rung(0, 1.0, seed=6) + _draw_rung(1, BIAS_SCALE, seed=7)
    ladder = [_rung(0, 1.0), _rung(1, BIAS_SCALE)]

    legacy = _weighted_second_moment(
        rows,
        reweight_log_weights_for_samples(
            rows,
            kbt0=1.0,
            tempering_mode="score_tempering",
            normalize_per_replica=True,
        ),
    )
    mbar = _weighted_second_moment(rows, mbar_pooled_log_weights(rows, ladder=ladder))

    expected_legacy = 0.5 * (1.0 + _under_corrected_variance(BIAS_SCALE))
    assert legacy == pytest.approx(expected_legacy, rel=0.05)
    assert mbar == pytest.approx(1.0, rel=0.05)
    assert legacy < 0.97, "the shrunken rung has to show up in the pooled estimate"


# --- the fix: an explicit bias_scale_by_replica correction ------------------


def test_bias_scale_by_replica_closes_the_deficit() -> None:
    """Passing the per-rung scale reproduces ``s beta V``, not ``beta V``."""
    rows = _draw_rung(1, BIAS_SCALE, seed=8, n_samples=256)
    corrected = reweight_log_weights_for_samples(
        rows,
        kbt0=1.0,
        tempering_mode="score_tempering",
        bias_scale_by_replica={1: BIAS_SCALE},
    )
    expected = np.asarray(
        [BIAS_SCALE * row.explore_bias_kbt for row in rows], dtype=np.float64,
    )
    np.testing.assert_allclose(corrected, expected, rtol=1e-12, atol=1e-12)


def test_bias_scale_by_replica_defaults_to_the_legacy_uncorrected_weight() -> None:
    """Omitting the map must not change behaviour for existing call sites."""
    rows = _draw_rung(1, BIAS_SCALE, seed=9, n_samples=64)
    legacy = reweight_log_weights_for_samples(
        rows, kbt0=1.0, tempering_mode="score_tempering",
    )
    unmapped = reweight_log_weights_for_samples(
        rows, kbt0=1.0, tempering_mode="score_tempering", bias_scale_by_replica={},
    )
    np.testing.assert_allclose(unmapped, legacy)


def test_bias_scale_by_replica_recovers_the_base_law_after_pooling() -> None:
    """With the correction applied, direct pooling matches MBAR's base-law estimate."""
    rows = _draw_rung(0, 1.0, seed=10) + _draw_rung(1, BIAS_SCALE, seed=11)
    scale_map = {0: 1.0, 1: BIAS_SCALE}

    corrected = _weighted_second_moment(
        rows,
        reweight_log_weights_for_samples(
            rows,
            kbt0=1.0,
            tempering_mode="score_tempering",
            normalize_per_replica=True,
            bias_scale_by_replica=scale_map,
        ),
    )
    assert corrected == pytest.approx(1.0, rel=0.05)
