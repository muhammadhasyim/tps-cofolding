"""Iterative Trajectory Reweighting (ITRE): Eq. 13 of Giberti et al. (2020).

ITRE corrects exactly one thing: the missing time-dependent offset ``c(t)``
of a bias that is still adapting. It knows nothing about replica ladders,
Girsanov path weights, or score-scale tempering -- those tests live in
``test_mbar_states.py`` and ``test_pooled_fes_path_tempering_gate.py``.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from tps_cofolding.evaluation.tps.itre import (
    apply_itre_time_correction,
    default_itre_groups,
    group_bias_kbt_fn,
    solve_itre_offsets,
)
from tps_cofolding.evaluation.tps.oneopes_fes import ReplicaCVSample
from tps_cofolding.physics.bias.opes_gpu import TorchOPESBias

# --- solve_itre_offsets: the core Eq. 13 fixed point -----------------------


def test_single_epoch_reduces_to_plain_snis() -> None:
    """After a freeze there is one epoch and c(t) is just the SNIS normaliser.

    With ``n_epochs = 1`` every sample has ``e(n) = 0``, so the "own epoch"
    override applies to *every* term: ``cross_bias_at_knot`` is never
    meaningfully consulted, and the fixed point collapses to
    ``c_0 = log(mean(exp(V_n)))``, an ordinary log-partition estimate.
    """
    rng = np.random.default_rng(0)
    own_bias = rng.normal(2.0, 1.5, size=200)
    epoch_of_sample = np.zeros(200, dtype=np.int64)

    # A "poisoned" cross evaluator: if it were actually used, the result
    # would be NaN. It must not be, since every sample here is its own epoch.
    def poison(_b: int) -> np.ndarray:
        return np.full(200, np.nan)

    result = solve_itre_offsets(own_bias, epoch_of_sample, poison, n_epochs=1)
    expected_c0 = np.log(np.mean(np.exp(own_bias - own_bias.max()))) + own_bias.max()
    assert np.isfinite(result.c[0])
    assert result.c[0] == pytest.approx(expected_c0, abs=1e-9)
    np.testing.assert_allclose(result.log_weights, own_bias - expected_c0, atol=1e-9)
    assert result.converged[0] is True
    assert result.residual[0] < 1e-8


def test_residual_is_below_tolerance_when_converged() -> None:
    """The stored residual is the last |Δc| of the inner fixed-point loop."""
    kappas = (0.2, 0.6, 1.4)
    own_bias, epoch_of_sample, cv = _harmonic_epoch_samples(kappas, 800, seed=3)

    def cross_bias_at_knot(b: int) -> np.ndarray:
        return 0.5 * kappas[b] * cv**2

    result = solve_itre_offsets(
        own_bias, epoch_of_sample, cross_bias_at_knot, n_epochs=len(kappas),
    )
    assert all(result.converged)
    assert all(r < 1e-8 for r in result.residual)
    assert len(result.residual) == len(kappas)


def test_rejects_mismatched_lengths() -> None:
    with pytest.raises(ValueError, match="epoch_of_sample"):
        solve_itre_offsets([1.0, 2.0], [0], lambda b: np.zeros(2), n_epochs=1)


def test_rejects_empty_input() -> None:
    with pytest.raises(ValueError, match="at least one sample"):
        solve_itre_offsets([], [], lambda b: np.zeros(0), n_epochs=1)


def test_rejects_out_of_range_epoch() -> None:
    with pytest.raises(ValueError, match="epoch_of_sample must be"):
        solve_itre_offsets([1.0], [3], lambda b: np.zeros(1), n_epochs=2)


def _harmonic_epoch_samples(
    kappas: tuple[float, ...],
    n_per_epoch: int,
    *,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Draw exactly from each epoch's own quasi-stationary law.

    Base law ``N(0, 1)``, epoch ``b`` biased by ``V_b(s) = 0.5 kappa_b s^2``,
    so the sampled law is ``N(0, 1 / (1 + kappa_b))`` and the analytic free
    energy is ``f_b = 0.5 log(1 + kappa_b)``.
    """
    rng = np.random.default_rng(seed)
    own_bias = np.empty(len(kappas) * n_per_epoch, dtype=np.float64)
    epoch_of_sample = np.empty(len(kappas) * n_per_epoch, dtype=np.int64)
    cv = np.empty(len(kappas) * n_per_epoch, dtype=np.float64)
    for b, kappa in enumerate(kappas):
        s = rng.normal(0.0, np.sqrt(1.0 / (1.0 + kappa)), size=n_per_epoch)
        sl = slice(b * n_per_epoch, (b + 1) * n_per_epoch)
        cv[sl] = s
        own_bias[sl] = 0.5 * kappa * s**2
        epoch_of_sample[sl] = b
    return own_bias, epoch_of_sample, cv


def test_multi_epoch_recovers_the_analytic_free_energy_differences() -> None:
    """A growing harmonic bias: c_b must converge to the absolute f_b.

    Eq. 129 of Giberti et al. defines c(t) relative to the *true unbiased*
    base law, not relative to epoch 0's own bias -- so with kappa_0 != 0,
    c_0 converges to f_0 itself, not to zero.
    """
    kappas = (0.2, 0.6, 1.4)
    own_bias, epoch_of_sample, cv = _harmonic_epoch_samples(kappas, 4000, seed=1)

    def cross_bias_at_knot(b: int) -> np.ndarray:
        return 0.5 * kappas[b] * cv**2

    result = solve_itre_offsets(
        own_bias, epoch_of_sample, cross_bias_at_knot, n_epochs=len(kappas),
    )
    expected = 0.5 * np.log1p(np.asarray(kappas))
    np.testing.assert_allclose(result.c, expected, atol=0.02)
    assert all(result.converged)


def test_growing_bias_is_undercorrected_by_ignoring_time_dependence() -> None:
    """Regression pin: pretending V is static (raw SNIS, no c(t)) is wrong.

    Pooling every epoch's samples with the naive single-state weight
    ``e^{V_n}`` (no offset at all) systematically favours the later, more
    strongly biased epochs, so the pooled second moment of the CV undershoots
    the true base-law value of 1. ITRE's per-epoch offset fixes this.
    """
    kappas = (0.2, 0.6, 1.4)
    own_bias, epoch_of_sample, cv = _harmonic_epoch_samples(kappas, 4000, seed=2)

    naive_w = np.exp(own_bias - own_bias.max())
    naive_second_moment = float(np.sum(naive_w * cv**2) / np.sum(naive_w))

    def cross_bias_at_knot(b: int) -> np.ndarray:
        return 0.5 * kappas[b] * cv**2

    result = solve_itre_offsets(
        own_bias, epoch_of_sample, cross_bias_at_knot, n_epochs=len(kappas),
    )
    itre_w = np.exp(result.log_weights - result.log_weights.max())
    itre_second_moment = float(np.sum(itre_w * cv**2) / np.sum(itre_w))

    assert itre_second_moment == pytest.approx(1.0, abs=0.1)
    assert abs(naive_second_moment - 1.0) > abs(itre_second_moment - 1.0)


# --- default_itre_groups: Explore-sharing topology, not the rung ladder ----


def test_global_sharing_puts_every_rung_in_one_group() -> None:
    groups = default_itre_groups([0, 1, 2], tempering_mode="mw", bias_sharing="global")
    assert set(groups.values()) == {0}


def test_per_group_mw_gives_every_rung_its_own_group() -> None:
    groups = default_itre_groups([0, 1, 2], tempering_mode="mw", bias_sharing="per_group")
    assert groups == {0: 0, 1: 1, 2: 2}


def test_per_group_score_preset_gives_every_rung_its_own_group() -> None:
    groups = default_itre_groups(
        [0, 1, 2], tempering_mode="score", bias_sharing="per_group",
    )
    assert groups == {0: 0, 1: 1, 2: 2}


def test_global_sharing_ignores_preset_name() -> None:
    groups = default_itre_groups(
        [0, 1, 2], tempering_mode="score", bias_sharing="global",
    )
    assert set(groups.values()) == {0}


# --- apply_itre_time_correction: wiring, not new numerics -------------------


def _row(replica_idx: int, epoch: int, bias: float, path_weight: float) -> ReplicaCVSample:
    return ReplicaCVSample(
        replica_idx=replica_idx,
        mc_step=epoch,
        cv=(0.1 * replica_idx + 0.01 * epoch,),
        explore_bias_kbt=bias,
        log_path_weight=path_weight,
        tempering_mode="mw",
    )


def test_apply_correction_only_touches_explore_bias_kbt() -> None:
    rows = [_row(0, 0, 1.0, 5.0), _row(0, 0, 2.0, 6.0)]
    corrected, _ = apply_itre_time_correction(
        rows,
        group_of_replica={0: 0},
        epoch_of_sample=[0, 0],
        cross_bias_fn=lambda g, b, cv: np.zeros(cv.shape[0]),
        n_epochs=1,
    )
    for original, new in zip(rows, corrected, strict=True):
        assert new.log_path_weight == original.log_path_weight
        assert new.replica_idx == original.replica_idx
        assert new.mc_step == original.mc_step
        assert new.cv == original.cv


def test_apply_correction_pools_across_rungs_when_globally_shared() -> None:
    """Global sharing: both rungs' histories feed one c(t)."""
    rows = [_row(0, 0, 1.0, 0.0), _row(1, 0, 1.0, 20.0)]
    corrected, diagnostics = apply_itre_time_correction(
        rows,
        group_of_replica={0: 0, 1: 0},
        epoch_of_sample=[0, 0],
        cross_bias_fn=lambda g, b, cv: np.zeros(cv.shape[0]),
        n_epochs=1,
    )
    assert set(diagnostics) == {"0"}
    assert diagnostics["0"]["n_samples"] == 2
    # Single epoch: both get the same offset, so both corrected biases equal
    # their (identical) raw bias minus log(mean(exp(bias))) = 0 exactly here.
    for row in corrected:
        assert row.explore_bias_kbt == pytest.approx(0.0, abs=1e-9)


def test_apply_correction_keeps_per_group_rungs_independent() -> None:
    """Per-group sharing: each rung solves its own offset from its own data."""
    rows = [
        _row(0, 0, 1.0, 0.0),
        _row(0, 0, 3.0, 0.0),
        _row(1, 0, 10.0, 0.0),
        _row(1, 0, 12.0, 0.0),
    ]
    corrected, diagnostics = apply_itre_time_correction(
        rows,
        group_of_replica={0: 0, 1: 1},
        epoch_of_sample=[0, 0, 0, 0],
        cross_bias_fn=lambda g, b, cv: np.zeros(cv.shape[0]),
        n_epochs=1,
    )
    assert set(diagnostics) == {"0", "1"}
    by_replica: dict[int, list[float]] = {0: [], 1: []}
    for row in corrected:
        by_replica[row.replica_idx].append(row.explore_bias_kbt)
    # Each group's own offset makes its own mean exp-weight equal to 1.
    for values in by_replica.values():
        mass = float(np.mean(np.exp(np.asarray(values))))
        assert mass == pytest.approx(1.0, abs=1e-9)


def test_apply_correction_prefers_frozen_bias_when_present() -> None:
    row = ReplicaCVSample(
        replica_idx=0,
        mc_step=0,
        cv=(0.0,),
        explore_bias_kbt=999.0,
        frozen_bias_kbt=2.0,
        tempering_mode="mw",
    )
    corrected, _ = apply_itre_time_correction(
        [row],
        group_of_replica={0: 0},
        epoch_of_sample=[0],
        cross_bias_fn=lambda g, b, cv: np.zeros(cv.shape[0]),
        n_epochs=1,
    )
    (out,) = corrected
    assert out.explore_bias_kbt == pytest.approx(0.0, abs=1e-9)
    # Downstream pooling prefers frozen_bias_kbt when set; leaving the raw
    # frozen value would silently ignore the time correction.
    assert out.frozen_bias_kbt is None


def test_apply_correction_rejects_mismatched_epoch_length() -> None:
    rows = [_row(0, 0, 1.0, 0.0)]
    with pytest.raises(ValueError, match="epoch_of_sample"):
        apply_itre_time_correction(
            rows,
            group_of_replica={0: 0},
            epoch_of_sample=[0, 0],
            cross_bias_fn=lambda g, b, cv: np.zeros(cv.shape[0]),
            n_epochs=1,
        )


# --- group_bias_kbt_fn: adapting archived bias objects into a CrossBiasKbtFn


def _deposited_opes(
    kbt: float = 1.0, deposits: tuple[float, ...] = (-1.0, 0.0, 0.6, 1.3),
) -> TorchOPESBias:
    bias = TorchOPESBias(ndim=1, kbt=kbt, barrier=5.0, explore=True, pace=1, device="cpu")
    for cv in deposits:
        bias.update(torch.tensor([cv], dtype=torch.float64), mc_step=1)
    return bias


def test_group_bias_kbt_fn_evaluates_the_right_epoch_and_group() -> None:
    bias_g0_e0 = _deposited_opes(deposits=(-1.0, -0.6))
    bias_g1_e0 = _deposited_opes(deposits=(0.8, 1.1))
    bias_g0_e1 = _deposited_opes(deposits=(1.5, 1.8))
    fn = group_bias_kbt_fn([{0: bias_g0_e0, 1: bias_g1_e0}, {0: bias_g0_e1}])

    cv = np.array([-0.5, 0.2, 1.0])
    np.testing.assert_allclose(fn(0, 0, cv), fn(0, 0, cv))  # deterministic
    assert not np.allclose(fn(0, 0, cv), fn(1, 0, cv))  # different bias objects
    assert not np.allclose(fn(0, 0, cv), fn(0, 1, cv))  # different epochs


def test_group_bias_kbt_fn_rejects_unknown_epoch_or_group() -> None:
    fn = group_bias_kbt_fn([{0: _deposited_opes()}])
    with pytest.raises(KeyError, match="epoch"):
        fn(0, 5, np.array([0.0]))
    with pytest.raises(KeyError, match="group"):
        fn(7, 0, np.array([0.0]))


def test_apply_correction_empty_rows_returns_empty() -> None:
    corrected, diagnostics = apply_itre_time_correction(
        [],
        group_of_replica={},
        epoch_of_sample=[],
        cross_bias_fn=lambda g, b, cv: np.zeros(cv.shape[0]),
        n_epochs=1,
    )
    assert corrected == []
    assert diagnostics == {}
