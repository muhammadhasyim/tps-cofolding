"""Cost model for a joint ``(gamma, c)`` rung and the ladder it implies.

The closed forms in :mod:`tps_cofolding.evaluation.tps.tempering_ladder` are
checked against Monte Carlo draws from the tempered churn law rather than
against themselves: ``KL`` must be minus the mean realised ``log W``, and the
variance must be the variance of the same sample.
"""

from __future__ import annotations

import math

import pytest
import torch

from tps_cofolding.evaluation.tps.kernel import TPSPath
from tps_cofolding.evaluation.tps.tempering_ladder import (
    adjacent_rung_kl,
    adjacent_score_rung_kl,
    effective_sample_fraction,
    estimate_log_weight_variance,
    estimate_tempering_kl,
    max_replica_for_path_penalty,
    n_rungs_for_score_span,
    path_penalty_kl_from_r0,
    plan_score_ladder,
    plan_tempering_ladder,
    score_rung_delta_gamma,
    tempering_kl,
)
from tps_cofolding.physics.tilt import drift_shift_scale, log_rn_increment_joint

_SEED = 20260813


def _monte_carlo_log_weights(
    *,
    n_atoms: int,
    score_scale: float,
    noise_scale: float,
    n_draws: int = 40_000,
    h: float = 0.37,
) -> torch.Tensor:
    """Realised ``log W`` for draws from ``N(s d, c^2 h I)``."""
    generator = torch.Generator(device="cpu").manual_seed(_SEED)
    d = torch.randn(1, n_atoms, 3, generator=generator, dtype=torch.float64)
    d = d / d.norm() * 0.8 * math.sqrt(h)
    shift = drift_shift_scale(score_scale=score_scale, noise_scale=noise_scale)
    z = torch.randn(n_draws, n_atoms, 3, generator=generator, dtype=torch.float64)
    eta = shift * d + noise_scale * math.sqrt(h) * z
    return log_rn_increment_joint(
        eta,
        d.expand_as(eta),
        h,
        score_scale=score_scale,
        noise_scale=noise_scale,
        dof=3.0 * n_atoms,
    )


def _stats_of(n_atoms: int, h: float = 0.37) -> tuple[float, float]:
    """The ``(D, Q)`` matching :func:`_monte_carlo_log_weights`."""
    generator = torch.Generator(device="cpu").manual_seed(_SEED)
    d = torch.randn(1, n_atoms, 3, generator=generator, dtype=torch.float64)
    d = d / d.norm() * 0.8 * math.sqrt(h)
    return 3.0 * n_atoms, float((d * d).sum().item()) / h


@pytest.mark.parametrize(
    ("gamma", "c"),
    [(1.0, 1.02), (1.0 / 1.02**2, 1.02), (0.9, 1.0), (0.85, 1.03), (1.1, 0.98)],
)
def test_kl_is_minus_the_mean_realised_log_weight(gamma: float, c: float) -> None:
    n_atoms = 20
    log_w = _monte_carlo_log_weights(n_atoms=n_atoms, score_scale=gamma, noise_scale=c)
    dof, quadratic = _stats_of(n_atoms)
    predicted = tempering_kl(dof, quadratic, score_scale=gamma, noise_scale=c)

    assert predicted > 0.0
    measured = -float(log_w.mean().item())
    standard_error = float(log_w.std().item()) / math.sqrt(log_w.numel())
    assert measured == pytest.approx(predicted, abs=5.0 * standard_error + 1e-9)


@pytest.mark.parametrize(("gamma", "c"), [(1.0, 1.02), (0.85, 1.03), (0.9, 1.0)])
def test_log_weight_variance_matches_the_sampled_spread(gamma: float, c: float) -> None:
    n_atoms = 20
    log_w = _monte_carlo_log_weights(n_atoms=n_atoms, score_scale=gamma, noise_scale=c)
    dof, quadratic = _stats_of(n_atoms)
    path = _path_with(dof, quadratic)

    predicted = estimate_log_weight_variance(path, score_scale=gamma, noise_scale=c)
    measured = float(log_w.var().item())
    assert measured == pytest.approx(predicted, rel=0.05)


def _path_with(dof: float, quadratic: float) -> TPSPath:
    """A one-step path carrying the given summed statistics."""
    return TPSPath(
        trajectory=torch.zeros(2, 1, 4, 3),
        sigmas=torch.tensor([1.0, 0.0]),
        step_score_linear=torch.zeros(1, dtype=torch.float64),
        step_score_quadratic=torch.tensor([quadratic], dtype=torch.float64),
        step_eps_quadratic=torch.tensor([dof], dtype=torch.float64),
        step_noise_dof=torch.tensor([dof], dtype=torch.float64),
    )


def test_untempered_rung_is_free() -> None:
    path = _path_with(12.0, 3.0)
    assert estimate_tempering_kl(path, score_scale=1.0, noise_scale=1.0) == 0.0
    assert estimate_log_weight_variance(path, score_scale=1.0, noise_scale=1.0) == 0.0
    assert effective_sample_fraction(0.0) == 1.0


def test_variance_cost_is_extensive_but_drift_cost_is_not() -> None:
    """The point of the ladder helper: ``c`` pays per degree of freedom."""
    small = _path_with(30.0, 3.0)
    large = _path_with(3000.0, 3.0)
    c = 1.01
    assert estimate_tempering_kl(large, score_scale=1.0 / (c * c), noise_scale=c) == (
        pytest.approx(
            100.0 * estimate_tempering_kl(small, score_scale=1.0 / (c * c), noise_scale=c),
        )
    )
    # A fixed-variance rung's cost depends on Q alone, which the system size
    # only enters through the score, not through a factor of D.
    assert estimate_tempering_kl(large, score_scale=0.9) == estimate_tempering_kl(
        small, score_scale=0.9,
    )


def test_small_offset_kl_matches_the_rule_of_thumb() -> None:
    """``KL ~= D (c-1)^2`` is the approximation the ladder spacing is argued from."""
    dof = 3000.0 * 50
    for c in (1.0005, 1.001, 1.002):
        exact = tempering_kl(dof, score_scale=1.0 / (c * c), noise_scale=c)
        assert exact == pytest.approx(dof * (c - 1.0) ** 2, rel=2e-3)


def test_kl_requires_the_statistics_it_uses() -> None:
    bare = TPSPath(
        trajectory=torch.zeros(2, 1, 4, 3),
        sigmas=torch.tensor([1.0, 0.0]),
    )
    assert estimate_tempering_kl(bare) == 0.0
    with pytest.raises(RuntimeError, match="step_noise_dof"):
        estimate_tempering_kl(bare, score_scale=1.0, noise_scale=1.02)
    with pytest.raises(RuntimeError, match="step_score_quadratic"):
        estimate_tempering_kl(bare, score_scale=0.9)


# --- ladder planning ----------------------------------------------------


def test_planned_ladder_hits_the_target_kl_between_neighbours() -> None:
    n_churn, dof, target = 50, 3000.0, 1.0
    ladder = plan_tempering_ladder(
        n_churn=n_churn, dof=dof, target_kl=target, n_rungs=6,
    )
    assert ladder[0] == 1.0
    assert list(ladder) == sorted(ladder)
    for lo, hi in zip(ladder, ladder[1:], strict=False):
        assert adjacent_rung_kl(lo, hi, n_churn=n_churn, dof=dof) == pytest.approx(
            target, rel=1e-9,
        )


def test_planned_spacing_follows_the_inverse_square_root_law() -> None:
    """``c - 1 ~ (n_churn D)^-1/2``: quadrupling the system halves the spacing."""
    base = plan_tempering_ladder(n_churn=50, dof=3000.0, n_rungs=2)[1]
    bigger = plan_tempering_ladder(n_churn=50, dof=12_000.0, n_rungs=2)[1]
    assert math.sqrt(bigger) - 1.0 == pytest.approx(
        0.5 * (math.sqrt(base) - 1.0), rel=1e-2,
    )
    # The concrete number the docs quote for a 1000-atom system.
    assert math.sqrt(base) - 1.0 == pytest.approx(0.0026, abs=2e-4)


def test_tighter_budget_gives_a_tighter_ladder() -> None:
    loose = plan_tempering_ladder(n_churn=50, dof=3000.0, target_kl=1.0, n_rungs=2)
    tight = plan_tempering_ladder(n_churn=50, dof=3000.0, target_kl=0.25, n_rungs=2)
    assert tight[1] < loose[1]
    assert tight[1] - 1.0 == pytest.approx(0.5 * (loose[1] - 1.0), rel=1e-2)


def test_planner_rejects_nonsense_inputs() -> None:
    with pytest.raises(ValueError, match="n_churn"):
        plan_tempering_ladder(n_churn=0, dof=3000.0)
    with pytest.raises(ValueError, match="dof"):
        plan_tempering_ladder(n_churn=10, dof=0.0)
    with pytest.raises(ValueError, match="target_kl"):
        plan_tempering_ladder(n_churn=10, dof=3000.0, target_kl=0.0)
    with pytest.raises(ValueError, match="n_rungs"):
        plan_tempering_ladder(n_churn=10, dof=3000.0, n_rungs=0)


def test_effective_sample_fraction_collapses_with_a_wide_ladder() -> None:
    dof = 3000.0 * 50
    c_safe = math.sqrt(plan_tempering_ladder(n_churn=50, dof=3000.0, n_rungs=2)[1])
    path = _path_with(dof, 0.0)
    safe = effective_sample_fraction(
        estimate_log_weight_variance(path, score_scale=1.0 / c_safe**2, noise_scale=c_safe),
    )
    reckless = effective_sample_fraction(
        estimate_log_weight_variance(path, score_scale=1.0 / 1.02**2, noise_scale=1.02),
    )
    assert safe > 0.1
    assert reckless < 1e-20


# --- score-tempering ladder (fixed variance, drift tilt) ----------------


def test_adjacent_score_kl_is_half_delta_gamma_squared_q() -> None:
    quadratic = 2.0e5
    assert adjacent_score_rung_kl(1.0, 0.99, quadratic) == pytest.approx(
        0.5 * (0.01**2) * quadratic,
    )


def test_hot48_mek1_spacing_is_several_nats() -> None:
    """48 linear rungs 1.0 -> 0.45 at the live MEK1 Q cannot mix.

    Local ``mek1_route_a_hot48`` stored ``path_score_quadratic`` of
    ~1.8e5 (cold) to ~3e5 (hot). Adjacent ``Δγ = 0.55/47`` then costs
    ~14 nats, which is why that cell sat at 0 accepted swaps through
    round 90.
    """
    delta = 0.55 / 47.0
    cold = adjacent_score_rung_kl(1.0, 1.0 - delta, 1.8e5)
    hot = adjacent_score_rung_kl(0.45 + delta, 0.45, 3.0e5)
    assert cold == pytest.approx(12.3, abs=0.3)
    assert hot == pytest.approx(20.5, abs=0.3)
    assert math.exp(-hot) < 1e-8


def test_planned_score_ladder_hits_the_target_kl() -> None:
    quadratic, target = 3.0e5, 1.0
    ladder = plan_score_ladder(
        quadratic=quadratic, target_kl=target, gamma_hot=0.45,
    )
    assert ladder[0] == pytest.approx(1.0)
    assert ladder[-1] == pytest.approx(0.45)
    assert len(ladder) == n_rungs_for_score_span(
        gamma_hot=0.45, quadratic=quadratic, target_kl=target,
    )
    for lo, hi in zip(ladder, ladder[1:], strict=False):
        assert adjacent_score_rung_kl(lo, hi, quadratic) <= target + 1e-9
        assert adjacent_score_rung_kl(lo, hi, quadratic) == pytest.approx(
            target, rel=0.02,
        )


def test_score_delta_gamma_follows_inverse_sqrt_q() -> None:
    loose = score_rung_delta_gamma(quadratic=1.0e5, target_kl=1.0)
    tight = score_rung_delta_gamma(quadratic=4.0e5, target_kl=1.0)
    assert tight == pytest.approx(0.5 * loose)
    assert loose == pytest.approx(math.sqrt(2.0e-5))


def test_n_rungs_only_pushes_the_hot_end_to_the_budget() -> None:
    ladder = plan_score_ladder(quadratic=3.0e5, target_kl=1.0, n_rungs=11)
    assert len(ladder) == 11
    assert ladder[0] == pytest.approx(1.0)
    expected_hot = 1.0 - 10.0 * score_rung_delta_gamma(quadratic=3.0e5, target_kl=1.0)
    assert ladder[-1] == pytest.approx(expected_hot)
    assert adjacent_score_rung_kl(ladder[0], ladder[1], 3.0e5) == pytest.approx(1.0)


def test_max_replica_for_path_penalty_matches_class_ladder_budget() -> None:
    chignolin = plan_score_ladder(quadratic=8.026e3, target_kl=1.0, gamma_hot=0.85)
    assert max_replica_for_path_penalty(chignolin, quadratic=8.026e3, max_penalty_kl=2.0) == 1

    cryptic = plan_score_ladder(quadratic=2.811e5, target_kl=1.0, gamma_hot=0.85)
    assert max_replica_for_path_penalty(cryptic, quadratic=2.811e5, max_penalty_kl=2.0) == 1
    assert path_penalty_kl_from_r0(gamma=float(cryptic[4]), quadratic=2.811e5) > 2.0


def test_score_planner_rejects_nonsense_inputs() -> None:
    with pytest.raises(ValueError, match="n_rungs, gamma_hot"):
        plan_score_ladder(quadratic=1.0e5)
    with pytest.raises(ValueError, match="quadratic"):
        score_rung_delta_gamma(quadratic=0.0, target_kl=1.0)
    with pytest.raises(ValueError, match="gamma_hot"):
        n_rungs_for_score_span(gamma_hot=0.0, quadratic=1.0e5)
    with pytest.raises(ValueError, match="n_rungs"):
        plan_score_ladder(quadratic=1.0e5, n_rungs=1)
