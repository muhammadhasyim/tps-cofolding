"""Pricing a tempering ramp against a measured path geometry.

The ramp ``c(sigma)`` enters a score rung's cost only through
``Q = sum_k c_k^2 G_k``, where ``G_k = h_k |s_k|^2`` is the ramp-free geometry of
the base-law path. That factorization is what makes a single ``gamma = 1``
rollout enough to price every candidate profile: at ``gamma = 1`` the drift shift
``(gamma - 1) c h s`` vanishes identically, so the trajectory -- and hence every
``G_k`` -- does not depend on the ramp at all.

Given ``Q``, ``adjacent_score_rung_kl`` gives the per-rung divergence and the
swap acceptance follows in closed form, so a ladder can be sized without running
one.
"""

from __future__ import annotations

import math

import pytest
import torch

from tps_cofolding.evaluation.tps.tempering_ladder import adjacent_score_rung_kl
from tps_cofolding.evaluation.tps.tempering_ramp import (
    USABLE_ACCEPTANCE_BAND,
    RampProfile,
    effective_step_count,
    is_usable_acceptance,
    ladder_diagnostics,
    quadratic_for_ramp,
    ramp_coverage,
    swap_acceptance_from_kl,
)

OF3P_SIGMA_MAX = 2560.0


def _of3p_schedule(n: int = 200) -> list[float]:
    sigma_data, s_max, s_min, rho = 16.0, 160.0, 4e-4, 7.0
    out = [
        sigma_data
        * (
            s_max ** (1 / rho)
            + (i / n) * (s_min ** (1 / rho) - s_max ** (1 / rho))
        )
        ** rho
        for i in range(n + 1)
    ]
    out[-1] = 0.0
    return out


# --- the ramp itself ----------------------------------------------------------


def test_the_profile_spans_zero_to_one_across_the_schedule() -> None:
    sigmas = _of3p_schedule(200)
    c = RampProfile().values(sigmas)
    assert len(c) == 200
    assert c[0] == pytest.approx(0.0)
    assert c[-1] == pytest.approx(1.0)
    assert all(0.0 <= v <= 1.0 for v in c)


def test_the_profile_is_monotone_in_step_index() -> None:
    """``c`` may plateau at 0 or 1 but must never fall as sigma decreases."""
    sigmas = _of3p_schedule(200)
    c = RampProfile(power=2.0, sigma_max=160.0, sigma_min=4.0).values(sigmas)
    assert all(b >= a - 1e-12 for a, b in zip(c, c[1:]))


def test_a_zero_power_saturates_the_whole_interior() -> None:
    """The measurement trick: ``power=0`` makes ``c`` 1 wherever it is nonzero.

    A ``gamma=1`` rollout under this profile therefore records ``Q_k = G_k``
    directly, which is what the geometry file stores.
    """
    sigmas = _of3p_schedule(200)
    c = RampProfile(power=0.0).values(sigmas)
    assert c[0] == pytest.approx(0.0)
    assert all(v == pytest.approx(1.0) for v in c[1:])


def test_coverage_reports_the_default_of3p_ramp_as_negligible() -> None:
    coverage = ramp_coverage(_of3p_schedule(200), RampProfile())
    assert coverage.mean_c < 0.25
    assert coverage.fraction_above_tenth < 0.5


def test_a_raised_floor_improves_coverage_and_a_lowered_ceiling_harms_it() -> None:
    sigmas = _of3p_schedule(200)
    native = ramp_coverage(sigmas, RampProfile())
    floored = ramp_coverage(sigmas, RampProfile(sigma_min=4.0))
    capped = ramp_coverage(sigmas, RampProfile(sigma_max=160.0))
    assert capped.mean_c < native.mean_c < floored.mean_c
    assert floored.fraction_above_tenth > native.fraction_above_tenth


# --- pricing a profile against a measured geometry ----------------------------


def test_the_quadratic_is_the_ramp_weighted_geometry_sum() -> None:
    sigmas = [10.0, 5.0, 1.0]
    geometry = [2.0, 3.0]
    profile = RampProfile(power=0.0)
    c = profile.values(sigmas)
    expected = sum(ci * ci * gi for ci, gi in zip(c, geometry))
    assert quadratic_for_ramp(geometry, sigmas, profile) == pytest.approx(expected)


def test_a_zero_power_recovers_the_geometry_sum_over_the_interior() -> None:
    sigmas = _of3p_schedule(8)
    geometry = [float(i + 1) for i in range(8)]
    total = quadratic_for_ramp(geometry, sigmas, RampProfile(power=0.0))
    # Step 0 sits at the schedule top where c is exactly 0 under every
    # admissible profile, so it is excluded by construction rather than dropped.
    assert total == pytest.approx(sum(geometry[1:]))


def test_a_geometry_of_the_wrong_length_is_rejected() -> None:
    with pytest.raises(ValueError, match="geometry"):
        quadratic_for_ramp([1.0, 2.0], _of3p_schedule(8), RampProfile())


def test_raising_the_floor_raises_the_quadratic() -> None:
    """The whole point: more effective ``c`` means rungs that actually differ."""
    sigmas = _of3p_schedule(200)
    geometry = [1.0] * 200
    native = quadratic_for_ramp(geometry, sigmas, RampProfile())
    floored = quadratic_for_ramp(geometry, sigmas, RampProfile(sigma_min=4.0))
    assert floored > native


# --- is the Gaussian argument behind the acceptance model safe here? ----------


def test_equal_contributions_give_the_full_step_count() -> None:
    assert effective_step_count([2.0] * 50) == pytest.approx(50.0)


def test_one_dominant_step_collapses_the_effective_count() -> None:
    assert effective_step_count([1.0e6] + [1.0e-6] * 199) == pytest.approx(1.0, abs=1e-3)


def test_an_empty_or_all_zero_contribution_list_is_zero() -> None:
    assert effective_step_count([]) == 0.0
    assert effective_step_count([0.0, 0.0]) == 0.0


def test_a_negative_contribution_is_rejected() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        effective_step_count([1.0, -1.0])


def test_the_default_of3p_ramp_concentrates_the_statistic() -> None:
    """The suppressed ramp is also where the acceptance model is weakest.

    With ``c`` near zero over the first half and 1 at the end, ``Q = sum c^2 G``
    is carried by the tail alone. Raising the floor spreads it back out, so the
    concentration check reinforces the coverage criterion rather than opposing
    it -- there is no floor-versus-validity trade-off to balance here.
    """
    sigmas = _of3p_schedule(200)
    geometry = [1.0] * 200

    def _n_eff(floor: float | None) -> float:
        ramp = RampProfile(power=2.0, sigma_min=floor).values(sigmas)
        return effective_step_count([c * c * g for c, g in zip(ramp, geometry)])

    assert _n_eff(None) < 0.25 * len(geometry)
    assert _n_eff(None) < _n_eff(16.0) < _n_eff(160.0)


# --- acceptance ---------------------------------------------------------------


def test_swap_acceptance_matches_a_monte_carlo_of_the_real_swap_term() -> None:
    """Derive, do not assume.

    ``replica_exchange._tempering_swap_log_path`` evaluates
    ``W_i(X_i) + W_j(X_j) - W_i(X_j) - W_j(X_i)``. With ``c = 1`` on both rungs,
    ``log W_g = -(g-1)L + (g-1)^2 Q / 2`` per path, and the cross terms collapse
    to ``delta = (g_i - g_j)(L_j - L_i)`` once both paths share the same ``Q``.

    Under rung ``g`` the linear statistic is exactly ``L ~ N((g-1)Q, Q)``,
    because ``L = sum_k (r_k . d_k)/h_k`` with ``r_k = (g-1)d_k + sqrt(h_k) z_k``.
    Sampling that gives the acceptance without any Gaussian-limit hand-waving.
    """
    quadratic = 5.0e4
    generator = torch.Generator().manual_seed(20260911)
    for target_kl in (0.05, 0.25, 1.0, 3.0):
        delta_gamma = math.sqrt(2.0 * target_kl / quadratic)
        gamma_hot = 1.0 - delta_gamma
        n = 400_000
        linear_cold = torch.normal(
            mean=0.0,
            std=math.sqrt(quadratic),
            size=(n,),
            generator=generator,
            dtype=torch.float64,
        )
        linear_hot = torch.normal(
            mean=(gamma_hot - 1.0) * quadratic,
            std=math.sqrt(quadratic),
            size=(n,),
            generator=generator,
            dtype=torch.float64,
        )
        log_alpha = (1.0 - gamma_hot) * (linear_hot - linear_cold)
        empirical = float(torch.clamp(log_alpha.exp(), max=1.0).mean())
        predicted = swap_acceptance_from_kl(target_kl)
        assert empirical == pytest.approx(predicted, abs=5.0e-3)


def test_acceptance_is_one_for_a_degenerate_pair_and_falls_monotonically() -> None:
    assert swap_acceptance_from_kl(0.0) == pytest.approx(1.0)
    values = [swap_acceptance_from_kl(k) for k in (0.01, 0.1, 1.0, 4.0, 16.0)]
    assert all(b < a for a, b in zip(values, values[1:]))
    assert values[-1] < 0.01


def test_a_negative_divergence_is_rejected() -> None:
    with pytest.raises(ValueError, match="kl"):
        swap_acceptance_from_kl(-1.0)


# --- sizing a ladder ----------------------------------------------------------


def test_ladder_diagnostics_agree_with_the_shared_kl_helper() -> None:
    diag = ladder_diagnostics(quadratic=1.5e5, n_rungs=139, gamma_hot=0.5)
    assert diag.delta_gamma == pytest.approx(0.5 / 138.0)
    assert diag.per_rung_kl == pytest.approx(
        adjacent_score_rung_kl(1.0, 1.0 - diag.delta_gamma, 1.5e5),
    )
    assert diag.swap_acceptance == pytest.approx(
        swap_acceptance_from_kl(diag.per_rung_kl),
    )


def test_a_suppressed_ramp_drives_the_ladder_degenerate() -> None:
    """The failure mode the P3 gate exists to catch.

    Shrink ``Q`` by two decades at a fixed rung count and gamma span and every
    neighbour swap is accepted essentially for free -- the rungs have stopped
    being different laws.
    """
    healthy = ladder_diagnostics(quadratic=1.5e5, n_rungs=139, gamma_hot=0.5)
    suppressed = ladder_diagnostics(quadratic=1.5e3, n_rungs=139, gamma_hot=0.5)
    assert not is_usable_acceptance(suppressed.swap_acceptance)
    assert suppressed.swap_acceptance > USABLE_ACCEPTANCE_BAND[1]
    assert is_usable_acceptance(healthy.swap_acceptance)


def test_the_usable_band_brackets_the_one_nat_per_rung_target() -> None:
    """The band is derived from the KL target, not picked to fit a result."""
    assert is_usable_acceptance(swap_acceptance_from_kl(1.0))
    assert not is_usable_acceptance(swap_acceptance_from_kl(0.001))
    assert not is_usable_acceptance(swap_acceptance_from_kl(100.0))


def test_a_single_rung_ladder_has_no_neighbour_to_swap_with() -> None:
    diag = ladder_diagnostics(quadratic=1.5e5, n_rungs=1, gamma_hot=1.0)
    assert diag.delta_gamma == 0.0
    assert diag.per_rung_kl == 0.0
    assert diag.swap_acceptance == pytest.approx(1.0)


@pytest.mark.parametrize("bad_gamma", [0.0, -0.5, 1.5])
def test_an_unphysical_hot_end_is_rejected(bad_gamma: float) -> None:
    """A non-positive gamma reverses the drift; above 1 is not a hot rung."""
    with pytest.raises(ValueError, match="gamma_hot"):
        ladder_diagnostics(quadratic=1.5e5, n_rungs=139, gamma_hot=bad_gamma)
