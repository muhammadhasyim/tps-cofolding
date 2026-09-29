"""Ladders written in temperature factors, ``T = T0 / beta_scale``.

Neighbouring rungs whose drift shifts differ by ``ds`` differ in KL by
``0.5 ds^2 Q``, so a ladder of equal cost is uniform in the length
``dL = sqrt(Q / 2) |ds|``. The closed forms below are the two cases where
that integral can be done by hand.
"""

from __future__ import annotations

import math

import pytest

from tps_cofolding.evaluation.tps.tempering_ladder import (
    adjacent_temperature_rung_kl,
    plan_temperature_ladder,
    temperature_ladder_quadratic,
)
from tps_cofolding.evaluation.tps.tempering_theory import (
    bandpass_amplitude,
    harmonic_mode_temperature,
    karras_sigma_schedule,
    thermal_drift_shift,
)


def _flat(quadratic: float) -> list[tuple[float, float]]:
    """A measured table in which heating does not change ``Q``."""
    return [(1.0, quadratic), (0.8, quadratic), (0.5, quadratic)]


def test_drift_ladder_with_a_flat_cost_is_uniform_in_beta() -> None:
    quadratic, target, t_max = 2.0e4, 1.0, 1.0 / 0.7
    ladder = plan_temperature_ladder(t_max=t_max, quadratic=_flat(quadratic), target_kl=target)
    spacing = math.sqrt(8.0 * target / quadratic)
    assert len(ladder) == 1 + math.ceil(0.3 / spacing)
    assert ladder[0] == 1.0
    assert ladder[-1] == pytest.approx(0.7)
    steps = [a - b for a, b in zip(ladder, ladder[1:])]
    assert steps == pytest.approx([steps[0]] * len(steps), rel=1e-6)
    assert steps[0] <= spacing


def test_a_base_rung_cost_is_taken_to_grow_with_temperature() -> None:
    """The drift direction is the state itself, which is hotter by 1 / beta:
    ``Q(beta) = Q1 / beta``, and the ladder is uniform in ``sqrt(beta)``."""
    quadratic, target, beta_hot = 2.0e4, 1.0, 0.6
    ladder = plan_temperature_ladder(t_max=1.0 / beta_hot, quadratic=quadratic, target_kl=target)
    roots = [math.sqrt(beta) for beta in ladder]
    steps = [a - b for a, b in zip(roots, roots[1:])]
    assert steps == pytest.approx([steps[0]] * len(steps), rel=1e-4)
    length = (1.0 - math.sqrt(beta_hot)) * math.sqrt(quadratic / 2.0)
    assert len(ladder) == 1 + math.ceil(length / math.sqrt(target))
    # More rungs than the flat estimate: the hot end costs more.
    assert len(ladder) > len(
        plan_temperature_ladder(t_max=1.0 / beta_hot, quadratic=_flat(quadratic)),
    )


def test_every_neighbour_costs_the_target() -> None:
    quadratic, target = 5.0e4, 0.92
    ladder = plan_temperature_ladder(t_max=1.6, quadratic=quadratic, target_kl=target)
    for cold, hot in zip(ladder, ladder[1:]):
        cost = adjacent_temperature_rung_kl(cold, hot, quadratic)
        assert cost <= target * 1.001
        assert cost == pytest.approx(target, rel=0.05)


def test_growth_law_of_the_drift_direction_is_the_harmonic_one() -> None:
    sigmas = karras_sigma_schedule(
        200, sigma_max=160.0, sigma_min=1e-4, sigma_data=16.0, rho=7.0,
    )
    base = harmonic_mode_temperature(sigmas, 1e-4, shift=0.0).path_quadratic
    for beta in (0.9, 0.7, 0.5):
        hot = harmonic_mode_temperature(
            sigmas, 1e-4, shift=thermal_drift_shift(beta),
        ).path_quadratic
        law = temperature_ladder_quadratic(beta, base)
        # The sampler starts at nominal temperature and warms up over the
        # first noise levels, so the law is an upper estimate.
        assert hot <= law
        assert law == pytest.approx(hot, rel=0.07)


def test_growth_law_of_the_bandpass_direction_is_the_harmonic_one() -> None:
    sigmas = karras_sigma_schedule(
        200, sigma_max=160.0, sigma_min=1e-4, sigma_data=16.0, rho=7.0,
    )
    base = harmonic_mode_temperature(
        sigmas, 1.0, shift=0.0, direction="bandpass",
    ).path_quadratic
    assert base == pytest.approx(0.5, rel=0.05)
    for beta in (0.9, 0.7, 0.5):
        hot = harmonic_mode_temperature(
            sigmas, 1.0, shift=-bandpass_amplitude(beta), direction="bandpass",
        ).path_quadratic
        assert temperature_ladder_quadratic(beta, base, direction="bandpass") == pytest.approx(
            hot, rel=0.03,
        )


def test_bandpass_ladder_with_a_flat_cost_is_uniform_in_amplitude() -> None:
    quadratic, target, beta_hot = 3.0e3, 1.0, 0.7
    ladder = plan_temperature_ladder(
        t_max=1.0 / beta_hot, quadratic=_flat(quadratic), target_kl=target,
        direction="bandpass",
    )
    amplitudes = [bandpass_amplitude(beta) for beta in ladder]
    steps = [b - a for a, b in zip(amplitudes, amplitudes[1:])]
    assert steps == pytest.approx([steps[0]] * len(steps), rel=1e-3)
    spacing = math.sqrt(2.0 * target / quadratic)
    assert len(ladder) == 1 + math.ceil(bandpass_amplitude(beta_hot) / spacing)
    assert ladder[-1] == pytest.approx(beta_hot)


def test_a_measured_table_is_followed_between_its_points() -> None:
    # Q four times larger below beta = 0.8: rungs sit twice as close there.
    table = [(1.0, 1.0e4), (0.8, 1.0e4), (0.7999, 4.0e4), (0.6, 4.0e4)]
    ladder = plan_temperature_ladder(t_max=1.0 / 0.6, quadratic=table, target_kl=1.0)
    warm = [a - b for a, b in zip(ladder, ladder[1:]) if a <= 1.0 and b >= 0.81]
    hot = [a - b for a, b in zip(ladder, ladder[1:]) if a <= 0.79]
    assert warm and hot
    assert sum(warm) / len(warm) == pytest.approx(2.0 * sum(hot) / len(hot), rel=0.02)


def test_a_measured_table_has_to_reach_the_hot_end() -> None:
    with pytest.raises(ValueError, match="measured"):
        plan_temperature_ladder(t_max=2.0, quadratic=[(1.0, 1.0e4), (0.7, 1.2e4)])


def test_a_given_rung_count_spreads_the_cost_evenly() -> None:
    quadratic = 2.0e4
    ladder = plan_temperature_ladder(t_max=1.0 / 0.7, quadratic=quadratic, n_rungs=9)
    assert len(ladder) == 9
    assert ladder[0] == 1.0 and ladder[-1] == pytest.approx(0.7)
    costs = [adjacent_temperature_rung_kl(a, b, quadratic) for a, b in zip(ladder, ladder[1:])]
    assert costs == pytest.approx([costs[0]] * len(costs), rel=0.05)


def test_a_cooling_ladder_runs_the_other_way() -> None:
    ladder = plan_temperature_ladder(t_max=0.8, quadratic=2.0e4)
    assert ladder[0] == 1.0
    assert ladder[-1] == pytest.approx(1.25)
    assert list(ladder) == sorted(ladder)


def test_noise_scale_enters_through_the_shift() -> None:
    # s = (c^2 beta - 1) / 2: the same beta span is c^2 times the shift span.
    narrow = plan_temperature_ladder(t_max=1.0 / 0.7, quadratic=_flat(2.0e4))
    wide = plan_temperature_ladder(t_max=1.0 / 0.7, quadratic=_flat(2.0e4), noise_scale=1.2)
    assert len(wide) - 1 == pytest.approx(1.44 * (len(narrow) - 1), abs=1.0)


def test_t_max_of_one_is_a_single_rung() -> None:
    assert plan_temperature_ladder(t_max=1.0, quadratic=2.0e4) == (1.0,)


def test_planner_rejects_nonsense_inputs() -> None:
    with pytest.raises(ValueError, match="t_max"):
        plan_temperature_ladder(t_max=0.0, quadratic=1.0e4)
    with pytest.raises(ValueError, match="quadratic"):
        plan_temperature_ladder(t_max=1.4, quadratic=0.0)
    with pytest.raises(ValueError, match="quadratic"):
        plan_temperature_ladder(t_max=1.4, quadratic=[(1.0, 1.0e4), (0.7, -1.0)])
    with pytest.raises(ValueError, match="target_kl"):
        plan_temperature_ladder(t_max=1.4, quadratic=1.0e4, target_kl=0.0)
    with pytest.raises(ValueError, match="n_rungs"):
        plan_temperature_ladder(t_max=1.4, quadratic=1.0e4, n_rungs=1)
    with pytest.raises(ValueError, match="direction"):
        plan_temperature_ladder(t_max=1.4, quadratic=1.0e4, direction="sideways")
    with pytest.raises(ValueError, match="noise_scale"):
        plan_temperature_ladder(
            t_max=1.4, quadratic=1.0e4, direction="bandpass", noise_scale=1.1,
        )
