"""Checks a short replica-exchange run of a thermal ladder has to pass.

Swap log-ratios are drawn from the law two fixed-variance rungs give them,
``delta ~ N(-2 KL, 4 KL)``, so the measured acceptance has a known answer.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from tps_cofolding.evaluation.tps.tempering_ramp import swap_acceptance_from_kl
from tps_cofolding.evaluation.tps.tempering_theory import thermal_drift_multiplier
from tps_cofolding.evaluation.tps.thermal_ladder_validation import (
    base_rung_agreement,
    gate_swap_acceptance,
    pair_swap_statistics,
    predicted_swap_acceptance,
    rung_quadratics,
)


def _events(rng: np.random.Generator, pair: tuple[int, int], kl: float, n: int) -> list[dict]:
    delta = rng.normal(-2.0 * kl, math.sqrt(4.0 * kl), size=n)
    accepted = rng.uniform(size=n) < np.minimum(1.0, np.exp(delta))
    return [
        {
            "step": i,
            "replica_pair": (pair[0] + 7, pair[1] + 7),
            "rung_pair": pair,
            "accepted": bool(a),
            "move": "exchange",
            "log_ratio": float(d),
        }
        for i, (d, a) in enumerate(zip(delta, accepted))
    ]


def _ladder(betas: tuple[float, ...]) -> list[dict]:
    return [
        {"replica_idx": i, "gamma": thermal_drift_multiplier(b), "c": 1.0, "beta_scale": b}
        for i, b in enumerate(betas)
    ]


def test_pair_statistics_recover_the_acceptance_of_each_pair() -> None:
    rng = np.random.default_rng(3)
    events = _events(rng, (0, 1), 0.5, 4000) + _events(rng, (1, 2), 1.5, 4000)
    events.append({"step": 1, "replica": 0, "accepted": True, "move": "pcn", "log_ratio": 0.0})
    stats = pair_swap_statistics(events)
    assert set(stats) == {(0, 1), (1, 2)}
    for pair, kl in (((0, 1), 0.5), ((1, 2), 1.5)):
        assert stats[pair]["attempts"] == 4000
        assert stats[pair]["accepted_fraction"] == pytest.approx(
            swap_acceptance_from_kl(kl), abs=0.03,
        )
        # The mean acceptance probability is the same number with less noise.
        assert stats[pair]["mean_acceptance"] == pytest.approx(
            swap_acceptance_from_kl(kl), abs=0.015,
        )


def test_pairs_are_rungs_even_when_only_slots_were_recorded() -> None:
    events = [
        {"replica_pair": (2, 3), "accepted": True, "move": "exchange", "log_ratio": 0.1},
        {"replica_pair": (3, 2), "accepted": False, "move": "exchange", "log_ratio": -3.0},
    ]
    stats = pair_swap_statistics(events, slot_rungs=(0, 0, 0, 1, 2))
    assert set(stats) == {(0, 1)}
    assert stats[(0, 1)]["attempts"] == 2
    # Two walkers of one group exchanging is not a swap between rungs.
    same = [{"replica_pair": (0, 1), "accepted": True, "move": "exchange", "log_ratio": 0.0}]
    assert pair_swap_statistics(same, slot_rungs=(0, 0, 0, 1, 2)) == {}


def test_rung_quadratics_average_the_recorded_paths() -> None:
    samples = [
        {"replica_idx": 0, "path_score_quadratic": 100.0},
        {"replica_idx": 0, "path_score_quadratic": 120.0},
        {"replica_idx": 1, "path_score_quadratic": 150.0},
        {"replica_idx": 1, "path_score_quadratic": None},
    ]
    assert rung_quadratics(samples) == {0: 110.0, 1: 150.0}


def test_predicted_acceptance_follows_the_shift_gap_and_the_mean_cost() -> None:
    ladder = _ladder((1.0, 0.96, 0.9))
    predicted = predicted_swap_acceptance(ladder, {0: 2000.0, 1: 2200.0, 2: 2600.0})
    # Thermal drift rungs at c = 1: ds = dbeta / 2.
    assert predicted[(0, 1)]["kl"] == pytest.approx(0.5 * 0.02**2 * 2100.0)
    assert predicted[(1, 2)]["kl"] == pytest.approx(0.5 * 0.03**2 * 2400.0)
    for pair in predicted:
        assert predicted[pair]["acceptance"] == pytest.approx(
            swap_acceptance_from_kl(predicted[pair]["kl"]),
        )


def test_swap_gate_passes_a_ladder_that_behaves_as_planned() -> None:
    rng = np.random.default_rng(4)
    measured = pair_swap_statistics(
        _events(rng, (0, 1), 0.9, 3000) + _events(rng, (1, 2), 1.1, 3000),
    )
    predicted = {
        (0, 1): {"kl": 0.9, "acceptance": swap_acceptance_from_kl(0.9)},
        (1, 2): {"kl": 1.1, "acceptance": swap_acceptance_from_kl(1.1)},
    }
    gate = gate_swap_acceptance(measured, predicted)
    assert gate["passed"] is True
    assert gate["worst_gap"] < 0.05


def test_swap_gate_fails_on_a_pair_that_never_swaps() -> None:
    rng = np.random.default_rng(5)
    measured = pair_swap_statistics(
        _events(rng, (0, 1), 1.0, 3000) + _events(rng, (1, 2), 6.0, 3000),
    )
    predicted = {
        (0, 1): {"kl": 1.0, "acceptance": swap_acceptance_from_kl(1.0)},
        (1, 2): {"kl": 6.0, "acceptance": swap_acceptance_from_kl(6.0)},
    }
    gate = gate_swap_acceptance(measured, predicted)
    assert gate["passed"] is False
    assert gate["out_of_band"] == [(1, 2)]
    assert gate["off_prediction"] == []


def test_swap_gate_fails_when_the_weights_do_not_describe_the_sampler() -> None:
    # Swaps accepted far more often than the rungs' cost allows.
    rng = np.random.default_rng(6)
    measured = pair_swap_statistics(_events(rng, (0, 1), 0.2, 3000))
    predicted = {(0, 1): {"kl": 1.2, "acceptance": swap_acceptance_from_kl(1.2)}}
    gate = gate_swap_acceptance(measured, predicted)
    assert gate["passed"] is False
    assert gate["off_prediction"] == [(0, 1)]
    assert gate["worst_gap"] == pytest.approx(
        swap_acceptance_from_kl(0.2) - swap_acceptance_from_kl(1.2), abs=0.03,
    )


def test_swap_gate_is_not_measured_without_attempts() -> None:
    gate = gate_swap_acceptance({}, {(0, 1): {"kl": 1.0, "acceptance": 0.3}})
    assert gate["passed"] is None


def test_base_rung_agrees_with_a_reference_drawn_from_the_same_law() -> None:
    rng = np.random.default_rng(7)
    a = rng.normal(size=(3000, 2)) * [1.0, 0.3] + [6.0, 2.7]
    b = rng.normal(size=(2500, 2)) * [1.0, 0.3] + [6.0, 2.7]
    result = base_rung_agreement(a, b, names=("d1", "d2"))
    assert result["passed"] is True
    assert [row["cv"] for row in result["cvs"]] == ["d1", "d2"]
    assert result["level_per_test"] == pytest.approx(0.01 / 4)
    for row in result["cvs"]:
        assert row["p_value"] > result["level_per_test"]
        assert row["scale_p_value"] > result["level_per_test"]
        assert row["variance_ratio"] == pytest.approx(1.0, abs=0.12)
    assert result["n_samples"] == [3000, 2500]


def test_base_rung_disagrees_when_heat_leaks_into_it() -> None:
    """A base rung 15% too wide is what inexact swaps would leave behind. The
    distribution test alone does not see it at this sample size; the scale
    test does."""
    rng = np.random.default_rng(8)
    a = rng.normal(size=(3000, 2)) * [1.15, 1.0]
    b = rng.normal(size=(3000, 2))
    result = base_rung_agreement(a, b, names=("d1", "d2"))
    assert result["passed"] is False
    leaked, clean = result["cvs"]
    assert leaked["passed"] is False
    assert leaked["scale_p_value"] < result["level_per_test"]
    assert leaked["variance_ratio"] == pytest.approx(1.15**2, rel=0.08)
    assert clean["passed"] is True


def test_base_rung_disagrees_when_a_basin_is_missing() -> None:
    rng = np.random.default_rng(9)
    two_basins = np.concatenate(
        [rng.normal(0.0, 0.3, size=(1500, 1)), rng.normal(3.0, 0.3, size=(1500, 1))],
    )
    one_basin = rng.normal(0.0, 0.3, size=(3000, 1))
    result = base_rung_agreement(one_basin, two_basins, names=("d1",))
    assert result["passed"] is False
    assert result["cvs"][0]["p_value"] < result["level_per_test"]


def test_base_rung_agreement_needs_samples_and_matching_columns() -> None:
    assert base_rung_agreement(np.zeros((0, 2)), np.zeros((5, 2)), names=("a", "b"))[
        "passed"
    ] is None
    with pytest.raises(ValueError, match="columns"):
        base_rung_agreement(np.zeros((5, 3)), np.zeros((5, 2)), names=("a", "b"))


def test_predicted_acceptance_counts_the_variance_channel_of_a_noise_ladder() -> None:
    """Rungs that differ in noise scale pay ``D/2 (rho - 1 - ln rho)`` per path too."""
    import math

    ladder = [
        {"replica_idx": 0, "gamma": 1.0, "c": 1.0},
        {"replica_idx": 1, "gamma": 1.0 / 1.0201, "c": 1.01},
    ]
    dof = {0: 3000.0 * 150, 1: 3000.0 * 150}  # total noisy dof per path
    predicted = predicted_swap_acceptance(ladder, {0: 0.0, 1: 0.0}, noise_dof=dof)
    rho = 1.01**2
    kl = 0.5 * 3000.0 * 150 * (rho - 1.0 - math.log(rho))
    assert predicted[(0, 1)]["kl"] == pytest.approx(kl, rel=1e-9)
    assert 0.0 < predicted[(0, 1)]["acceptance"] < 1.0
    # without the dof the variance channel cannot be priced: refuse rather than under-predict
    with pytest.raises(ValueError, match="noise_dof"):
        predicted_swap_acceptance(ladder, {0: 0.0, 1: 0.0})


def test_rung_noise_dof_reads_the_recorded_path_dof() -> None:
    from tps_cofolding.evaluation.tps.thermal_ladder_validation import rung_noise_dof

    samples = [
        {"replica_idx": 0, "path_noise_dof": 900.0},
        {"replica_idx": 0, "path_noise_dof": 900.0},
        {"replica_idx": 1, "path_noise_dof": 900.0},
        {"replica_idx": 1},
    ]
    assert rung_noise_dof(samples) == {0: 900.0, 1: 900.0}
