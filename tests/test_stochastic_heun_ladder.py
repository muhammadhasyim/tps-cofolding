"""Unit tests for stochastic-Heun score ladders."""

from __future__ import annotations

import pytest

from tps_cofolding.evaluation.tps.replica_config import ReplicaExchangeConfig
from tps_cofolding.evaluation.tps.stochastic_heun_ladder import (
    DEFAULT_GAMMA_HOT,
    choose_gamma_hot,
    choose_gamma_hot_from_live_span,
    choose_t_max_from_melting,
    kl_score_ladder_replica_block,
    linear_score_ladder,
    score_ladder_replica_block,
    thermal_adjoint_block,
    thermal_ladder_replica_block,
)
from tps_cofolding.evaluation.tps.studies._kernel_build import (
    resolve_tempering_direction,
    resolve_tempering_gate,
    resolve_tilt_placement,
)
from tps_cofolding.evaluation.tps.tempering_ladder import plan_temperature_ladder
from tps_cofolding.evaluation.tps.tempering_theory import (
    bandpass_amplitude,
    thermal_drift_multiplier,
)


def test_linear_score_ladder_endpoints() -> None:
    gammas = linear_score_ladder(gamma_hot=0.5, n_rungs=10)
    assert len(gammas) == 10
    assert gammas[0] == pytest.approx(1.0)
    assert gammas[-1] == pytest.approx(0.5)
    assert all(gammas[i] >= gammas[i + 1] for i in range(9))


def test_linear_score_ladder_rejects_bad_hot() -> None:
    with pytest.raises(ValueError, match="gamma_hot"):
        linear_score_ladder(gamma_hot=0.0)
    with pytest.raises(ValueError, match="n_rungs"):
        linear_score_ladder(gamma_hot=0.5, n_rungs=1)


def test_replica_block_is_score_tempering_c_fixed() -> None:
    block = score_ladder_replica_block(gamma_hot=0.6, n_rungs=5)
    assert block["mode"] == "score_tempering"
    assert len(block["configs"]) == 5
    assert all("noise_scale" not in c for c in block["configs"])
    assert block["configs"][0]["score_scale"] == pytest.approx(1.0)
    assert block["configs"][-1]["score_scale"] == pytest.approx(0.6)


def test_choose_gamma_hot_prefers_lowest_eligible() -> None:
    rows = [
        {"score_scale": 1.0, "grid_coverage_fraction": 1.0, "grid_bin_occupancy": 0.01},
        {"score_scale": 0.5, "grid_coverage_fraction": 0.7, "grid_bin_occupancy": 0.04},
        {"score_scale": 0.3, "grid_coverage_fraction": 0.2, "grid_bin_occupancy": 0.08},
    ]
    assert choose_gamma_hot(rows, min_coverage=0.5) == pytest.approx(0.5)


def test_default_gamma_hot_stays_above_heun_explosion_cliff() -> None:
    """Chignolin stochastic Heun exploded for γ ≲ 0.78; keep a margin."""
    assert DEFAULT_GAMMA_HOT == pytest.approx(0.85)
    gammas = linear_score_ladder(gamma_hot=DEFAULT_GAMMA_HOT, n_rungs=10)
    assert gammas[-1] == pytest.approx(0.85)
    assert min(gammas) >= 0.85


def test_choose_gamma_hot_from_live_span_uses_chignolin_monitor_cliff() -> None:
    # Max |CV| (Å) seen on the exploding 1→0.5 monitor through round 50.
    rungs = [
        (1.00, 8.0),
        (0.94, 10.5),
        (0.89, 19.2),
        (0.83, 16.8),
        (0.78, 72.3),
        (0.50, 233.0),
    ]
    assert choose_gamma_hot_from_live_span(rungs) == pytest.approx(0.83)
    assert DEFAULT_GAMMA_HOT > choose_gamma_hot_from_live_span(rungs)


def test_kl_replica_block_sizes_rungs_from_q_and_hot_end() -> None:
    block = kl_score_ladder_replica_block(
        quadratic=3.0e5, target_kl=1.0, gamma_hot=0.45,
    )
    assert block["mode"] == "score_tempering"
    gammas = [float(c["score_scale"]) for c in block["configs"]]
    assert gammas[0] == pytest.approx(1.0)
    assert gammas[-1] == pytest.approx(0.45)
    assert len(gammas) > 48
    assert all(c.get("bias_scale") == 1.0 for c in block["configs"])


# --- thermal ladders ---------------------------------------------------------


@pytest.mark.parametrize("direction", ["drift", "bandpass"])
def test_thermal_block_is_the_planned_ladder_and_parses_to_its_multipliers(direction) -> None:
    block = thermal_ladder_replica_block(
        t_max=1.0 / 0.7, quadratic=2.0e3, target_kl=1.0, direction=direction,
    )
    planned = plan_temperature_ladder(
        t_max=1.0 / 0.7, quadratic=2.0e3, target_kl=1.0, direction=direction,
    )
    assert block["preset"] == "thermal"
    assert block["mode"] == "mw"
    assert block["exchange_interval"] == 1
    assert [c["beta_scale"] for c in block["configs"]] == pytest.approx(list(planned), abs=1e-6)
    assert all("score_scale" not in c for c in block["configs"])
    assert {c["kbt"] for c in block["configs"]} == {2.4943398}

    rungs = ReplicaExchangeConfig.from_dict(block, tilt_direction=direction).replicas
    assert rungs[0].score_scale == 1.0
    for rung in rungs[1:]:
        expected = (
            1.0 - bandpass_amplitude(rung.beta_scale)
            if direction == "bandpass"
            else thermal_drift_multiplier(rung.beta_scale)
        )
        assert rung.score_scale == pytest.approx(expected)


def test_thermal_block_puts_the_spare_walkers_on_the_base_rung() -> None:
    block = thermal_ladder_replica_block(
        t_max=1.0 / 0.7, quadratic=2.0e3, n_rungs=10, total_walkers=148,
    )
    walkers = [c.get("n_walkers", 1) for c in block["configs"]]
    assert walkers == [139] + [1] * 9
    with pytest.raises(ValueError, match="total_walkers"):
        thermal_ladder_replica_block(
            t_max=1.0 / 0.7, quadratic=2.0e3, n_rungs=10, total_walkers=9,
        )


def test_thermal_block_can_spread_the_walkers_evenly() -> None:
    """A validation run counts swaps, and a sweep attempts as many per pair of
    rungs as the smaller of the two holds."""
    block = thermal_ladder_replica_block(
        t_max=1.0 / 0.7, quadratic=2.0e3, n_rungs=10, total_walkers=148,
        walker_layout="even",
    )
    walkers = [c["n_walkers"] for c in block["configs"]]
    assert walkers == [22] + [14] * 9
    with pytest.raises(ValueError, match="total_walkers"):
        thermal_ladder_replica_block(
            t_max=1.0 / 0.7, quadratic=2.0e3, n_rungs=10, total_walkers=9,
            walker_layout="even",
        )
    with pytest.raises(ValueError, match="walker_layout"):
        thermal_ladder_replica_block(
            t_max=1.0 / 0.7, quadratic=2.0e3, n_rungs=10, total_walkers=148,
            walker_layout="top",
        )


def test_thermal_adjoint_block_is_what_the_kernel_builder_reads() -> None:
    block = thermal_adjoint_block(direction="bandpass", sigma_off_below=0.3)
    campaign = {"adjoint_sde": block}
    assert resolve_tilt_placement(campaign) == "innovation"
    assert resolve_tempering_direction(campaign) == "bandpass"
    gate = resolve_tempering_gate(campaign)
    assert gate.kind == "band"
    assert gate.sigma_off_below == 0.3
    assert gate.sigma_off_above is None
    assert "schedule_power" not in block

    tapered = thermal_adjoint_block(
        sigma_off_below=0.3, sigma_off_above=300.0, taper_log_width=0.5,
    )
    gate = resolve_tempering_gate({"adjoint_sde": tapered})
    assert (gate.sigma_off_above, gate.taper_log_width) == (300.0, 0.5)
    assert resolve_tempering_direction({"adjoint_sde": tapered}) == "drift"


def _melting(drops: dict[float, float]) -> list[dict[str, float]]:
    return [{"beta_scale": beta, "lddt_drop": drop} for beta, drop in drops.items()]


def test_t_max_is_the_hottest_rung_that_keeps_the_fold() -> None:
    rows = _melting({0.9: 0.004, 0.8: 0.012, 0.7: 0.031, 0.6: 0.09, 0.5: 0.3})
    assert choose_t_max_from_melting(rows) == pytest.approx(1.0 / 0.7)
    assert choose_t_max_from_melting(rows, max_drop=0.1) == pytest.approx(1.0 / 0.6)


def test_t_max_stops_at_the_first_rung_that_melts() -> None:
    # A hotter rung that happens to read low does not reopen the ladder.
    rows = _melting({0.9: 0.01, 0.8: 0.08, 0.7: 0.02})
    assert choose_t_max_from_melting(rows) == pytest.approx(1.0 / 0.9)


def test_t_max_ignores_the_base_and_cooling_rungs_and_row_order() -> None:
    rows = _melting({0.7: 0.2, 1.25: -0.01, 0.8: 0.02, 1.0: 0.0})
    assert choose_t_max_from_melting(rows) == pytest.approx(1.25)


def test_t_max_reads_any_order_parameter_column() -> None:
    rows = [
        {"beta_mean": 0.9, "drop": 0.01},
        {"beta_mean": 0.8, "drop": 0.30},
    ]
    assert choose_t_max_from_melting(
        rows, key="drop", beta_key="beta_mean", max_drop=0.1,
    ) == pytest.approx(1.0 / 0.9)


def test_t_max_refuses_when_no_heated_rung_keeps_the_fold() -> None:
    with pytest.raises(ValueError, match="no heated rung"):
        choose_t_max_from_melting(_melting({0.9: 0.2, 0.8: 0.4}))
    with pytest.raises(ValueError, match="no heated rung"):
        choose_t_max_from_melting(_melting({1.0: 0.0}))
