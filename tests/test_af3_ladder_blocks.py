"""YAML blocks of an Algorithm 18 ladder: the noise knob priced by its variance channel."""

from __future__ import annotations

import math

import pytest

from tps_cofolding.evaluation.tps.stochastic_heun_ladder import (
    af3_adjoint_block,
    af3_noise_ladder_replica_block,
    af3_tilt_ladder_replica_block,
)
from tps_cofolding.evaluation.tps.tempering_ladder import _variance_kl_per_dof


def test_noise_ladder_reaches_t_max_at_the_target_kl_per_rung() -> None:
    block = af3_noise_ladder_replica_block(t_max=1.05, n_noisy=150, dof=3000.0, target_kl=1.0, total_walkers=148)
    assert block["preset"] == "thermal" and block["mode"] == "mw"
    betas = [c["beta_scale"] for c in block["configs"]]
    assert betas[0] == 1.0
    assert all(b2 < b1 for b1, b2 in zip(betas, betas[1:]))
    # the hottest rung reaches T_rel = 1/beta >= t_max
    assert 1.0 / betas[-1] >= 1.05 - 1e-9
    # neighbours cost the target: KL = n_noisy * dof * f(sqrt(rho))
    for b1, b2 in zip(betas, betas[1:]):
        ratio = math.sqrt(b1 / b2)
        assert 150 * 3000.0 * _variance_kl_per_dof(ratio) == pytest.approx(1.0, rel=0.05)
    assert sum(c.get("n_walkers", 1) for c in block["configs"]) == 148
    assert block["configs"][0]["n_walkers"] >= 1


def test_noise_ladder_rung_count_grows_with_dof_and_t_max() -> None:
    small = af3_noise_ladder_replica_block(t_max=1.05, n_noisy=150, dof=300.0, target_kl=1.0)
    big = af3_noise_ladder_replica_block(t_max=1.05, n_noisy=150, dof=30000.0, target_kl=1.0)
    hotter = af3_noise_ladder_replica_block(t_max=1.44, n_noisy=150, dof=300.0, target_kl=1.0)
    assert len(small["configs"]) < len(big["configs"])
    assert len(small["configs"]) < len(hotter["configs"])


def test_noise_ladder_refuses_a_walker_budget_that_leaves_a_rung_empty() -> None:
    with pytest.raises(ValueError, match="walker"):
        af3_noise_ladder_replica_block(t_max=1.44, n_noisy=150, dof=30000.0, target_kl=1.0, total_walkers=10)


def test_tilt_ladder_spaces_shifts_by_the_measured_quadratic() -> None:
    block = af3_tilt_ladder_replica_block(shift_max=-0.3, quadratic=800.0, target_kl=1.0, total_walkers=148)
    assert block["preset"] == "score"
    gammas = [c["score_scale"] for c in block["configs"]]
    assert gammas[0] == 1.0 and gammas[-1] == pytest.approx(0.7)
    spacing = math.sqrt(2.0 / 800.0)
    for g1, g2 in zip(gammas, gammas[1:]):
        assert abs(g1 - g2) <= spacing + 1e-9
    assert sum(c.get("n_walkers", 1) for c in block["configs"]) == 148


def test_adjoint_block_names_an_algorithm_18_direction_and_no_placement() -> None:
    block = af3_adjoint_block(direction="prefix_velocity", sigma_off_below=3.0)
    assert block["tempering_direction"] == "prefix_velocity"
    assert block["tempering_gate"] == {"kind": "band", "sigma_off_below": 3.0}
    assert "tilt_placement" not in block
    assert block["schedule_power"] == 0.0
    assert "tempering_gate" not in af3_adjoint_block(direction="pre_noise_score")
    with pytest.raises(ValueError):
        af3_adjoint_block(direction="drift")
