"""Pilot campaigns that decide the noise floor and the tilt direction.

Each cell is an unbiased ladder with no exchange, so every rung draws
independent paths from its own law and the thermometers read it directly.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import yaml

from tps_cofolding.evaluation.tps.oneopes_cv_dump import validate_dump_cvs_known
from tps_cofolding.evaluation.tps.replica_config import (
    replica_configs_from_campaign,
    validate_mw_config,
)
from tps_cofolding.evaluation.tps.studies._kernel_build import (
    campaign_has_tempered_rungs,
    resolve_tempering_direction,
    resolve_tempering_gate,
    resolve_tilt_placement,
)
from tps_cofolding.evaluation.tps.studies.oneopes import validate_no_bias_campaign
from tps_cofolding.evaluation.tps.tempering_theory import (
    bandpass_amplitude,
    thermal_drift_multiplier,
)
from tps_cofolding.physics.bias.factory import NO_BIAS_METHOD, bias_config_from_campaign

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def generator():
    spec = importlib.util.spec_from_file_location(
        "generate_tempering_pilot_campaigns",
        REPO / "scripts" / "generate_tempering_pilot_campaigns.py",
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def cells(generator, tmp_path_factory) -> dict[str, dict]:
    out = tmp_path_factory.mktemp("pilot")
    assert generator.main(["--out", str(out)]) == 0
    return {p.stem: yaml.safe_load(p.read_text()) for p in sorted(out.glob("*.yaml"))}


def test_the_matrix_is_floor_by_direction_per_target_plus_a_control(generator, cells) -> None:
    expected = {
        generator.cell_name(target, direction, floor)
        for target in generator.TARGETS
        for direction in generator.DIRECTIONS
        for floor in generator.FLOORS
    } | {generator.control_name("chignolin")}
    assert set(cells) == expected
    assert len(cells) == 2 * 2 * 4 + 1


def test_shipped_yamls_are_what_the_generator_writes(generator, cells) -> None:
    shipped = {p.stem: yaml.safe_load(p.read_text()) for p in generator.OUT.glob("*.yaml")}
    assert shipped == cells


def test_every_cell_is_an_unbiased_ladder_without_exchange(cells) -> None:
    for name, cfg in cells.items():
        assert cfg["name"] == name
        assert cfg["bias"]["method"] == NO_BIAS_METHOD
        assert cfg["replicas"]["exchange_interval"] == 0
        assert cfg["study"]["reshuffle_prob"] == 1.0
        assert cfg["study"]["pcn_prob"] == 0.0
        assert cfg["rollout"]["integrator"] == "stochastic_heun"
        assert campaign_has_tempered_rungs(cfg)
        replicas = replica_configs_from_campaign(cfg)
        validate_mw_config(replicas)
        bias = bias_config_from_campaign(cfg)
        validate_no_bias_campaign(
            replicas, bias_method=bias.method, bias_params=dict(bias.params or {}),
        )
        validate_dump_cvs_known(
            cfg["study"]["fes"]["dump_cvs"],
            bias_cvs=cfg["bias"]["cvs"],
            aux_names=(),
            benchmark=cfg["system"]["benchmark"],
        )


def test_thermal_cells_carry_the_gate_direction_and_exact_placement(generator, cells) -> None:
    for target in generator.TARGETS:
        for direction in generator.DIRECTIONS:
            for floor in generator.FLOORS:
                cfg = cells[generator.cell_name(target, direction, floor)]
                assert cfg["replicas"]["preset"] == "thermal"
                assert "schedule_power" not in cfg["adjoint_sde"]
                assert resolve_tilt_placement(cfg) == "innovation"
                assert resolve_tempering_direction(cfg) == direction
                gate = resolve_tempering_gate(cfg)
                assert gate.kind == "band"
                assert gate.sigma_off_below == floor
                assert gate.sigma_off_above is None


def test_rungs_are_the_planned_temperature_factors(generator, cells) -> None:
    for target, betas in generator.TARGETS.items():
        for direction in generator.DIRECTIONS:
            cfg = cells[generator.cell_name(target, direction, 0.3)]
            replicas = replica_configs_from_campaign(cfg).replicas
            assert [r.beta_scale for r in replicas] == list(betas)
            assert replicas[0].beta_scale == 1.0 and replicas[0].score_scale == 1.0
            for rung in replicas[1:]:
                expected = (
                    1.0 - bandpass_amplitude(rung.beta_scale)
                    if direction == "bandpass"
                    else thermal_drift_multiplier(rung.beta_scale)
                )
                assert rung.score_scale == pytest.approx(expected)


def test_every_cell_fills_the_walker_budget_of_its_target(generator, cells) -> None:
    """The ablation budgets are what saturates a GPU; a pilot cell that ran
    fewer walkers would leave it idle."""
    budget = {"chignolin": 4292, "mek1_fzc": 148}
    for name, cfg in cells.items():
        target = next(t for t in budget if f"_{t}_" in name)
        walkers = [r["n_walkers"] for r in cfg["replicas"]["configs"]]
        assert sum(walkers) == budget[target], name
        # Rungs hold equal shares; the base rung takes the remainder.
        assert len(set(walkers[1:])) == 1, name
        assert 0 <= walkers[0] - walkers[1] < len(walkers), name


def test_legacy_control_is_the_same_law_written_the_old_way(generator, cells) -> None:
    control = cells[generator.control_name("chignolin")]
    twin = cells[generator.cell_name("chignolin", "drift", 0.0)]
    assert control["replicas"]["preset"] == "score"
    assert control["adjoint_sde"]["schedule_power"] == 0.0
    assert "tempering_gate" not in control["adjoint_sde"]
    assert resolve_tilt_placement(control) == "innovation"
    legacy = replica_configs_from_campaign(control).replicas
    thermal = replica_configs_from_campaign(twin).replicas
    assert [r.score_scale for r in legacy] == pytest.approx(
        [r.score_scale for r in thermal],
    )
    assert all(r.beta_scale is None for r in legacy)


def test_every_round_is_dumped_and_the_last_one_checkpointed(generator, cells) -> None:
    """Structures of every round are pooled by the structural thermometers;
    the per-step statistics are read from the last round's checkpoint."""
    for cfg in cells.values():
        assert cfg["study"]["checkpoint"]["interval_rounds"] == generator.ROUNDS
        assert cfg["study"]["checkpoint"]["keep_last"] == 1
        dump = cfg["study"]["structure_dump"]
        assert dump["interval_rounds"] == 1
        assert dump["formats"] == ["npz", "mmcif"]
        # One mmCIF names the atoms; a file per walker per round is only inodes.
        assert dump["mmcif_walkers"] == 1
        assert cfg["study"]["occupancy_freeze"]["enabled"] is False
