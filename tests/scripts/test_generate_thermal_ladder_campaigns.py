"""Thermal ladder campaigns planned from what the pilot measured."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest
import yaml

from tests.scripts.test_tempering_pilot_report import _pilot
from tps_cofolding.evaluation.tps.replica_config import (
    replica_configs_from_campaign,
    validate_mw_config,
)
from tps_cofolding.evaluation.tps.studies._kernel_build import (
    resolve_tempering_direction,
    resolve_tempering_gate,
    resolve_tilt_placement,
)
from tps_cofolding.evaluation.tps.studies.oneopes import validate_no_bias_campaign
from tps_cofolding.evaluation.tps.tempering_ladder import adjacent_temperature_rung_kl
from tps_cofolding.physics.bias.factory import bias_config_from_campaign

REPO = Path(__file__).resolve().parents[2]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def pilot_generator():
    return _load("generate_tempering_pilot_campaigns")


@pytest.fixture(scope="module")
def report_script(pilot_generator):
    return _load("tempering_pilot_report")


@pytest.fixture(scope="module")
def script(pilot_generator):
    return _load("generate_thermal_ladder_campaigns")


@pytest.fixture()
def pilot_root(tmp_path, pilot_generator, report_script) -> Path:
    """A pilot that settled on the drift direction at floor 0.3."""
    root = _pilot(tmp_path / "pilot", pilot_generator, bandpass_rungs=30)
    for target in pilot_generator.TARGETS:
        cell = root / pilot_generator.cell_name(target, "drift", 0.3) / "thermometry"
        shell = json.loads((cell / "shell.json").read_text())
        for row in shell["rungs"]:
            row["path_quadratic"] = 3000.0 / row["beta_scale"]
        (cell / "shell.json").write_text(json.dumps(shell))
        structure = json.loads((cell / "structure.json").read_text())
        # Inside the pilot's bound of 0.05 on every rung, and rising with heat.
        for row in structure["rungs"]:
            row["lddt_drop"] = 0.02 if row["beta_scale"] >= 0.8 else 0.045
        (cell / "structure.json").write_text(json.dumps(structure))
    assert report_script.main([str(root)]) == 0
    return root


def _cells(out: Path) -> dict[str, dict]:
    return {p.stem: yaml.safe_load(p.read_text()) for p in sorted(out.glob("*.yaml"))}


def test_one_validation_cell_per_target_at_the_pilots_decision(
    script, pilot_root, tmp_path,
) -> None:
    out = tmp_path / "campaigns"
    assert script.main(["--pilot-root", str(pilot_root), "--out", str(out)]) == 0
    cells = _cells(out)
    assert set(cells) == {
        "oneopes_chignolin_thermal_validation",
        "oneopes_mek1_fzc_thermal_validation",
    }
    for name, cfg in cells.items():
        assert cfg["name"] == name
        assert resolve_tilt_placement(cfg) == "innovation"
        assert resolve_tempering_direction(cfg) == "drift"
        assert resolve_tempering_gate(cfg).sigma_off_below == 0.3
        assert cfg["replicas"]["preset"] == "thermal"
        assert cfg["replicas"]["exchange_interval"] == 1
        assert cfg["bias"]["method"] == "none"
        assert cfg["study"]["reshuffle_prob"] == 1.0
        replicas = replica_configs_from_campaign(cfg)
        validate_mw_config(replicas)
        bias = bias_config_from_campaign(cfg)
        validate_no_bias_campaign(
            replicas, bias_method=bias.method, bias_params=dict(bias.params or {}),
        )


def test_the_ladder_stops_where_the_pilot_melted_and_costs_the_target(
    script, pilot_root, tmp_path,
) -> None:
    out = tmp_path / "campaigns"
    script.main(
        [
            "--pilot-root", str(pilot_root), "--out", str(out), "--target-kl", "0.8",
            "--max-lddt-drop", "0.03",
        ],
    )
    cfg = _cells(out)["oneopes_mek1_fzc_thermal_validation"]
    betas = [rung["beta_scale"] for rung in cfg["replicas"]["configs"]]
    assert betas[0] == 1.0
    # lDDT fell by 0.02 at beta 0.8 and by 0.045 at 0.6; 0.03 is allowed.
    assert betas[-1] == pytest.approx(0.8)
    table = [(1.0, 3000.0), (0.8, 3750.0), (0.6, 5000.0)]
    costs = [adjacent_temperature_rung_kl(a, b, table) for a, b in zip(betas, betas[1:])]
    assert costs == pytest.approx([costs[0]] * len(costs), rel=0.05)
    assert max(costs) <= 0.8 * 1.01
    # One rung fewer would cost more than the target.
    gaps = len(betas) - 1
    assert costs[0] * (gaps / (gaps - 1)) ** 2 > 0.8
    chignolin = _cells(out)["oneopes_chignolin_thermal_validation"]
    assert sum(r["n_walkers"] for r in chignolin["replicas"]["configs"]) == 4292
    # Walkers are spread evenly, so every sweep attempts many swaps per pair.
    walkers = [rung["n_walkers"] for rung in cfg["replicas"]["configs"]]
    assert sum(walkers) == 148
    assert set(walkers[1:]) == {148 // len(betas)}
    assert walkers[0] >= walkers[1]


def test_flags_override_what_the_pilot_decided(script, pilot_root, tmp_path) -> None:
    out = tmp_path / "campaigns"
    script.main(
        [
            "--pilot-root", str(pilot_root), "--out", str(out), "--targets", "chignolin",
            "--floor", "1", "--direction", "bandpass", "--t-max", "1.2", "--n-rungs", "6",
        ],
    )
    cells = _cells(out)
    assert set(cells) == {"oneopes_chignolin_thermal_validation"}
    cfg = cells["oneopes_chignolin_thermal_validation"]
    assert resolve_tempering_direction(cfg) == "bandpass"
    assert resolve_tempering_gate(cfg).sigma_off_below == 1.0
    betas = [rung["beta_scale"] for rung in cfg["replicas"]["configs"]]
    assert len(betas) == 6
    assert betas[-1] == pytest.approx(1.0 / 1.2, abs=1e-6)


def test_a_pilot_with_no_decision_is_refused_unless_told_what_to_use(
    script, pilot_root, tmp_path,
) -> None:
    report = json.loads((pilot_root / "pilot_report.json").read_text())
    report["decision"]["direction"] = None
    report["decision"]["floor"] = {"drift": None, "bandpass": None}
    (pilot_root / "pilot_report.json").write_text(json.dumps(report))
    with pytest.raises(SystemExit, match="no decision"):
        script.main(["--pilot-root", str(pilot_root), "--out", str(tmp_path / "out")])
    assert script.main(
        [
            "--pilot-root", str(pilot_root), "--out", str(tmp_path / "out"),
            "--floor", "0.3", "--direction", "drift",
        ],
    ) == 0


def test_the_plan_is_written_beside_the_campaigns(script, pilot_root, tmp_path) -> None:
    out = tmp_path / "campaigns"
    script.main(
        ["--pilot-root", str(pilot_root), "--out", str(out), "--max-lddt-drop", "0.03"],
    )
    plan = json.loads((out / "ladder_plan.json").read_text())
    assert plan["direction"] == "drift" and plan["floor"] == 0.3
    mek1 = plan["targets"]["mek1_fzc"]
    assert mek1["t_max"] == pytest.approx(1.25)
    assert mek1["n_rungs"] == len(mek1["beta_scale"])
    assert mek1["measured_quadratic"][0] == [1.0, 3000.0]
    assert 0.15 < mek1["predicted_swap_acceptance"] < 0.85
