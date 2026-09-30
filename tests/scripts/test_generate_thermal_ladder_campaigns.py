"""Thermal ladder campaigns planned from what the Algorithm 18 pilot measured.

The pilot root here is written by hand, in the layout the report script and the
thermometer produce: ``pilot_report.json`` with a ``decision`` (``knob``,
``direction``, ``gate``, ``t_max``) and, per pilot cell,
``thermometry/shell.json`` with ``path_quadratic`` on every rung and the
report-level ``n_noisy`` and ``dof``.
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from tps_cofolding.backends.af3.params import AF3Params, af3_schedule, native_sigma_ladder
from tps_cofolding.evaluation.tps.replica_config import (
    replica_configs_from_campaign,
    validate_mw_config,
)
from tps_cofolding.evaluation.tps.studies._kernel_build import (
    resolve_pcn_noise_frame,
    resolve_schedule_power,
    resolve_tempering_direction,
    resolve_tempering_gate,
)
from tps_cofolding.evaluation.tps.studies.oneopes import validate_no_bias_campaign
from tps_cofolding.evaluation.tps.tempering_ladder import _variance_kl_per_dof
from tps_cofolding.physics.bias.factory import bias_config_from_campaign

REPO = Path(__file__).resolve().parents[2]
SLUGS = ("chignolin", "mek1_fzc")
N_ATOMS = 138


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
def script(pilot_generator):
    return _load("generate_thermal_ladder_campaigns")


def _write_pilot(
    root: Path,
    pilot_generator,
    *,
    knob: str,
    direction: str | None,
    gate: str | None,
    t_max=1.05,
    quadratic: float = 800.0,
    shell_extra: dict | None = None,
    dump: bool = False,
    decision_extra: dict | None = None,
) -> Path:
    """A pilot root whose report chose ``knob``, ``direction`` and ``gate``."""
    tag = None if direction is None else {v: k for k, v in pilot_generator.DIRECTIONS.items()}[direction]
    gate_tag = gate or "g0"
    decision = {
        "knob": knob, "direction": direction, "gate": gate, "t_max": t_max,
        "reason": "synthetic",
        **(decision_extra or {}),
    }
    root.mkdir(parents=True, exist_ok=True)
    (root / "pilot_report.json").write_text(json.dumps({"decision": decision, "cells": []}))
    for slug in pilot_generator.TARGETS:
        cell = root / pilot_generator.cell_name(slug, knob, tag, gate_tag)
        thermometry = cell / "thermometry"
        thermometry.mkdir(parents=True)
        if knob == "noise":
            rungs = [{"beta_scale": 1.0, "path_quadratic": quadratic}] + [
                {"beta_scale": b, "path_quadratic": quadratic / b} for b in pilot_generator.NOISE_BETAS
            ]
        else:
            rungs = [{"beta_scale": 1.0, "shift": 0.0, "score_scale": 1.0, "path_quadratic": quadratic}] + [
                {
                    "beta_scale": None, "shift": s, "score_scale": 1.0 + s,
                    "path_quadratic": quadratic * (1.0 + 0.05 * i),
                }
                for i, s in enumerate(pilot_generator.TILT_SHIFTS)
            ]
        shell = {"rungs": rungs, **(shell_extra or {})}
        (thermometry / "shell.json").write_text(json.dumps(shell))
        if dump:
            structures = cell / "checkpoints" / "step_000000000008" / "structures"
            structures.mkdir(parents=True)
            np.savez(structures / "all_walkers.npz", coords=np.zeros((4, N_ATOMS, 3), dtype=np.float32))
    return root


def _cells(out: Path) -> dict[str, dict]:
    return {p.stem: yaml.safe_load(p.read_text()) for p in sorted(out.glob("*.yaml"))}


def _check_valid(cfg: dict) -> None:
    replicas = replica_configs_from_campaign(cfg)
    validate_mw_config(replicas)
    bias = bias_config_from_campaign(cfg)
    validate_no_bias_campaign(replicas, bias_method=bias.method, bias_params=dict(bias.params or {}))
    assert cfg["rollout"]["integrator"] == "af3"
    assert resolve_pcn_noise_frame(cfg) == "holder"
    assert cfg["study"]["pcn"]["augmentation"] == "keep"
    assert resolve_schedule_power(cfg, default=0.0) == 0.0
    assert cfg["replicas"]["exchange_interval"] == 1
    assert cfg["bias"]["method"] == "none"
    assert cfg["study"]["reshuffle_prob"] == 1.0
    assert cfg["study"]["checkpoint"]["interval_rounds"] == 25
    assert cfg["study"]["structure_dump"]["interval_rounds"] == 25


def test_noise_knob_gives_one_thermal_ladder_per_target(script, pilot_generator, tmp_path) -> None:
    root = _write_pilot(
        tmp_path / "pilot", pilot_generator, knob="noise", direction=None, gate="g3",
        shell_extra={"n_noisy": 150, "dof": 3000.0},
    )
    out = tmp_path / "campaigns"
    assert script.main(["--pilot-root", str(root), "--out", str(out)]) == 0
    cells = _cells(out)
    assert set(cells) == {f"oneopes_{slug}_thermal_validation" for slug in SLUGS}
    for name, cfg in cells.items():
        assert cfg["name"] == name
        _check_valid(cfg)
        assert cfg["replicas"]["preset"] == "thermal"
        assert "tempering_direction" not in cfg["adjoint_sde"]
        gate = resolve_tempering_gate(cfg)
        assert gate.kind == "band" and gate.sigma_off_below == 3.0
        configs = cfg["replicas"]["configs"]
        betas = [c.get("beta_scale", 1.0) for c in configs]
        assert betas[0] == 1.0
        assert 1.0 / betas[-1] >= 1.05 - 1e-9
        # Neighbours cost the target, n_noisy * dof * f(c_hot / c_cold).
        for cold, hot in zip(betas, betas[1:], strict=False):
            kl = 150 * 3000.0 * _variance_kl_per_dof(math.sqrt(cold / hot))
            assert kl == pytest.approx(1.0, rel=0.05)
        # 148 walkers spread evenly, the remainder on the base rung.
        walkers = [c["n_walkers"] for c in configs]
        assert sum(walkers) == 148
        assert set(walkers[1:]) == {148 // len(configs)}
        assert walkers[0] >= walkers[1]
    plan = json.loads((out / "ladder_plan.json").read_text())
    assert (plan["knob"], plan["direction"], plan["gate"]) == ("noise", None, "g3")
    assert plan["n_rounds"] == 50 and plan["total_walkers"] == 148
    mek1 = plan["targets"]["mek1_fzc"]
    assert mek1["t_max"] == pytest.approx(1.05)
    assert mek1["n_rungs"] == len(mek1["beta_scale"])
    assert mek1["n_noisy"] == 150 and mek1["dof"] == 3000.0
    assert mek1["adjacent_kl"] == pytest.approx([1.0] * (mek1["n_rungs"] - 1), rel=0.05)
    assert 0.15 < mek1["predicted_swap_acceptance"] < 0.85
    assert mek1["pilot_cell"].endswith("oneopes_mek1_fzc_pilot_af3_noise_nodir_g3_all")


def test_tilt_knob_spaces_the_shifts_by_the_measured_quadratic(script, pilot_generator, tmp_path) -> None:
    root = _write_pilot(
        tmp_path / "pilot", pilot_generator, knob="tilt", direction="pre_noise_score", gate="g0",
        t_max=None, quadratic=800.0, decision_extra={"shift_max": -0.3},
    )
    out = tmp_path / "campaigns"
    assert script.main(["--pilot-root", str(root), "--out", str(out), "--target-kl", "0.8"]) == 0
    cells = _cells(out)
    assert set(cells) == {f"oneopes_{slug}_thermal_validation" for slug in SLUGS}
    for cfg in cells.values():
        _check_valid(cfg)
        assert cfg["replicas"]["preset"] == "score"
        assert cfg["adjoint_sde"]["tempering_direction"] == "pre_noise_score"
        assert resolve_tempering_direction(cfg, integrator="af3") == "pre_noise_score"
        assert "tempering_gate" not in cfg["adjoint_sde"]
        gammas = [c.get("score_scale", 1.0) for c in cfg["replicas"]["configs"]]
        assert gammas[0] == 1.0 and gammas[-1] == pytest.approx(0.7)
        spacing = math.sqrt(2.0 * 0.8 / 800.0)
        assert all(abs(a - b) <= spacing + 1e-9 for a, b in zip(gammas, gammas[1:], strict=False))
        walkers = [c["n_walkers"] for c in cfg["replicas"]["configs"]]
        assert sum(walkers) == 148 and set(walkers[1:]) == {148 // len(walkers)}
    plan = json.loads((out / "ladder_plan.json").read_text())
    assert (plan["knob"], plan["direction"], plan["gate"]) == ("tilt", "pre_noise_score", "g0")
    chignolin = plan["targets"]["chignolin"]
    assert chignolin["shift_max"] == pytest.approx(-0.3)
    assert chignolin["quadratic"] == 800.0
    assert chignolin["score_scale"][-1] == pytest.approx(0.7)
    assert chignolin["adjacent_kl"] == pytest.approx(
        [0.5 * (a - b) ** 2 * 800.0 for a, b in zip(chignolin["score_scale"], chignolin["score_scale"][1:], strict=False)],
    )
    assert 0.15 < chignolin["predicted_swap_acceptance"] < 0.85


def test_t_max_may_be_given_per_target(script, pilot_generator, tmp_path) -> None:
    root = _write_pilot(
        tmp_path / "pilot", pilot_generator, knob="noise", direction=None, gate="g0",
        t_max={"chignolin": 1.02, "mek1_fzc": 1.08}, shell_extra={"n_noisy": 100, "dof": 500.0},
    )
    out = tmp_path / "campaigns"
    assert script.main(["--pilot-root", str(root), "--out", str(out)]) == 0
    targets = json.loads((out / "ladder_plan.json").read_text())["targets"]
    assert targets["chignolin"]["t_max"] == pytest.approx(1.02)
    assert targets["mek1_fzc"]["t_max"] == pytest.approx(1.08)
    assert targets["mek1_fzc"]["n_rungs"] > targets["chignolin"]["n_rungs"]


def test_missing_noisy_step_count_and_dof_are_counted_from_the_schedule_and_the_dump(
    script, pilot_generator, tmp_path,
) -> None:
    root = _write_pilot(
        tmp_path / "pilot", pilot_generator, knob="noise", direction=None, gate="g3", dump=True,
    )
    out = tmp_path / "campaigns"
    assert script.main(["--pilot-root", str(root), "--out", str(out), "--targets", "chignolin"]) == 0
    cfg = yaml.safe_load((REPO / "data/campaigns/studies/tempering_pilot"
                          / "oneopes_chignolin_pilot_af3_noise_nodir_g3_all.yaml").read_text())
    n_steps = int(cfg["rollout"]["n_sde_steps"])
    params = AF3Params()
    steps = af3_schedule(params, native_sigma_ladder(params, n_steps))
    # Noisy steps of the band gate: gamma > 0 and sigma at least 3 A.
    expected = sum(1 for s in steps if s.noise_var > 0.0 and s.sigma_tm >= 3.0)
    assert 0 < expected < sum(1 for s in steps if s.noise_var > 0.0)
    plan = json.loads((out / "ladder_plan.json").read_text())["targets"]["chignolin"]
    assert plan["n_noisy"] == expected
    assert plan["dof"] == 3.0 * N_ATOMS


def test_the_thermometers_implied_rung_fields_are_read_too(script, pilot_generator, tmp_path) -> None:
    root = _write_pilot(
        tmp_path / "pilot", pilot_generator, knob="noise", direction=None, gate="g0",
        shell_extra={"implied_rungs": {"af3_noise_n_noisy": 120, "af3_noise_dof": 600.0}},
    )
    assert script.main(["--pilot-root", str(root), "--out", str(tmp_path / "out")]) == 0
    plan = json.loads((tmp_path / "out" / "ladder_plan.json").read_text())["targets"]["chignolin"]
    assert (plan["n_noisy"], plan["dof"]) == (120, 600.0)


def test_the_noise_count_without_a_gate_is_every_noisy_step(script) -> None:
    params = AF3Params()
    steps = af3_schedule(params, native_sigma_ladder(params, 200))
    assert script.count_noisy_steps(200, None) == sum(1 for s in steps if s.noise_var > 0.0)
    assert script.count_noisy_steps(200, 3.0) < script.count_noisy_steps(200, None)


def test_flags_override_what_the_pilot_decided(script, pilot_generator, tmp_path) -> None:
    root = _write_pilot(
        tmp_path / "pilot", pilot_generator, knob="tilt", direction="prefix_velocity", gate="g3",
        decision_extra={"shift_max": -0.3},
    )
    out = tmp_path / "campaigns"
    assert script.main(
        [
            "--pilot-root", str(root), "--out", str(out), "--targets", "chignolin",
            "--shift-max", "-0.2", "--target-kl", "0.5",
        ],
    ) == 0
    cells = _cells(out)
    assert set(cells) == {"oneopes_chignolin_thermal_validation"}
    cfg = cells["oneopes_chignolin_thermal_validation"]
    assert cfg["adjoint_sde"]["tempering_direction"] == "prefix_velocity"
    assert resolve_tempering_gate(cfg).sigma_off_below == 3.0
    gammas = [c.get("score_scale", 1.0) for c in cfg["replicas"]["configs"]]
    assert gammas[-1] == pytest.approx(0.8)


def test_a_pilot_with_no_decision_is_refused_unless_told_what_to_use(
    script, pilot_generator, tmp_path,
) -> None:
    root = _write_pilot(
        tmp_path / "pilot", pilot_generator, knob="noise", direction=None, gate="g0",
        shell_extra={"n_noisy": 100, "dof": 500.0},
    )
    report = json.loads((root / "pilot_report.json").read_text())
    report["decision"] = {"knob": None, "direction": None, "gate": None, "t_max": None, "reason": "none passed"}
    (root / "pilot_report.json").write_text(json.dumps(report))
    with pytest.raises(SystemExit, match="no decision"):
        script.main(["--pilot-root", str(root), "--out", str(tmp_path / "out")])
    assert script.main(
        [
            "--pilot-root", str(root), "--out", str(tmp_path / "out"),
            "--knob", "noise", "--gate", "g0", "--t-max", "1.05",
        ],
    ) == 0


def test_a_tilt_pilot_without_a_measured_quadratic_is_refused(script, pilot_generator, tmp_path) -> None:
    root = _write_pilot(
        tmp_path / "pilot", pilot_generator, knob="tilt", direction="prefix_velocity", gate="g0",
        quadratic=0.0, decision_extra={"shift_max": -0.3},
    )
    with pytest.raises(SystemExit, match="path quadratic"):
        script.main(["--pilot-root", str(root), "--out", str(tmp_path / "out")])


def test_a_ladder_the_walkers_cannot_fill_is_refused(script, pilot_generator, tmp_path) -> None:
    root = _write_pilot(
        tmp_path / "pilot", pilot_generator, knob="noise", direction=None, gate="g0",
        t_max=1.4, shell_extra={"n_noisy": 150, "dof": 30000.0},
    )
    with pytest.raises(SystemExit, match="walker"):
        script.main(["--pilot-root", str(root), "--out", str(tmp_path / "out")])


@pytest.mark.parametrize("value", ["g3", "band3", 3.0, {"kind": "band", "sigma_off_below": 3.0}])
def test_the_pilots_gate_is_read_in_any_of_its_spellings(script, value) -> None:
    assert script.gate_tag(value) == "g3"


@pytest.mark.parametrize("value", [None, "none", "g0", 0, 0.0, False])
def test_no_gate_is_g0(script, value) -> None:
    assert script.gate_tag(value) == "g0"
