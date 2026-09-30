"""Pilot campaigns of the Algorithm 18 study: one ladder cell per knob.

Each cell is an unbiased ladder with no exchange, so every rung draws
independent paths from its own law and the thermometers read it directly.
"""

from __future__ import annotations

import importlib.util
import json
import math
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
    resolve_pcn_noise_frame,
    resolve_schedule_power,
    resolve_tempering_direction,
    resolve_tempering_gate,
)
from tps_cofolding.evaluation.tps.studies.oneopes import validate_no_bias_campaign
from tps_cofolding.physics.bias.factory import NO_BIAS_METHOD, bias_config_from_campaign

REPO = Path(__file__).resolve().parents[2]
SLUGS = ("chignolin", "mek1_fzc")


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
def out_dir(generator, tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("pilot")
    assert generator.main(["--out", str(out)]) == 0
    return out


@pytest.fixture(scope="module")
def cells(out_dir) -> dict[str, dict]:
    return {p.stem: yaml.safe_load(p.read_text()) for p in sorted(out_dir.glob("*.yaml"))}


def _expected_names() -> set[str]:
    names = set()
    for slug in SLUGS:
        for gate in ("g0", "g3"):
            names.add(f"oneopes_{slug}_pilot_af3_noise_nodir_{gate}_all")
            for direction in ("pv", "pns"):
                names.add(f"oneopes_{slug}_pilot_af3_tilt_{direction}_{gate}_all")
    return names


def test_six_cells_per_target_one_per_knob_direction_and_gate(generator, cells) -> None:
    assert set(cells) == _expected_names()
    assert len(cells) == 12
    assert tuple(generator.TARGETS) == SLUGS
    assert generator.cell_name("mek1_fzc", "tilt", "pns", "g3") == (
        "oneopes_mek1_fzc_pilot_af3_tilt_pns_g3_all"
    )
    assert generator.cell_name("chignolin", "noise", None, "g0") == (
        "oneopes_chignolin_pilot_af3_noise_nodir_g0_all"
    )


def test_shipped_yamls_are_what_the_generator_writes(generator, cells, out_dir) -> None:
    shipped = {p.stem: yaml.safe_load(p.read_text()) for p in generator.OUT.glob("*.yaml")}
    assert shipped == cells
    # No old floor / direction / control cell is left behind.
    assert sorted(p.name for p in generator.OUT.iterdir() if p.suffix != ".yaml") == [
        "pilot_manifest.json",
    ]
    generated = json.loads((out_dir / "pilot_manifest.json").read_text())
    on_disk = json.loads((generator.OUT / "pilot_manifest.json").read_text())
    for manifest in (generated, on_disk):
        for cell in manifest["cells"]:
            cell.pop("yaml")
    assert on_disk == generated


def test_every_cell_is_an_unbiased_af3_ladder_without_exchange(cells) -> None:
    for name, cfg in cells.items():
        assert cfg["name"] == name
        assert cfg["bias"]["method"] == NO_BIAS_METHOD
        assert cfg["replicas"]["exchange_interval"] == 0
        assert cfg["study"]["reshuffle_prob"] == 1.0
        assert cfg["study"]["pcn_prob"] == 0.0
        assert cfg["rollout"]["integrator"] == "af3"
        assert cfg["study"]["pcn"]["noise_frame"] == "holder"
        assert cfg["study"]["pcn"]["augmentation"] == "keep"
        assert resolve_pcn_noise_frame(cfg) == "holder"
        assert resolve_schedule_power(cfg, default=0.0) == 0.0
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


def test_noise_cells_are_one_thermal_ladder_per_gate(generator, cells) -> None:
    betas = [0.9, 0.8, 0.7, 0.6, 0.5]
    assert list(generator.NOISE_BETAS) == betas
    for slug in SLUGS:
        for gate, sigma in (("g0", None), ("g3", 3.0)):
            cfg = cells[f"oneopes_{slug}_pilot_af3_noise_nodir_{gate}_all"]
            assert cfg["replicas"]["preset"] == "thermal"
            configs = cfg["replicas"]["configs"]
            assert "beta_scale" not in configs[0]
            assert [c["beta_scale"] for c in configs[1:]] == betas
            assert all("score_scale" not in c and "noise_scale" not in c for c in configs)
            # A noise ladder has no direction to choose.
            assert "tempering_direction" not in cfg["adjoint_sde"]
            replicas = replica_configs_from_campaign(cfg).replicas
            assert replicas[0].noise_scale == 1.0
            for rung, beta in zip(replicas[1:], betas, strict=True):
                assert rung.noise_scale == pytest.approx(1.0 / math.sqrt(beta))
            _check_gate(cfg, sigma)


def test_tilt_cells_are_one_score_ladder_per_direction_and_gate(generator, cells) -> None:
    shifts = [-0.05, -0.1, -0.2, -0.3]
    assert list(generator.TILT_SHIFTS) == shifts
    for slug in SLUGS:
        for tag, direction in (("pv", "prefix_velocity"), ("pns", "pre_noise_score")):
            for gate, sigma in (("g0", None), ("g3", 3.0)):
                cfg = cells[f"oneopes_{slug}_pilot_af3_tilt_{tag}_{gate}_all"]
                assert cfg["replicas"]["preset"] == "score"
                configs = cfg["replicas"]["configs"]
                assert configs[0].get("score_scale", 1.0) == 1.0
                assert [c["score_scale"] for c in configs[1:]] == pytest.approx(
                    [1.0 + s for s in shifts],
                )
                assert all("beta_scale" not in c and "noise_scale" not in c for c in configs)
                assert cfg["adjoint_sde"]["tempering_direction"] == direction
                assert resolve_tempering_direction(cfg, integrator="af3") == direction
                replicas = replica_configs_from_campaign(cfg).replicas
                assert all(r.noise_scale == 1.0 for r in replicas)
                _check_gate(cfg, sigma)


def _check_gate(cfg: dict, sigma: float | None) -> None:
    assert "tilt_placement" not in cfg["adjoint_sde"]
    # No ramp either way: Algorithm 18 defaults to none.
    assert resolve_schedule_power(cfg, default=0.0) == 0.0
    gate = resolve_tempering_gate(cfg)
    if sigma is None:
        assert cfg["adjoint_sde"]["schedule_power"] == 0.0
        assert gate is None or gate.sigma_off_below == 0.0
        assert "tempering_gate" not in cfg["adjoint_sde"]
    else:
        # A band gate refuses any legacy ramp key, even schedule_power: 0.
        assert "schedule_power" not in cfg["adjoint_sde"]
        assert cfg["adjoint_sde"]["tempering_gate"] == {"kind": "band", "sigma_off_below": sigma}
        assert gate.kind == "band" and gate.sigma_off_below == sigma
        assert gate.sigma_off_above is None


def test_every_cell_holds_148_walkers_in_equal_shares(generator, cells) -> None:
    """A tilt cell runs 5 rungs, a noise cell 6; the base rung takes the remainder."""
    assert dict(generator.TOTAL_WALKERS) == {"chignolin": 148, "mek1_fzc": 148}
    for name, cfg in cells.items():
        walkers = [r["n_walkers"] for r in cfg["replicas"]["configs"]]
        assert sum(walkers) == 148, name
        assert len(walkers) == (6 if "_noise_" in name else 5), name
        assert len(set(walkers[1:])) == 1, name
        assert 0 <= walkers[0] - walkers[1] < len(walkers), name


def test_every_round_is_dumped_and_the_last_one_checkpointed(generator, cells) -> None:
    """Structures of every round are pooled by the structural thermometers;
    the per-step statistics are read from the last round's checkpoint."""
    assert generator.ROUNDS == 8
    for cfg in cells.values():
        assert cfg["study"]["checkpoint"]["interval_rounds"] == 8
        assert cfg["study"]["checkpoint"]["keep_last"] == 1
        dump = cfg["study"]["structure_dump"]
        assert dump["interval_rounds"] == 1
        assert dump["formats"] == ["npz", "mmcif"]
        # One mmCIF names the atoms; a file per walker per round is only inodes.
        assert dump["mmcif_walkers"] == 1
        assert cfg["study"]["occupancy_freeze"]["enabled"] is False


def test_the_manifest_lists_every_cell(generator, out_dir, cells) -> None:
    manifest = json.loads((out_dir / "pilot_manifest.json").read_text())
    rows = manifest["cells"]
    assert {row["name"] for row in rows} == set(cells)
    assert len(rows) == 12
    by_name = {row["name"]: row for row in rows}
    for row in rows:
        assert set(row) >= {"name", "target", "slug", "knob", "direction", "gate", "levels", "yaml"}
        assert (out_dir / Path(row["yaml"]).name).is_file()
        assert row["slug"] in SLUGS and row["target"] == row["slug"]
    noise = by_name["oneopes_chignolin_pilot_af3_noise_nodir_g3_all"]
    assert (noise["knob"], noise["direction"], noise["gate"]) == ("noise", None, "g3")
    assert noise["levels"] == [0.9, 0.8, 0.7, 0.6, 0.5]
    tilt = by_name["oneopes_mek1_fzc_pilot_af3_tilt_pns_g0_all"]
    assert (tilt["knob"], tilt["direction"], tilt["gate"]) == ("tilt", "pre_noise_score", "g0")
    assert tilt["levels"] == [-0.05, -0.1, -0.2, -0.3]
    assert by_name["oneopes_chignolin_pilot_af3_tilt_pv_g3_all"]["direction"] == "prefix_velocity"


def test_regenerating_prunes_the_cells_of_the_old_matrix(generator, tmp_path) -> None:
    stale = tmp_path / "oneopes_chignolin_pilot_drift_floor0p3.yaml"
    stale.write_text("name: old\n")
    unrelated = tmp_path / "notes.yaml"
    unrelated.write_text("keep: me\n")
    assert generator.main(["--out", str(tmp_path)]) == 0
    assert not stale.exists()
    assert unrelated.exists()
    assert len(list(tmp_path.glob("oneopes_*_pilot_*.yaml"))) == 12
