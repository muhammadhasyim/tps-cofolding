"""Guardrails for the Heun joint-tempering explore track.

These campaigns spend ESS on purpose: ungated Heun score tempering plus an
exploration-grade noise ladder. They are not prod FES cells. Success is CV
spread and kernel count at 2k rounds, not pooled ESS/n.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from tps_cofolding.evaluation.tps.replica_config import (
    replica_configs_from_campaign,
    validate_joint_tempering_config,
)
from tps_cofolding.evaluation.tps.studies._kernel_build import resolve_schedule_power
from tps_cofolding.paths import repo_root

STUDIES = Path("data/campaigns/studies")

EXPLORE_YAMLS: dict[str, str] = {
    "chignolin": "oneopes_chignolin_joint_tempering_heun_explore.yaml",
    "cryptic": "oneopes_cryptic_joint_tempering_heun_explore.yaml",
    "kinase_dfg": "oneopes_kinase_dfg_joint_tempering_heun_explore.yaml",
    "mdd_1a9u": "oneopes_mdd_1a9u_joint_tempering_heun_explore.yaml",
    "mek1_fzc": "oneopes_mek1_fzc_joint_tempering_heun_explore.yaml",
}

EXPECTED_SCORE_SCALES = (1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.6)
EXPECTED_NOISE_SCALES = (1.0, 1.08, 1.16, 1.24, 1.32, 1.40, 1.45, 1.50)


def _load(stem: str) -> dict:
    path = STUDIES / EXPLORE_YAMLS[stem]
    assert path.is_file(), f"missing heun-explore campaign: {path}"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


@pytest.fixture(params=sorted(EXPLORE_YAMLS), ids=sorted(EXPLORE_YAMLS))
def explore_campaign(request: pytest.FixtureRequest) -> tuple[str, dict]:
    return request.param, _load(request.param)


def test_heun_explore_yamls_exist() -> None:
    root = repo_root()
    missing = [
        name
        for name in EXPLORE_YAMLS.values()
        if not (root / STUDIES / name).is_file()
    ]
    assert missing == [], missing


def test_heun_explore_uses_heun_and_joint_mode(
    explore_campaign: tuple[str, dict],
) -> None:
    stem, cfg = explore_campaign
    integrator = str((cfg.get("rollout") or {}).get("integrator", "")).lower()
    assert integrator == "heun", stem
    replicas = cfg["replicas"]
    assert replicas["mode"] == "joint_tempering", stem
    assert cfg["study"]["fes"]["model_fes"]["tempering_mode"] == "joint_tempering", stem
    validate_joint_tempering_config(replica_configs_from_campaign(cfg))


def test_heun_explore_ungates_tempering(explore_campaign: tuple[str, dict]) -> None:
    stem, cfg = explore_campaign
    power = float((cfg.get("adjoint_sde") or {}).get("schedule_power"))
    assert power == pytest.approx(0.0), stem
    assert resolve_schedule_power(cfg) == pytest.approx(0.0), stem


def test_heun_explore_keeps_prod_bias_scale_off(
    explore_campaign: tuple[str, dict],
) -> None:
    stem, cfg = explore_campaign
    scales = [float(c.get("bias_scale", 1.0)) for c in cfg["replicas"]["configs"]]
    assert scales == [1.0] * len(scales), stem


def test_heun_explore_joint_ladder_matches_euler_gamma_plus_hot_c(
    explore_campaign: tuple[str, dict],
) -> None:
    stem, cfg = explore_campaign
    rungs = cfg["replicas"]["configs"]
    gammas = tuple(float(c["score_scale"]) for c in rungs)
    noises = tuple(float(c["noise_scale"]) for c in rungs)
    assert gammas == EXPECTED_SCORE_SCALES, stem
    assert noises == pytest.approx(EXPECTED_NOISE_SCALES), stem
    assert abs(gammas[0] - 1.0) < 1e-12 and abs(noises[0] - 1.0) < 1e-12, stem


def test_resolve_schedule_power_defaults_to_production_gate() -> None:
    assert resolve_schedule_power({}) == pytest.approx(2.0)
    assert resolve_schedule_power({"adjoint_sde": {}}) == pytest.approx(2.0)
    assert resolve_schedule_power(
        {"adjoint_sde": {"schedule_power": 0.0}},
        default=2.0,
    ) == pytest.approx(0.0)


def test_resolve_schedule_power_rejects_negative() -> None:
    with pytest.raises(ValueError, match="schedule_power"):
        resolve_schedule_power({"adjoint_sde": {"schedule_power": -1.0}})
