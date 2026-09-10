"""Guardrails for converted showcase noise (formerly FDT) prod YAMLs."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from tps_cofolding.evaluation.tps.replica_config import (
    ReplicaExchangeConfig,
    validate_noise_tempering_config,
)
from tps_cofolding.evaluation.tps.tempering_ladder import (
    adjacent_rung_kl,
    plan_tempering_ladder,
    quantize_ladder_taus,
)
from tps_cofolding.paths import repo_root

STUDIES = Path("data/campaigns/studies")
MAX_ADJACENT_KL = 1.0
FDT_PROD = (
    "oneopes_chignolin_fdt_tempering_prod.yaml",
    "oneopes_cryptic_fdt_tempering_prod.yaml",
    "oneopes_kinase_dfg_fdt_tempering_prod.yaml",
    "oneopes_mdd_1a9u_fdt_tempering_prod.yaml",
    "oneopes_mek1_fzc_fdt_tempering_prod.yaml",
)


@pytest.mark.parametrize("name", FDT_PROD)
def test_converted_noise_yaml_exists(name: str) -> None:
    path = STUDIES / name
    assert path.is_file(), f"missing {path}"


@pytest.mark.parametrize("name", FDT_PROD)
def test_converted_yaml_is_noise_preset(name: str) -> None:
    campaign = yaml.safe_load((STUDIES / name).read_text(encoding="utf-8"))
    block = campaign["replicas"]
    assert block.get("preset") == "noise"
    cfg = ReplicaExchangeConfig.from_dict(block)
    assert cfg.preset == "noise"
    validate_noise_tempering_config(cfg)
    assert campaign["rollout"]["integrator"] == "heun"
    assert campaign["study"]["fes"]["model_fes"]["tempering_mode"] == "noise"


def test_quantize_ladder_taus_respects_kl_after_rounding() -> None:
    planned = plan_tempering_ladder(n_churn=32, dof=3000.0, target_kl=1.0, n_rungs=7)
    taus = quantize_ladder_taus(planned, n_churn=32, dof=3000.0, max_kl=1.0)
    assert len(taus) == len(planned)
    for lo, hi in zip(taus, taus[1:], strict=False):
        kl = adjacent_rung_kl(lo, hi, n_churn=32, dof=3000.0)
        assert kl <= MAX_ADJACENT_KL
