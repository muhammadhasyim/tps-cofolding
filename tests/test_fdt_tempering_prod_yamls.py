"""Guardrails for showcase FDT (variance) prod campaign YAMLs."""

from __future__ import annotations

import pytest
import yaml

from scripts.generate_fdt_tempering_prod_yamls import (
    SHOWCASE_TARGETS,
    build_fdt_replicas_block,
    fdt_prod_yaml_path,
    load_fdt_prod_campaign,
    quantize_ladder_taus,
    resolve_n_real,
)
from tps_cofolding.evaluation.tps.tempering_ladder import plan_tempering_ladder
from tps_cofolding.evaluation.tps.replica_config import (
    ReplicaExchangeConfig,
    validate_fdt_tempering_config,
)
from tps_cofolding.evaluation.tps.tempering_ladder import adjacent_rung_kl
from tps_cofolding.paths import repo_root

MAX_ADJACENT_KL = 1.0


@pytest.mark.parametrize("target_id", SHOWCASE_TARGETS)
def test_generated_yaml_exists(target_id: str) -> None:
    path = fdt_prod_yaml_path(target_id, root=repo_root())
    assert path.is_file(), f"missing {path}; run scripts/generate_fdt_tempering_prod_yamls.py"


@pytest.mark.parametrize("target_id", SHOWCASE_TARGETS)
def test_fdt_prod_yaml_passes_validator(target_id: str) -> None:
    campaign = load_fdt_prod_campaign(target_id, root=repo_root())
    cfg = ReplicaExchangeConfig.from_dict(campaign["replicas"])
    validate_fdt_tempering_config(cfg)


@pytest.mark.parametrize("target_id", SHOWCASE_TARGETS)
def test_fdt_prod_uses_heun_integrator(target_id: str) -> None:
    campaign = load_fdt_prod_campaign(target_id, root=repo_root())
    assert campaign["rollout"]["integrator"] == "heun"


@pytest.mark.parametrize("target_id", SHOWCASE_TARGETS)
def test_fdt_prod_ladder_spacing_under_kl_budget(target_id: str) -> None:
    root = repo_root()
    campaign = load_fdt_prod_campaign(target_id, root=root)
    n_churn = int(campaign["rollout"]["n_sde_steps"])
    try:
        n_real = resolve_n_real(target_id, root=root)
    except FileNotFoundError as exc:
        pytest.skip(str(exc))
    dof = 3.0 * n_real
    taus = [
        float(r["temperature_scale"])
        for r in campaign["replicas"]["configs"]
    ]
    for lo, hi in zip(taus, taus[1:], strict=False):
        kl = adjacent_rung_kl(lo, hi, n_churn=n_churn, dof=dof)
        assert kl <= MAX_ADJACENT_KL, (
            f"{target_id}: tau {lo} -> {hi} costs {kl:.3f} nats at "
            f"n_real={n_real}, n_churn={n_churn}"
        )


@pytest.mark.parametrize("target_id", SHOWCASE_TARGETS)
def test_fdt_prod_fes_metadata_mode(target_id: str) -> None:
    campaign = load_fdt_prod_campaign(target_id, root=repo_root())
    assert campaign["study"]["fes"]["model_fes"]["tempering_mode"] == "fdt_tempering"


def test_build_fdt_replicas_block_has_base_rung() -> None:
    block = build_fdt_replicas_block(n_churn=32, n_real=200, n_rungs=5)
    assert block["mode"] == "fdt_tempering"
    assert block["exchange_interval"] == 1
    taus = [c["temperature_scale"] for c in block["configs"]]
    assert taus[0] == pytest.approx(1.0)
    assert len(taus) == 5
    assert all("score_scale" not in c for c in block["configs"])


def test_load_fdt_prod_campaign_roundtrip_yaml() -> None:
    path = fdt_prod_yaml_path("chignolin", root=repo_root())
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert raw["name"].endswith("_fdt_tempering_prod")


def test_quantize_ladder_taus_respects_kl_after_rounding() -> None:
    planned = plan_tempering_ladder(n_churn=32, dof=3000.0, target_kl=1.0, n_rungs=7)
    taus = quantize_ladder_taus(planned, n_churn=32, dof=3000.0, max_kl=1.0)
    assert len(taus) == len(planned)
    for lo, hi in zip(taus, taus[1:], strict=False):
        kl = adjacent_rung_kl(lo, hi, n_churn=32, dof=3000.0)
        assert kl <= MAX_ADJACENT_KL
