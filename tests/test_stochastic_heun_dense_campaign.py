"""Guardrails for the MEK1 dense stochastic-Heun score ladder."""

from __future__ import annotations

import pytest
import yaml

from scripts.generate_stochastic_heun_dense_yamls import (
    DEFAULT_GAMMA_HOT,
    DEFAULT_QUADRATIC,
    DEFAULT_TARGET_KL,
    derive_dense_campaign,
    dense_yaml_path,
    load_dense_campaign,
)
from tps_cofolding.evaluation.tps.replica_config import (
    ReplicaExchangeConfig,
    validate_score_tempering_config,
)
from tps_cofolding.evaluation.tps.tempering_ladder import adjacent_score_rung_kl
from tps_cofolding.paths import repo_root


def test_dense_yaml_exists() -> None:
    path = dense_yaml_path(root=repo_root())
    assert path.is_file(), f"missing {path}; run scripts/generate_stochastic_heun_dense_yamls.py"


def test_dense_campaign_uses_stochastic_heun_and_score_mode() -> None:
    campaign = load_dense_campaign(root=repo_root())
    assert campaign["rollout"]["integrator"] == "stochastic_heun"
    assert campaign["replicas"]["mode"] == "score_tempering"
    assert float(campaign["adjoint_sde"]["schedule_power"]) == pytest.approx(0.0)
    cfg = ReplicaExchangeConfig.from_dict(campaign["replicas"])
    validate_score_tempering_config(cfg, n_walkers_per_replica=1)


def test_dense_ladder_is_hotter_than_route_a_and_under_kl_budget() -> None:
    campaign = load_dense_campaign(root=repo_root())
    gammas = [float(c["score_scale"]) for c in campaign["replicas"]["configs"]]
    assert gammas[0] == pytest.approx(1.0)
    assert gammas[-1] == pytest.approx(DEFAULT_GAMMA_HOT)
    assert gammas[-1] < 0.65
    assert len(gammas) > 48
    for lo, hi in zip(gammas, gammas[1:], strict=False):
        kl = adjacent_score_rung_kl(lo, hi, DEFAULT_QUADRATIC)
        assert kl <= DEFAULT_TARGET_KL + 1e-6, f"{lo} -> {hi} costs {kl:.3f} nats"


def test_dense_ladder_is_much_tighter_than_hot48() -> None:
    campaign = load_dense_campaign(root=repo_root())
    gammas = [float(c["score_scale"]) for c in campaign["replicas"]["configs"]]
    dense_delta = gammas[0] - gammas[1]
    hot48_delta = 0.55 / 47.0
    assert dense_delta < 0.3 * hot48_delta
    assert adjacent_score_rung_kl(gammas[0], gammas[1], DEFAULT_QUADRATIC) < 1.1
    assert adjacent_score_rung_kl(1.0, 1.0 - hot48_delta, DEFAULT_QUADRATIC) > 10.0


def test_derive_matches_committed_yaml() -> None:
    root = repo_root()
    prod = yaml.safe_load(
        (root / "data/campaigns/studies/oneopes_mek1_fzc_score_tempering_prod.yaml").read_text(
            encoding="utf-8",
        ),
    )
    derived = derive_dense_campaign(prod)
    committed = load_dense_campaign(root=root)
    assert derived["name"] == committed["name"]
    assert derived["rollout"]["integrator"] == committed["rollout"]["integrator"]
    derived_g = [c["score_scale"] for c in derived["replicas"]["configs"]]
    committed_g = [c["score_scale"] for c in committed["replicas"]["configs"]]
    assert derived_g == committed_g
