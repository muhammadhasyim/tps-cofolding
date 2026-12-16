"""Schema parity and boundary validation tests for CampaignConfig."""

from __future__ import annotations

from pathlib import Path

import pytest

from tps_cofolding.campaign.config import CLIStudyOverrides, CampaignConfig
from tps_cofolding.campaign.replicas import replica_configs_from_campaign
from tps_cofolding.campaign.schema import (
    DEFAULT_INTEGRATOR,
    _is_mw_mode,
    load_campaign_yaml,
    mw_layout_summary,
    resolve_integrator,
)
from tps_cofolding.enhanced.from_campaign import resolve_bias_config_from_campaign
from tps_cofolding.tps.layout import mw_group_sizes

REPO_ROOT = Path(__file__).resolve().parents[1]


def _all_shipped_campaign_yamls() -> list[Path]:
    reproduce = sorted((REPO_ROOT / "reproduce" / "campaigns").rglob("*.yaml"))
    examples = sorted((REPO_ROOT / "examples" / "toy_double_well").glob("*.yaml"))
    return [*reproduce, *examples]


def test_shipped_campaign_yaml_count() -> None:
    yamls = _all_shipped_campaign_yamls()
    assert len(yamls) == 80


@pytest.mark.parametrize(
    "yaml_path",
    _all_shipped_campaign_yamls(),
    ids=lambda p: str(p.relative_to(REPO_ROOT)),
)
def test_all_shipped_campaigns_parse_with_exact_legacy_parity(yaml_path: Path) -> None:
    raw = load_campaign_yaml(yaml_path)
    cfg = CampaignConfig.from_yaml(yaml_path)

    legacy_replicas = replica_configs_from_campaign(raw)
    legacy_bias = resolve_bias_config_from_campaign(raw)
    legacy_integrator = resolve_integrator(
        cli_integrator=DEFAULT_INTEGRATOR,
        rollout_integrator=(raw.get("rollout") or {}).get("integrator"),
        score_tempering=False,
    )

    assert cfg.replicas == legacy_replicas
    assert cfg.bias == legacy_bias
    assert cfg.rollout.integrator == legacy_integrator

    expected_layout = {
        "n_replicas": len(legacy_replicas.replicas),
        "exchange_interval": legacy_replicas.exchange_interval,
        "explore_cvs": list(legacy_bias.cvs),
        "replicas": [
            {
                "kbt": r.kbt,
                "bias_scale": r.bias_scale,
                "score_scale": r.score_scale,
                "noise_scale": r.noise_scale,
                "n_walkers": r.n_walkers,
                "umbrella_center": r.umbrella_center,
                "umbrella_kappa": r.umbrella_kappa,
            }
            for r in legacy_replicas.replicas
        ],
        "mode": legacy_replicas.mode,
        "preset": legacy_replicas.preset,
        "integrator": (raw.get("rollout") or {}).get("integrator"),
    }
    if _is_mw_mode(legacy_replicas):
        expected_layout["n_slots"] = legacy_replicas.n_slots
        expected_layout["mw_layout"] = list(mw_group_sizes(legacy_replicas.replicas))
        expected_layout["mw_bias_sharing"] = legacy_replicas.bias_sharing
        expected_layout["mw_summary"] = mw_layout_summary(legacy_replicas)

    assert cfg.to_dry_run_layout() == expected_layout


def test_cli_overrides_and_cross_block_fallbacks() -> None:
    raw = {
        "name": "override_demo",
        "system": {"recycling_steps": 4},
        "rollout": {},
        "bias": {
            "engine": "torch",
            "method": "none",
            "kbt": 2.5,
            "pace": 1,
            "cvs": ["well"],
            "params": {},
        },
        "replicas": {
            "mode": "mw",
            "bias_sharing": "global",
            "exchange_interval": 0,
            "configs": [{"kbt": 2.5, "score_scale": 1.0, "n_walkers": 2}],
        },
        "study": {},
    }
    cfg = CampaignConfig.from_dict(
        raw,
        overrides=CLIStudyOverrides(
            model_id="toy_double_well",
            seed=42,
            checkpoint_interval=25,
            checkpoint_keep_last=2,
            structure_dump_interval=10,
            resume="never",
        ),
    )
    assert cfg.study.model_id == "toy_double_well"
    assert cfg.system.diffusion_steps == 200
    assert cfg.rollout.recycling_steps == 4
    assert cfg.study.reshuffle_prob == 1.0
    assert cfg.study.seed == 42
    assert cfg.study.checkpoint.interval_rounds == 25
    assert cfg.study.checkpoint.keep_last == 2
    assert cfg.study.checkpoint.resume == "never"
    assert cfg.study.structure_dump.interval_rounds == 10


def test_refused_keys_fail_at_config_boundary() -> None:
    base = {
        "name": "bad",
        "bias": {"engine": "torch", "method": "none", "kbt": 2.5, "pace": 1, "cvs": ["well"]},
        "replicas": {"configs": [{"kbt": 2.5}]},
        "study": {"opes_steer_lambda": 0.5},
    }
    with pytest.raises(ValueError, match="opes_steer_lambda"):
        CampaignConfig.from_dict(base)

    bad_pg = {
        **base,
        "study": {"shoot_mode": "pg"},
    }
    with pytest.raises(ValueError, match="Particle Gibbs"):
        CampaignConfig.from_dict(bad_pg)
