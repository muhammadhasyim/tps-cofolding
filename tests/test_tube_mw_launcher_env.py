"""Guardrails for tube MW + replica-exchange local launcher."""

from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "scripts/run_tube_mw_local.sh"
TUBE_MW_YAMLS = {
    "mek1": "oneopes_mek1_fzc_tube_mw_exchange_test.yaml",
    "1a9u": "oneopes_mdd_1a9u_tube_mw_exchange_test.yaml",
    "mek1_pocket_plddt": "oneopes_mek1_fzc_tube_mw_pocket_plddt.yaml",
    "1a9u_pocket_plddt": "oneopes_mdd_1a9u_tube_mw_pocket_plddt.yaml",
    "mek1_opes_steer": "oneopes_mek1_fzc_tube_mw_opes_steer.yaml",
}


def test_pergroup_launcher_starts_fresh_and_uses_per_group_yaml() -> None:
    script = ROOT / "scripts/run_mek1_geom_pergroup.sh"
    text = script.read_text(encoding="utf-8")
    assert "mek1_a05_pace1_geom_pergroup.yaml" in text
    assert "--resume never" in text
    assert "bias_sharing=per_group" in text or "per_group" in text


def test_tube_mw_launcher_sets_throughput_env() -> None:
    text = LAUNCHER.read_text(encoding="utf-8")
    assert "scripts/pixi/env.sh" in text
    assert "TPS_COMPILE_BATCH_PAD" in text
    assert "TPS_CROSS_REPLICA_SHOOT_BATCH" in text
    assert "TPS_PHASE_TIMING" in text
    assert "phase_timing.jsonl" in text
    assert "reshuffle-prob 0.0" in text
    assert "oneopes_mdd_1a9u_tube_mw_exchange_test.yaml" in text
    assert "oneopes_mek1_fzc_tube_mw_pocket_plddt.yaml" in text
    assert "oneopes_mdd_1a9u_tube_mw_pocket_plddt.yaml" in text
    assert "VARIANT" in text
    assert "tube_mw_pocket_plddt" in text
    assert "[1a9u]=148" in text
    assert "[mek1]=148" in text


def test_tube_mw_yamls_match_mek1_recipe() -> None:
    for system, name in TUBE_MW_YAMLS.items():
        path = ROOT / "data/campaigns/studies" / name
        assert path.is_file(), f"{system}: missing {path}"
        campaign = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert campaign["study"]["tube_prob"] == 1.0, system
        assert campaign["study"]["reshuffle_prob"] == 0.0, system
        assert campaign["replicas"]["mode"] == "mw", system
        assert campaign["replicas"]["bias_sharing"] == "per_group", system
        assert campaign["replicas"]["exchange_interval"] == 1, system
        assert "regrow_exchange" not in campaign["replicas"], system
        assert int(campaign["replicas"]["configs"][0]["n_walkers"]) == 10, system
        assert campaign["bias"]["params"]["deposit_weight_mode"] == "vanilla", system
        assert campaign["system"].get("boltz_inference_dtype") == "bfloat16", system
