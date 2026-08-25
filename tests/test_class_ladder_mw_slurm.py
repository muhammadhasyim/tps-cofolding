"""Guardrails for multiple-walker class-ladder SLURM submits."""

from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SUBMIT = ROOT / "scripts/slurm/submit_class_ladder_mw.sh"
YAML_NAME = {
    "chignolin": "oneopes_chignolin_mw_r0x10.yaml",
    "mek1": "oneopes_mek1_fzc_mw_r0x10.yaml",
    "cryptic": "oneopes_cryptic_mw_r0x10.yaml",
    "1a9u": "oneopes_mdd_1a9u_mw_r0x10.yaml",
    "kinase": "oneopes_kinase_dfg_mw_r0x10.yaml",
}


def test_submit_mw_uses_local_pace100_knobs() -> None:
    text = SUBMIT.read_text(encoding="utf-8")
    assert "CLASS_LADDER_N_ROUNDS:-50000" in text
    assert "COLLECT_INTERVAL:-10" in text
    assert "CLASS_LADDER_CHECKPOINT_INTERVAL:-200" in text
    assert "CHECKPOINT_KEEP_LAST:-8" in text
    assert "mw_r0x10.yaml" in text
    assert "class_ladder_mw_r0x10" in text
    assert "N_WALKERS=1" in text
    assert "RESUME:-auto" in text
    assert "stochastic_heun" in text
    assert 'OUT_ROOT:-' in text and "class_ladder_mw_r0x10_pace100_occ_only_n50k" in text
    assert "_regrow_path_weight.yaml" not in text
    assert "TPS_PHASE_TIMING" in text
    assert "TPS_PHASE_TIMING_PATH" in text
    assert "TPS_COMPILE_BATCH_PAD" in text
    assert "phase_timing.jsonl" in text


def test_mw_yamls_exist_for_all_class_systems() -> None:
    for system, name in YAML_NAME.items():
        path = ROOT / "data/campaigns/studies" / name
        assert path.is_file(), path
        campaign = yaml.safe_load(path.read_text(encoding="utf-8"))
        replicas = campaign["replicas"]
        assert replicas["mode"] == "mw", system
        assert replicas["bias_sharing"] == "per_group", system
        assert replicas.get("regrow_exchange") is None, system
        assert int(replicas["configs"][0]["n_walkers"]) == 10, system
        assert campaign["bias"]["params"]["deposit_weight_mode"] == "path_weight"
        assert campaign["bias"]["pace"] == 100
        assert campaign["study"]["fes"]["model_fes"]["tempering_mode"] == "mw"
        freeze = campaign["study"]["opes_convergence_freeze"]
        assert freeze["enabled"] is False
        assert campaign["system"].get("boltz_inference_dtype") == "bfloat16"
