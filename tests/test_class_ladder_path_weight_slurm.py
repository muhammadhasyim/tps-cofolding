"""Guardrails for path_weight class-ladder SLURM submits."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUBMIT = ROOT / "scripts/slurm/submit_class_ladder_path_weight.sh"
STEMS = {
    "chignolin": "oneopes_chignolin_stochastic_heun_dense",
    "mek1": "oneopes_mek1_fzc_stochastic_heun_dense",
    "cryptic": "oneopes_cryptic_stochastic_heun_dense",
    "1a9u": "oneopes_mdd_1a9u_stochastic_heun_dense",
    "kinase": "oneopes_kinase_dfg_stochastic_heun_dense",
}


def test_submit_path_weight_uses_local_pace100_knobs() -> None:
    text = SUBMIT.read_text(encoding="utf-8")
    assert "CLASS_LADDER_N_ROUNDS:-50000" in text
    assert "COLLECT_INTERVAL:-10" in text
    assert "CLASS_LADDER_CHECKPOINT_INTERVAL:-200" in text
    assert "CHECKPOINT_KEEP_LAST:-8" in text
    assert "regrow_path_weight.yaml" in text
    assert "deposit_weight_mode=path_weight" in text or "path_weight regrow" in text
    assert "RESUME:-auto" in text
    assert "stochastic_heun" in text


def test_path_weight_yamls_exist_for_all_class_systems() -> None:
    for stem in STEMS.values():
        path = ROOT / "data/campaigns/studies" / f"{stem}_regrow_path_weight.yaml"
        assert path.is_file(), path
        body = path.read_text(encoding="utf-8")
        assert "deposit_weight_mode: path_weight" in body
        assert "pace: 100" in body
        assert "opes_convergence_freeze" in body
        assert "enabled: false" in body
