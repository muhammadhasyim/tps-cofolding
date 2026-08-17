"""Guardrails for stochastic-Heun class-ladder SLURM submits."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUBMIT = ROOT / "scripts/slurm/submit_class_ladder_dense.sh"


def test_submit_uses_flexible_gpu_and_does_not_scancel() -> None:
    text = SUBMIT.read_text(encoding="utf-8")
    assert "l40s_public,h200_public,a100_chemistry" in text
    assert 'GRES="${SLURM_TRAIN_GRES:-gpu:1}"' in text
    assert "gpu:l40s:1" not in text
    assert "scancel" not in text or "never scancel" in text
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        assert not stripped.startswith("scancel")
        assert "HOST=gl031" not in stripped


def test_submit_sizes_wall_and_mem_per_class() -> None:
    text = SUBMIT.read_text(encoding="utf-8")
    assert '[chignolin]="24:00:00"' in text
    assert '[mek1]="6-00:00:00"' in text
    assert '[1a9u]="6-00:00:00"' in text
    assert '[cryptic]="47:00:00"' in text
    assert '[kinase]="47:00:00"' in text
    assert '[mek1]="200G"' in text
    assert '[1a9u]="200G"' in text
    assert '[mek1]="gpu168"' in text
    assert '[cryptic]="gpu48"' in text
    assert '[chignolin]="gpu48"' in text
    assert "stochastic_heun" in text
    assert "CHECKPOINT_INTERVAL" in text


def test_dense_yamls_exist_for_all_class_systems() -> None:
    names = {
        "chignolin": "oneopes_chignolin_stochastic_heun_dense.yaml",
        "mek1": "oneopes_mek1_fzc_stochastic_heun_dense.yaml",
        "cryptic": "oneopes_cryptic_stochastic_heun_dense.yaml",
        "1a9u": "oneopes_mdd_1a9u_stochastic_heun_dense.yaml",
        "kinase": "oneopes_kinase_dfg_stochastic_heun_dense.yaml",
    }
    for name in names.values():
        path = ROOT / "data/campaigns/studies" / name
        assert path.is_file(), path
        body = path.read_text(encoding="utf-8")
        assert "integrator: stochastic_heun" in body
