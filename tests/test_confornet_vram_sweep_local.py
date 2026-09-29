"""Guardrails for the local ConforNet VRAM / saturation sweep."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "scripts/run_confornet_vram_sweep_local.sh"
GATE_SH = ROOT / "scripts/monitor_gpu_saturation_gate.sh"
GATE_PY = ROOT / "scripts/monitor_gpu_saturation_gate.py"

TARGETS = ("PF0708", "OCC_13226", "TSIB_1728", "TM_1701", "mdfA", "ptsG")


def test_gate_scripts_exist() -> None:
    assert GATE_SH.is_file()
    assert GATE_PY.is_file()
    text = GATE_SH.read_text(encoding="utf-8")
    assert "monitor_gpu_saturation_gate.py" in text


def test_orchestrator_covers_six_composite_targets_on_gl047() -> None:
    text = LAUNCHER.read_text(encoding="utf-8")
    assert "HOST" in text
    assert "gl047" in text
    for target in TARGETS:
        assert target in text
        yaml_name = f"oneopes_confornets_{target}_opes_composite_pt_metad.yaml"
        assert yaml_name in text or "${TARGET}" in text
    assert "PF0708" in text and "OCC_13226" in text
    assert "TSIB_1728" in text and "TM_1701" in text
    assert "mdfA" in text and "ptsG" in text


def test_orchestrator_pauses_burn_and_uses_campaign_pad() -> None:
    text = LAUNCHER.read_text(encoding="utf-8")
    assert "PAUSE" in text
    assert "gpu_burn.py" in text
    assert "--compile-mode" in text
    assert 'COMPILE_MODE="${COMPILE_MODE:-campaign}"' in text
    assert "sweep_of3p_shoot_batch.py" in text
    assert "monitor_gpu_saturation_gate" in text
    assert "summary.csv" in text
    assert "TPS_CROSS_REPLICA_SHOOT_BATCH" in text or "shoot_batch" in text
    assert "outputs/profile/confornet_vram" in text
