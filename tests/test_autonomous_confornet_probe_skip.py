"""Orchestrator skips VRAM probes when a target shoot batch is already certified."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ORCHESTRATOR = ROOT / "scripts/autonomous_confornet_shoot_batch.sh"
STATE = ROOT / "scripts/confornet_shoot_batch_state.py"


def test_orchestrator_calls_certified_batch_before_probe_ladder() -> None:
    text = ORCHESTRATOR.read_text(encoding="utf-8")
    assert "certified-batch" in text
    assert "skip probe" in text
    assert 'FORCE_PROBE="${FORCE_PROBE:-0}"' in text
    assert "--skip-sec" in text


def test_state_module_exposes_certified_batch_command() -> None:
    text = STATE.read_text(encoding="utf-8")
    assert "certified_shoot_batch_for_target" in text
    assert "promote_target_certification" in text
    assert '"certified-batch"' in text
