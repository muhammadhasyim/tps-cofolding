"""Campaign monitoring scripts stay aligned with ConforNet VRAM rules."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AGENT_LOOP = ROOT / "scripts/confornet_vram_agent_loop.sh"
ORCHESTRATOR = ROOT / "scripts/autonomous_confornet_shoot_batch.sh"
GATE_PY = ROOT / "scripts/monitor_gpu_saturation_gate.py"
TRACKER = ROOT / "scripts/track_confornet_vram_sweep.sh"


def test_agent_loop_tick_prompt_covers_autonomous_campaign_rules() -> None:
    text = AGENT_LOOP.read_text(encoding="utf-8")
    assert "AGENT_LOOP_TICK_confornet_vram" in text
    assert "autonomous_confornet_shoot_batch.sh" in text
    assert "monitor_gpu_saturation_gate.py" in text
    assert "GATE_ONLY=1" in text
    assert "shoot_batch_sweep.json" in text
    assert "FORCE_PROBE=1" in text
    assert "skip probe" in text.lower() or "Skip the VRAM probe" in text


def test_agent_loop_watches_status_artifacts_and_orchestrator() -> None:
    text = AGENT_LOOP.read_text(encoding="utf-8")
    assert "STATUS.md" in text
    assert "STATUS.json" in text
    assert "orchestrator.log" in text
    assert "summary.csv" in text
    assert "track_confornet_vram_sweep.sh" in text


def test_orchestrator_gate_uses_skip_sec_with_monitor() -> None:
    text = ORCHESTRATOR.read_text(encoding="utf-8")
    assert "--skip-sec" in text
    assert "GATE_SKIP_SEC" in text
    assert "certified-batch" in text


def test_gate_script_supports_skip_sec_flag() -> None:
    text = GATE_PY.read_text(encoding="utf-8")
    assert '"--skip-sec"' in text or "'--skip-sec'" in text
    assert "apply_skip_sec" in text


def test_tracker_polls_autonomous_and_gate_processes() -> None:
    text = TRACKER.read_text(encoding="utf-8")
    assert "monitor_gpu_saturation_gate" in text
    assert "bench_oneopes_round.py" in text
    assert "autonomous_confornet_shoot_batch.sh" in text
    assert "STATUS.json" in text


def test_restart_script_one_shot_launcher() -> None:
    path = ROOT / "scripts/restart_confornet_vram_campaign.sh"
    assert path.is_file()
    text = path.read_text(encoding="utf-8")
    assert "GATE_ONLY=1" in text
    assert 'FORCE_PROBE="${FORCE_PROBE:-0}"' in text  # off unless the caller asks for it
    assert "certified-batch" in text or "certified probe skip" in text
    assert "STRIP_BOGUS_GATE_FAILS" in text
    assert "autonomous_confornet_shoot_batch.sh" in text
