"""Guardrails: class-ladder launchers must share wrap GPUs with gpu-burn."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_probe_launcher_does_not_kill_gpu_burn() -> None:
    text = (ROOT / "scripts/run_class_ladder_probes.sh").read_text(encoding="utf-8")
    assert "xargs -r kill" not in text
    assert "Stops the gpu-burn keep-alive first" not in text
    assert "COEXIST_WITH_BURN" in text
    assert "never use gl031" in text or "Never uses gl031" in text


def test_window_launcher_does_not_kill_gpu_burn() -> None:
    text = (ROOT / "scripts/run_class_ladder_window.sh").read_text(encoding="utf-8")
    assert "xargs -r kill" not in text
    assert "pgrep -f" not in text
    assert "COEXIST_WITH_BURN" in text
    assert "gpu_burn" in text


def test_dense_mbar_monitor_does_not_kill_gpu_burn() -> None:
    text = (ROOT / "scripts/monitor_class_ladder_dense.sh").read_text(encoding="utf-8")
    assert "xargs -r kill" not in text
    assert "scancel" not in text
    assert "gpu_burn.py" in text
    assert "PAUSE" not in text
    assert "analyze_class_ladder_window.py" in text
