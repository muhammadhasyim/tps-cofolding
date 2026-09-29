"""Regression checks for local sigma-pilot orchestration."""

from __future__ import annotations

from pathlib import Path


def test_sigma_pilot_script_uses_per_gpu_exclusivity() -> None:
    text = Path("scripts/run_sigma_pilot_local.sh").read_text(encoding="utf-8")
    assert "_wait_for_free_gpu" in text
    assert "GPU_JOB_PID" in text
    assert "removing stale pilot output" in text


def test_sigma_pilot_defaults_disable_companion_burn() -> None:
    text = Path("scripts/run_sigma_pilot_local.sh").read_text(encoding="utf-8")
    assert 'GPU_BURN_COMPANION="${GPU_BURN_COMPANION:-0}"' in text
