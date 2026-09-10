"""Smoke test for the composite FES replay CLI."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "replay_composite_fes_from_checkpoint.py"


def test_replay_script_help() -> None:
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "--help"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "--estimator" in proc.stdout
    assert "state_replay" in proc.stdout
    assert "composite" in proc.stdout
