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
    assert "analyze_class_ladder_window.py" in text
    assert "r0_occupancy" in text
    assert "all_rung_occupancy" in text
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        assert "scancel" not in stripped
        assert "PAUSE" not in stripped
        assert "pkill" not in stripped
        assert "xargs" not in stripped
        if "kill" in stripped:
            assert "kill -0" in stripped


def test_oneopes_like_probe_launcher_does_not_kill_gpu_burn() -> None:
    text = (ROOT / "scripts/run_oneopes_like_probe.sh").read_text(encoding="utf-8")
    assert "xargs -r kill" not in text
    assert "Stops the gpu-burn keep-alive first" not in text
    assert "COEXIST_WITH_BURN" in text
    assert "never use gl031" in text or "Never uses gl031" in text
    assert "RESUME:-never" in text or 'RESUME="${RESUME:-never}"' in text
    assert "oneopes_like" in text
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or stripped.startswith("echo "):
            continue
        assert not stripped.startswith("scancel")
        assert "PAUSE" not in stripped
        if "kill" in stripped:
            assert "kill -0" in stripped


def test_class_ladder_slurm_submit_does_not_scancel() -> None:
    text = (ROOT / "scripts/slurm/submit_class_ladder_dense.sh").read_text(encoding="utf-8")
    assert "gres=gpu:1" in text or 'GRES="${SLURM_TRAIN_GRES:-gpu:1}"' in text
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        assert not stripped.startswith("scancel")
