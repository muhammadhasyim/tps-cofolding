"""Companion gpu_burn gate and Slurm-safe launch for Gmail-flagged chignolin cells."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]
_HELPER = _REPO / "scripts" / "slurm" / "lib" / "gpu_burn_companion.sh"
_SLURM = _REPO / "scripts" / "slurm" / "run_oneopes_ablation_array.slurm"


def _bash(script: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    merged = os.environ.copy()
    if env:
        merged.update(env)
    return subprocess.run(
        ["bash", "-c", script],
        cwd=_REPO,
        env=merged,
        text=True,
        capture_output=True,
        check=False,
    )


def _needed(env: dict[str, str]) -> str:
    result = _bash(
        f"source '{_HELPER}' && gpu_burn_companion_needed && echo yes || echo no",
        env=env,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout.strip().splitlines()[-1]


def test_helper_exists() -> None:
    assert _HELPER.is_file()


@pytest.mark.parametrize(
    ("target", "expected"),
    [
        ("chignolin", "yes"),
        ("mek1", "no"),
        ("1a9u", "no"),
        ("kinase", "no"),
        ("cryptic", "no"),
        ("PF0708", "no"),
        ("OCC_13226", "no"),
        ("ptsG", "no"),
    ],
)
def test_companion_defaults_on_for_chignolin_only(target: str, expected: str) -> None:
    env = {key: value for key, value in os.environ.items() if key != "GPU_BURN_COMPANION"}
    env["TARGET"] = target
    result = _bash(
        f"unset GPU_BURN_COMPANION; source '{_HELPER}' && "
        "gpu_burn_companion_needed && echo yes || echo no",
        env=env,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().splitlines()[-1] == expected


def test_companion_force_on_and_off() -> None:
    assert _needed({"TARGET": "mek1", "GPU_BURN_COMPANION": "1"}) == "yes"
    assert _needed({"TARGET": "chignolin", "GPU_BURN_COMPANION": "0"}) == "no"


def test_start_cmd_is_slurm_safe_device0_util75() -> None:
    result = _bash(
        f"source '{_HELPER}' && gpu_burn_companion_start_cmd",
        env={"TARGET": "chignolin", "SLURM_JOB_ID": "testjob"},
    )
    assert result.returncode == 0, result.stderr
    cmd = result.stdout
    assert "env -u CUDA_VISIBLE_DEVICES" not in cmd
    assert "gpu_burn_start_device" not in cmd
    assert "--device 0" in cmd
    assert "--target-util 75" in cmd
    assert "--max-vram-mb 512" in cmd
    assert "gpu-light" in cmd
    assert "gpu-burn" in cmd or "gpu_burn.py" in cmd


def test_helper_start_preserves_cuda_visible_devices() -> None:
    text = _HELPER.read_text(encoding="utf-8")
    assert "env -u CUDA_VISIBLE_DEVICES" not in text
    assert not any(line.lstrip().startswith("gpu_burn_start_device") for line in text.splitlines())
    assert "--device 0" in text
    assert "CUDA_VISIBLE_DEVICES" in text
    assert "gpu_burn_companion_stop" in text
    assert "GPU_BURN_TARGET_UTIL:-75" in text
    assert "GPU_BURN_MAX_VRAM_MB:-512" in text


def test_slurm_sources_helper_starts_before_oneopes_and_traps_exit() -> None:
    text = _SLURM.read_text(encoding="utf-8")
    assert "scripts/slurm/lib/gpu_burn_companion.sh" in text
    assert "gpu_burn_companion_needed" in text
    assert "gpu_burn_companion_start" in text
    assert "gpu_burn_companion_stop" in text
    assert "gpu_burn_companion" in text
    start_at = text.index("gpu_burn_companion_start")
    oneopes_at = text.index("python -m tps_cofolding.evaluation.tps.studies.oneopes")
    assert start_at < oneopes_at
    assert "trap" in text
    assert "EXIT" in text
    assert "ERR" in text
    assert "INT" in text
    assert "watch_gpu_util_gpu_burn.sh" not in text
    assert "env -u CUDA_VISIBLE_DEVICES" not in text
