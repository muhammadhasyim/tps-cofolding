"""WS-H3 bug audit: behavioral tests for study and suite CLI commands."""

from __future__ import annotations

import re
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import yaml
from typer.testing import CliRunner

from tps_cofolding.cli.main import app


def _clean_cli_output(output: str) -> str:
    """Strip ANSI and Click box-drawing chars so wrapped paths stay matchable."""
    no_ansi = re.sub(r"\x1b\[[0-9;]*m", "", output)
    return re.sub(r"[\s│╭╮╰╯─]+", "", no_ansi)


def _write_x1_cache(path: Path, coords: np.ndarray) -> None:
    np.savez(
        path,
        x1=coords.astype(np.float32),
        atom_mask=np.ones(len(coords), dtype=np.float32),
        cache_version="test",
        x1_source="test",
        pdb_id="test",
        target_name="test",
        h_provenance="test",
    )


def _reference_coords() -> np.ndarray:
    return np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def _build_synthetic_run(tmp_path: Path) -> tuple[Path, Path]:
    ref = _reference_coords()
    cache_path = tmp_path / "ref_a.npz"
    _write_x1_cache(cache_path, ref)

    manifest_path = tmp_path / "case.yaml"
    manifest_path.write_text(
        yaml.safe_dump(
            {
                "id": "ws_h3_synthetic",
                "tier": "multistate",
                "references": {"A": {"native_x1_npz": str(cache_path)}},
                "target_state": "A",
                "thresholds": {"tau_rmsd_nm": 0.5},
                "budget": {"b": 3, "n_boot": 50},
                "cv": [],
            }
        ),
        encoding="utf-8",
    )

    rng = np.random.default_rng(7)
    n = 6
    coords = ref[None] + 0.02 * rng.standard_normal((n, ref.shape[0], 3))
    weights = np.ones(n, dtype=np.float64)

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    np.savez(run_dir / "tps_terminal_ensemble.npz", coords=coords, weights=weights)
    return manifest_path, run_dir


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


# --- suite_commands.py --------------------------------------------------------


def _assert_clean_cli_error(result) -> None:
    """Typer/Click report validation failures as SystemExit(2), not tracebacks."""
    assert result.exit_code != 0
    assert "Traceback" not in result.output


# --- study_commands.py --------------------------------------------------------


def test_run_forwards_dry_run_flag(runner: CliRunner) -> None:
    captured: list[list[str]] = []

    def fake_main(argv: list[str]) -> int:
        captured.append(list(argv))
        return 0

    with patch(
        "tps_cofolding.campaign.driver.main",
        side_effect=fake_main,
    ):
        result = runner.invoke(
            app,
            [
                "run",
                "examples/toy_double_well/iid.yaml",
                "--output",
                "/tmp/oneopes_out",
                "--rounds",
                "3",
                "--device",
                "cpu",
                "--dry-run",
            ],
        )

    assert result.exit_code == 0, result.output
    assert captured == [
        [
            "--yaml",
            "examples/toy_double_well/iid.yaml",
            "--output",
            "/tmp/oneopes_out",
            "--n-rounds",
            "3",
            "--dry-run",
            "--device",
            "cpu",
        ]
    ]


def test_run_missing_yaml_is_clean_error(
    runner: CliRunner, tmp_path: Path
) -> None:
    missing_yaml = tmp_path / "missing_oneopes.yaml"

    result = runner.invoke(
        app,
        [
            "run",
            str(missing_yaml),
            "--output",
            str(tmp_path / "out"),
            "--rounds",
            "1",
            "--dry-run",
        ],
    )

    _assert_clean_cli_error(result)
    assert missing_yaml.name in _clean_cli_output(result.output)
