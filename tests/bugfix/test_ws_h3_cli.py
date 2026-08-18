"""WS-H3 bug audit: behavioral tests for study and suite CLI commands."""

from __future__ import annotations

import json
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


def test_suite_score_defaults_output_to_run_dir(
    runner: CliRunner, tmp_path: Path
) -> None:
    manifest_path, run_dir = _build_synthetic_run(tmp_path)

    result = runner.invoke(
        app,
        [
            "suite",
            "score",
            "--manifest",
            str(manifest_path),
            "--run-dir",
            str(run_dir),
        ],
    )

    assert result.exit_code == 0, result.output
    metrics_path = run_dir / "metrics.json"
    assert metrics_path.is_file(), result.output
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert metrics["case_id"] == "ws_h3_synthetic"
    assert "metrics written to:" in result.output


def _assert_clean_cli_error(result) -> None:
    """Typer/Click report validation failures as SystemExit(2), not tracebacks."""
    assert result.exit_code != 0
    assert "Traceback" not in result.output


def test_suite_score_missing_ensemble_coords_is_clean_error(
    runner: CliRunner, tmp_path: Path
) -> None:
    manifest_path, run_dir = _build_synthetic_run(tmp_path)
    ensemble_path = run_dir / "tps_terminal_ensemble.npz"
    ensemble_path.unlink()
    np.savez(ensemble_path, weights=np.ones(3))

    result = runner.invoke(
        app,
        [
            "suite",
            "score",
            "--manifest",
            str(manifest_path),
            "--run-dir",
            str(run_dir),
        ],
    )

    _assert_clean_cli_error(result)
    cleaned = _clean_cli_output(result.output)
    assert "coords" in cleaned.lower()


def test_suite_score_bad_pb_valid_npz_is_clean_error(
    runner: CliRunner, tmp_path: Path
) -> None:
    manifest_path, run_dir = _build_synthetic_run(tmp_path)
    missing_npz = tmp_path / "missing_pb_valid.npz"

    result = runner.invoke(
        app,
        [
            "suite",
            "score",
            "--manifest",
            str(manifest_path),
            "--run-dir",
            str(run_dir),
            "--pb-valid-npz",
            str(missing_npz),
        ],
    )

    _assert_clean_cli_error(result)
    cleaned = _clean_cli_output(result.output)
    assert "--pb-valid-npz" in cleaned
    assert missing_npz.name in cleaned


def test_suite_score_bad_opes_fes_npz_is_clean_error(
    runner: CliRunner, tmp_path: Path
) -> None:
    manifest_path, run_dir = _build_synthetic_run(tmp_path)
    missing_npz = tmp_path / "missing_opes_fes.npz"

    result = runner.invoke(
        app,
        [
            "suite",
            "score",
            "--manifest",
            str(manifest_path),
            "--run-dir",
            str(run_dir),
            "--opes-fes-npz",
            str(missing_npz),
        ],
    )

    _assert_clean_cli_error(result)
    cleaned = _clean_cli_output(result.output)
    assert "--opes-fes-npz" in cleaned
    assert missing_npz.name in cleaned


# --- study_commands.py --------------------------------------------------------


@pytest.mark.parametrize(
    ("command", "benchmark"),
    [
        ("vmetad", "gb99dms"),
        ("funnel-metad", "torchmd"),
        ("opes-explore", "mdd"),
    ],
)
def test_study_rejects_unsupported_benchmark(
    runner: CliRunner, command: str, benchmark: str
) -> None:
    argv = [
        "study",
        command,
        benchmark,
        "--target",
        "1a9u",
    ]
    if command == "opes-explore":
        argv.extend(["--yaml", "campaign.yaml", "--output", "/tmp/out"])

    result = runner.invoke(app, argv)

    _assert_clean_cli_error(result)
    assert benchmark in result.output.lower() or benchmark.upper() in result.output


def test_study_vmetad_rejects_non_mapping_campaign_yaml(
    runner: CliRunner, tmp_path: Path
) -> None:
    bad_yaml = tmp_path / "bad_vmetad.yaml"
    bad_yaml.write_text("- not_a_mapping\n", encoding="utf-8")

    result = runner.invoke(
        app,
        [
            "study",
            "vmetad",
            "mdd",
            "--target",
            "1a9u",
            "--yaml",
            str(bad_yaml),
        ],
    )

    _assert_clean_cli_error(result)
    assert "invalid campaign YAML" in result.output


def test_study_vmetad_normalizes_target_in_output_dir(
    runner: CliRunner, tmp_path: Path
) -> None:
    campaign = tmp_path / "vmetad.yaml"
    campaign.write_text(
        yaml.safe_dump(
            {
                "vmetad": {"reweight_cv_x": "ligand_rho", "reweight_cv_y": "pocket_rho"},
                "bias": {
                    "method": "opes_metad",
                    "cvs": ["ligand_rho", "pocket_rho"],
                    "walls": [],
                },
            }
        ),
        encoding="utf-8",
    )
    output_dir = tmp_path / "out"

    result = runner.invoke(
        app,
        [
            "study",
            "vmetad",
            "mdd",
            "--target",
            " 1A9U ",
            "--yaml",
            str(campaign),
            "--output",
            str(output_dir),
        ],
    )

    assert result.exit_code == 0, result.output
    assert (output_dir / "1a9u").is_dir()


def test_study_oneopes_forwards_dry_run_flag(runner: CliRunner) -> None:
    captured: list[list[str]] = []

    def fake_main(argv: list[str]) -> int:
        captured.append(list(argv))
        return 0

    with patch(
        "tps_cofolding.evaluation.tps.studies.oneopes.main",
        side_effect=fake_main,
    ):
        result = runner.invoke(
            app,
            [
                "study",
                "oneopes",
                "--yaml",
                "data/campaigns/studies/oneopes_chignolin.yaml",
                "--output",
                "/tmp/oneopes_out",
                "--n-rounds",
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
            "data/campaigns/studies/oneopes_chignolin.yaml",
            "--output",
            "/tmp/oneopes_out",
            "--n-rounds",
            "3",
            "--device",
            "cpu",
            "--dry-run",
        ]
    ]


def test_study_oneopes_missing_yaml_is_clean_error(
    runner: CliRunner, tmp_path: Path
) -> None:
    missing_yaml = tmp_path / "missing_oneopes.yaml"

    result = runner.invoke(
        app,
        [
            "study",
            "oneopes",
            "--yaml",
            str(missing_yaml),
            "--dry-run",
        ],
    )

    _assert_clean_cli_error(result)
    assert missing_yaml.name in _clean_cli_output(result.output)


def test_study_opes_explore_missing_yaml_is_clean_error(
    runner: CliRunner, tmp_path: Path
) -> None:
    missing_yaml = tmp_path / "missing_opes_explore.yaml"
    output_dir = tmp_path / "opes_out"
    output_dir.mkdir()

    result = runner.invoke(
        app,
        [
            "study",
            "opes-explore",
            "torchmd",
            "--target",
            "chignolin",
            "--yaml",
            str(missing_yaml),
            "--output",
            str(output_dir),
        ],
    )

    _assert_clean_cli_error(result)
    assert missing_yaml.name in _clean_cli_output(result.output)
