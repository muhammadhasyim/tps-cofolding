"""Workstream G bugfix tests for tps_cofolding/cli/main.py."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from typer.testing import CliRunner

from tps_cofolding.cli.main import app


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


@pytest.mark.skip(reason="prep torchmd was removed; this branch only ships prep mdd")
def test_prep_torchmd_runs_reference_md_and_caches(runner: CliRunner) -> None:
    """Both prep steps must run; reference_md must not exit before caches."""
    call_log: list[str] = []

    def fake_call(script: str, argv: list[str]) -> int:
        call_log.append(script)
        assert script == "download_torchmd_protein_thermodynamics.py"
        assert argv == ["--proteins", "chignolin"]
        return 0

    build_main = MagicMock(return_value=0)

    with (
        patch("tps_cofolding.cli.main._call_script", side_effect=fake_call),
        patch(
            "tps_cofolding.data.torchmd_build_caches.main",
            build_main,
            create=True,
        ),
    ):
        result = runner.invoke(
            app,
            ["prep", "torchmd", "--target", "chignolin", "--components", "reference_md,caches"],
        )

    assert result.exit_code == 0, result.output
    assert call_log == ["download_torchmd_protein_thermodynamics.py"]
    build_main.assert_called_once_with(["--target", "chignolin"])


def test_plot_dispatch_passes_output_dir(runner: CliRunner) -> None:
    captured: dict[str, list[str]] = {}

    def fake_run(script: str, argv: list[str]) -> None:
        captured["script"] = [script]
        captured["argv"] = list(argv)
        raise SystemExit(0)

    with patch("tps_cofolding.cli.main._run_script", side_effect=fake_run):
        result = runner.invoke(
            app,
            [
                "plot",
                "--target",
                "1a9u",
                "--run-dir",
                "/tmp/run_out",
                "mdd",
            ],
        )

    assert result.exit_code == 0, result.output
    assert captured["script"] == ["regen_mdd_tps_fes_plots.py"]
    assert "--output-dir" in captured["argv"]
    assert "/tmp/run_out" in captured["argv"]
    assert "--run-dir" not in captured["argv"]


@pytest.mark.skip(reason="plot torchmd was removed; this branch only ships plot mdd")
def test_plot_torchmd_uses_torchmd_regen_script(runner: CliRunner) -> None:
    captured: dict[str, list[str]] = {}

    def fake_run(script: str, argv: list[str]) -> None:
        captured["script"] = [script]
        captured["argv"] = list(argv)
        raise SystemExit(0)

    with patch("tps_cofolding.cli.main._run_script", side_effect=fake_run):
        result = runner.invoke(
            app,
            [
                "plot",
                "--target",
                "chignolin",
                "--run-dir",
                "/tmp/torchmd_run",
                "torchmd",
            ],
        )

    assert result.exit_code == 0, result.output
    assert captured["script"] == ["regen_torchmd_tps_fes_plots.py"]


def test_prep_mdd_no_dead_1a9u_fallback(runner: CliRunner) -> None:
    """Unknown targets must fail without silently falling back to prep_mdd_1a9u.sh."""
    with patch("tps_cofolding.cli.main.subprocess.call", return_value=0) as mock_call:
        result = runner.invoke(app, ["prep", "mdd", "--target", "zzzz"])

    assert result.exit_code == 1
    assert "No dedicated prep script" in result.output
    mock_call.assert_not_called()


def test_eval_dispatch_forwards_integrator_and_n_sde_steps(runner: CliRunner) -> None:
    captured: dict[str, list[str]] = {}

    def fake_run(script: str, argv: list[str]) -> None:
        captured["script"] = [script]
        captured["argv"] = list(argv)
        raise SystemExit(0)

    with patch("tps_cofolding.cli.main._run_script", side_effect=fake_run):
        result = runner.invoke(
            app,
            [
                "eval",
                "mdd",
                "--target",
                "ubiquitin",
                "--yaml",
                "campaign.yaml",
                "--output",
                "/tmp/out",
                "--integrator",
                "euler",
                "--n-sde-steps",
                "24",
            ],
        )

    assert result.exit_code == 0, result.output
    argv = captured["argv"]
    assert "--integrator" in argv
    assert argv[argv.index("--integrator") + 1] == "euler"
    assert "--n-sde-steps" in argv
    assert argv[argv.index("--n-sde-steps") + 1] == "24"
