"""Round 4 WS16: suite CLI command registration."""

from __future__ import annotations

from typer.testing import CliRunner

from tps_cofolding.cli.main import app


def test_suite_baseline_command_registered() -> None:
    """Bug: baseline subcommands existed but were never attached to suite_app."""
    runner = CliRunner()
    result = runner.invoke(app, ["suite", "baseline", "--help"])
    assert result.exit_code == 0, result.output
    assert "iid" in result.output
    assert "plain-tps" in result.output


def test_suite_plot_coverage_command_registered() -> None:
    """Bug: plot-coverage existed but was not registered on suite_app."""
    runner = CliRunner()
    result = runner.invoke(app, ["suite", "plot-coverage", "--help"])
    assert result.exit_code == 0, result.output
    assert "--results-dir" in result.output
