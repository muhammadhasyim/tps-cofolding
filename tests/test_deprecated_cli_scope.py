"""The command line holds the supported commands only; the deprecation helper warns."""

from __future__ import annotations


from typer.testing import CliRunner

from tps_cofolding.cli.main import app


def test_suite_cli_is_unregistered() -> None:
    runner = CliRunner()
    result = runner.invoke(app, ["suite", "--help"])
    assert result.exit_code != 0


def test_deprecated_study_commands_are_unregistered() -> None:
    runner = CliRunner()
    for command in ("vmetad", "funnel-metad", "opes-explore"):
        result = runner.invoke(app, ["study", command, "--help"])
        assert result.exit_code != 0, command


def test_commands_that_called_scripts_outside_the_package_are_unregistered() -> None:
    runner = CliRunner()
    for command in ("prep", "ref-fes", "eval", "plot", "study"):
        result = runner.invoke(app, [command, "--help"])
        assert result.exit_code != 0, command
