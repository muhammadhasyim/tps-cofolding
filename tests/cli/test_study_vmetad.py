"""CLI registration tests for study subcommands."""

from __future__ import annotations

from typer.testing import CliRunner

from tps_cofolding.cli.main import app


def test_study_vmetad_command_registered() -> None:
    runner = CliRunner()
    result = runner.invoke(app, ["study", "vmetad", "mdd", "--target", "1a9u", "--output", "/tmp/vmetad_test"])
    assert result.exit_code == 0
    assert "VMetaD study" in result.stdout
    assert "ligand_rho" in result.stdout
