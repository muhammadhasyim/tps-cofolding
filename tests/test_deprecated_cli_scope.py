"""Public CLI and deprecation helper stay aligned with the supported core."""

from __future__ import annotations

import warnings

from typer.testing import CliRunner

from tps_cofolding._deprecation import warn_deprecated
from tps_cofolding.cli.main import app


def test_warn_deprecated_emits_warning() -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        warn_deprecated("example.module", replacement="supported.module")
    assert caught
    assert issubclass(caught[0].category, DeprecationWarning)
    assert "example.module" in str(caught[0].message)
    assert "supported.module" in str(caught[0].message)


def test_suite_cli_is_unregistered() -> None:
    runner = CliRunner()
    result = runner.invoke(app, ["suite", "--help"])
    assert result.exit_code != 0


def test_deprecated_study_commands_are_unregistered() -> None:
    runner = CliRunner()
    for command in ("vmetad", "funnel-metad", "opes-explore"):
        result = runner.invoke(app, ["study", command, "--help"])
        assert result.exit_code != 0, command


def test_study_help_lists_replica_exchange() -> None:
    runner = CliRunner()
    result = runner.invoke(app, ["study", "--help"])
    assert result.exit_code == 0
    assert "replica-exchange" in result.output
    assert "oneopes" not in result.output.lower()


def test_study_replica_exchange_is_registered() -> None:
    runner = CliRunner()
    result = runner.invoke(app, ["study", "replica-exchange", "--help"])
    assert result.exit_code == 0
    assert "replica-exchange" in result.output.lower() or "replica exchange" in result.output.lower()
    assert "OneOPES" not in result.output


def test_study_oneopes_remains_registered_as_alias() -> None:
    runner = CliRunner()
    result = runner.invoke(app, ["study", "oneopes", "--help"])
    assert result.exit_code == 0
    assert "replica-exchange" in result.output.lower() or "replica exchange" in result.output.lower()
