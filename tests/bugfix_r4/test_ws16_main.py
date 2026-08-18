"""Round 4 WS16: root CLI prep dispatch bugs."""

from __future__ import annotations

from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from tps_cofolding.cli.main import app


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


@pytest.mark.skip(reason="prep torchmd / --components were removed; this branch only ships prep mdd")
def test_prep_torchmd_rejects_unknown_components(runner: CliRunner) -> None:
    """Bug: unknown --components values exited 0 without running any prep step."""
    with patch("tps_cofolding.cli.main._call_script") as mock_call:
        result = runner.invoke(
            app,
            ["prep", "torchmd", "--target", "chignolin", "--components", "bogus"],
        )

    assert result.exit_code != 0
    assert "unknown prep component" in result.output.lower()
    mock_call.assert_not_called()
