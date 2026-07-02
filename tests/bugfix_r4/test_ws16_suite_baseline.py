"""Round 4 WS16: suite baseline import and CLI error handling."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from tps_cofolding.cli.main import app


def test_suite_baseline_module_imports() -> None:
    """Bug: suite_baseline imported missing _resolve_native_reference_state."""
    from tps_cofolding.cli import suite_baseline  # noqa: F401


def test_baseline_iid_missing_manifest_is_clean_error(tmp_path: Path) -> None:
    runner = CliRunner()
    missing_manifest = tmp_path / "missing.yaml"
    result = runner.invoke(
        app,
        [
            "suite",
            "baseline",
            "iid",
            "--manifest",
            str(missing_manifest),
            "--yaml",
            str(tmp_path / "campaign.yaml"),
            "--output",
            str(tmp_path / "out"),
        ],
    )
    assert result.exit_code != 0
    assert "Traceback" not in result.output
    assert "No such file" in result.output or str(missing_manifest) in result.output
