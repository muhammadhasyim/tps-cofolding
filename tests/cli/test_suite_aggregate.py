"""End-to-end tests for ``tps-cofolding suite aggregate``."""

from __future__ import annotations

import json
from pathlib import Path

import typer
from typer.testing import CliRunner

from tps_cofolding.cli.suite_aggregate import register_aggregate_command


def _write_metrics(
    path: Path,
    *,
    case_id: str,
    tier: str,
    success_at_b: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "case_id": case_id,
        "tier": tier,
        "n_terminal_samples": 10,
        "recall": {"success_at_b": success_at_b},
        "stratification": {},
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


class TestSuiteAggregateCli:
    def test_aggregate_writes_report(self, tmp_path: Path) -> None:
        _write_metrics(
            tmp_path / "case_a" / "metrics.json",
            case_id="case_a",
            tier="multistate",
            success_at_b=1.0,
        )
        _write_metrics(
            tmp_path / "case_b" / "metrics.json",
            case_id="case_b",
            tier="multistate",
            success_at_b=0.5,
        )

        output_path = tmp_path / "aggregate_report.json"
        suite_app = typer.Typer()

        @suite_app.command("score")
        def _score_stub() -> None:
            """Stub so Typer keeps aggregate as a named subcommand."""

        register_aggregate_command(suite_app)

        result = CliRunner().invoke(
            suite_app,
            [
                "aggregate",
                "--results-dir",
                str(tmp_path),
                "--output",
                str(output_path),
            ],
        )
        if result.exit_code != 0:
            raise AssertionError(
                f"CLI failed (exit={result.exit_code}): "
                f"output={result.output!r} exception={result.exception!r}"
            )

        assert output_path.is_file(), f"expected {output_path}; output={result.output!r}"

        with output_path.open(encoding="utf-8") as fh:
            report = json.load(fh)

        assert report["n_cases"] == 2
        assert "multistate" in report["tier_summary"]
        assert report["tier_summary"]["multistate"]["recall.success_at_b"] == 0.75
