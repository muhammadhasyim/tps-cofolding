"""DEPRECATED. ``tps-cofolding suite plot-coverage`` — coverage curves for Figure 2."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

from tps_cofolding.evaluation.suite import aggregate as aggregate_mod


def register_plot_coverage_command(app: typer.Typer) -> None:
    """Register ``plot-coverage`` subcommand."""

    @app.command("plot-coverage")
    def plot_coverage(
        results_dir: Annotated[
            Path,
            typer.Option("--results-dir", "-r", help="Root dir with per-case metrics.json"),
        ],
        output: Annotated[
            Path,
            typer.Option("--output", "-o", help="Output JSON for coverage curve data"),
        ] = Path("outputs/paper/coverage_curves.json"),
        figure: Annotated[
            Path | None,
            typer.Option("--figure", "-f", help="Optional PNG path for coverage plot"),
        ] = Path("outputs/paper/coverage_curves.png"),
        manifest_dir: Annotated[
            Path | None,
            typer.Option("--manifest-dir", help="Benchmark manifest search root"),
        ] = None,
        baseline_report: Annotated[
            Path | None,
            typer.Option(
                "--baseline-report",
                help="Optional cross-baseline aggregate_report.json output",
            ),
        ] = None,
    ) -> None:
        """Build success@B vs B/tau curves and optional cross-baseline figure."""
        from tps_cofolding.evaluation.suite.plots import (
            collect_baseline_coverage_curves,
            plot_baseline_coverage_figure,
            write_coverage_curves_json,
        )

        if not results_dir.is_dir():
            raise typer.BadParameter(f"results directory not found: {results_dir}")

        all_metrics = aggregate_mod.collect_metrics_from_dir(results_dir)
        if not all_metrics:
            raise typer.BadParameter(f"no metrics.json under {results_dir}")

        curves = collect_baseline_coverage_curves(
            results_dir,
            manifest_dir=manifest_dir,
        )
        curves_path = write_coverage_curves_json(curves, output)
        typer.echo(f"coverage curves written to: {curves_path}")

        if baseline_report is not None:
            report_path = aggregate_mod.write_baseline_comparison_report(
                all_metrics,
                baseline_report,
            )
            typer.echo(f"baseline comparison report written to: {report_path}")

        if figure is not None and curves:
            plotted = plot_baseline_coverage_figure(curves, figure)
            if plotted is not None:
                typer.echo(f"coverage figure written to: {plotted}")
            else:
                typer.echo("matplotlib not available; skipped PNG figure")

        summary = aggregate_mod.summarize_by_baseline(all_metrics)
        typer.echo(json.dumps(summary, indent=2))
