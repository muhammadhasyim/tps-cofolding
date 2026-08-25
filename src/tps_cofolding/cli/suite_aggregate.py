"""DEPRECATED. ``tps-cofolding suite aggregate`` — cross-case metrics aggregation."""

from __future__ import annotations

import importlib.util
import json
from collections import Counter
from pathlib import Path
from typing import Annotated, Any

import typer

from tps_cofolding.evaluation.suite import aggregate as aggregate_mod


def register_aggregate_command(app: typer.Typer) -> None:
    """Register ``aggregate`` subcommand."""
    app.command("aggregate")(aggregate)


def aggregate(
    results_dir: Annotated[
        Path,
        typer.Option(
            "--results-dir",
            "-r",
            help="Root dir with per-case metrics.json files",
        ),
    ],
    output: Annotated[
        Path,
        typer.Option(
            "--output",
            "-o",
            help="Output path for aggregate_report.json",
        ),
    ],
    tier: Annotated[str | None, typer.Option("--tier", help="Filter to one tier")] = None,
    compare_reference: Annotated[
        bool,
        typer.Option("--compare-reference/--no-compare-reference"),
    ] = True,
) -> None:
    """Aggregate per-case metrics.json into cross-case summary tables."""
    if not results_dir.is_dir():
        raise typer.BadParameter(f"results directory not found: {results_dir}")

    all_metrics = aggregate_mod.collect_metrics_from_dir(results_dir)
    if tier is not None:
        all_metrics = [m for m in all_metrics if m.get("tier") == tier]

    if not all_metrics:
        raise typer.BadParameter(
            f"no metrics.json files found under {results_dir}"
            + (f" for tier {tier!r}" if tier is not None else "")
        )

    written_path = aggregate_mod.write_aggregate_report(
        all_metrics,
        output,
        include_reference_comparison=compare_reference,
    )

    if importlib.util.find_spec("tps_cofolding.evaluation.suite.stratify") is not None:
        from tps_cofolding.evaluation.suite import stratify

        with written_path.open(encoding="utf-8") as fh:
            report: dict[str, Any] = json.load(fh)
        report["sucos_bin_summary"] = stratify.aggregate_by_sucos_bin(all_metrics)
        with written_path.open("w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, sort_keys=True)

    tier_summary = aggregate_mod.summarize_by_tier(all_metrics)
    _print_summary_table(all_metrics, tier_summary)
    typer.echo(f"aggregate report written to: {written_path}")


def _print_summary_table(
    all_metrics: list[dict[str, Any]],
    tier_summary: dict[str, dict[str, float]],
) -> None:
    tier_counts = Counter(str(m["tier"]) for m in all_metrics if m.get("tier") is not None)

    typer.echo(f"{'tier':<20} {'n_cases':>8} {'mean_success_at_b':>20}")
    for tier_name in sorted(tier_counts):
        n_cases = tier_counts[tier_name]
        mean_success = tier_summary.get(tier_name, {}).get("recall.success_at_b")
        mean_str = f"{mean_success:.4f}" if mean_success is not None else "n/a"
        typer.echo(f"{tier_name:<20} {n_cases:>8} {mean_str:>20}")
