"""DEPRECATED. ``tps-cofolding suite`` commands (unregistered from the public CLI)."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any

import numpy as np
import typer

from tps_cofolding._deprecation import warn_deprecated
from tps_cofolding.cli.suite_aggregate import register_aggregate_command
from tps_cofolding.cli.suite_baseline import register_baseline_commands
from tps_cofolding.cli.suite_external import register_external_commands
from tps_cofolding.cli.suite_plot_coverage import register_plot_coverage_command
from tps_cofolding.cli.suite_run import register_run_command

suite_app = typer.Typer(help="Deprecated benchmark scoring CLI (not registered).")

warn_deprecated(
    "tps_cofolding.cli.suite_commands",
    replacement="tps-cofolding eval / tps-cofolding study replica-exchange",
)

register_aggregate_command(suite_app)
register_baseline_commands(suite_app)
register_external_commands(suite_app)
register_plot_coverage_command(suite_app)
register_run_command(suite_app)


@suite_app.command("score")
def score(
    manifest: Annotated[
        Path, typer.Option("--manifest", "-m", help="Benchmark case YAML manifest")
    ],
    run_dir: Annotated[
        Path,
        typer.Option(
            "--run-dir", "-r", help="Completed TPS+OPES run output directory"
        ),
    ],
    output: Annotated[
        Path | None,
        typer.Option(
            "--output",
            "-o",
            help="Output directory for metrics.json (default: run-dir)",
        ),
    ] = None,
    opes_fes_npz: Annotated[
        Path | None,
        typer.Option(
            "--opes-fes-npz",
            help="Optional saved OpesKernelFesResult .npz for landscape metrics",
        ),
    ] = None,
    scores_npz: Annotated[
        Path | None,
        typer.Option(
            "--scores-npz",
            help="Optional .npz with a 'scores' array for ranking metrics",
        ),
    ] = None,
    pb_valid_npz: Annotated[
        Path | None,
        typer.Option(
            "--pb-valid-npz",
            help="Optional .npz with a 'pb_valid' bool array",
        ),
    ] = None,
    lddt_pli_npz: Annotated[
        Path | None,
        typer.Option(
            "--lddt-pli-npz",
            help="Optional .npz with an 'lddt_pli' float array",
        ),
    ] = None,
    repo_root: Annotated[
        Path | None,
        typer.Option(
            "--repo-root",
            help="Override repo root for resolving relative manifest paths",
        ),
    ] = None,
) -> None:
    """Score a completed TPS+OPES run's terminal ensemble against a benchmark-case manifest.

    Reads ``run_dir/tps_terminal_ensemble.npz`` (written by the TPS eval pipeline; keys
    ``coords`` (n,N,3 Angstrom) and ``weights`` (n,) OPES importance weights) -- does NOT
    re-run TPS sampling. Writes ``metrics.json`` to ``output`` (default: run_dir).
    """
    if not manifest.is_file():
        raise typer.BadParameter(f"benchmark manifest not found: {manifest}")

    ensemble_path = run_dir / "tps_terminal_ensemble.npz"
    if not ensemble_path.is_file():
        raise typer.BadParameter(
            f"terminal ensemble not found (expected {ensemble_path})"
        )

    try:
        data = np.load(ensemble_path)
        if "placeholder" in data:
            flag = np.asarray(data["placeholder"]).reshape(-1)
            if flag.size and int(flag[0]) != 0:
                raise typer.BadParameter(
                    f"refusing to score placeholder ensemble at {ensemble_path}; "
                    "re-run with a live sampler before suite score"
                )
        terminal_coords_ang = np.asarray(data["coords"], dtype=np.float64)
        opes_weights = np.asarray(data["weights"], dtype=np.float64)

        sample_cvs = None
        cv_names = None
        if "sample_cvs" in data:
            sample_cvs = np.asarray(data["sample_cvs"], dtype=np.float64)
        if "cv_names" in data:
            cv_names = [str(x) for x in np.asarray(data["cv_names"]).tolist()]
        if sample_cvs is not None and cv_names is None:
            raise typer.BadParameter(
                "terminal ensemble NPZ contains sample_cvs but no cv_names; "
                "re-run TPS with CV recording enabled or omit sample_cvs"
            )

        reweighting: dict[str, Any] | None = None
        if "reweight_method" in data:
            reweighting = {
                "method": str(np.asarray(data["reweight_method"]).item()),
            }
            if "bias_method" in data:
                reweighting["bias_method"] = str(np.asarray(data["bias_method"]).item())
            if "bias_engine" in data:
                reweighting["bias_engine"] = str(np.asarray(data["bias_engine"]).item())
            reweighting["n_colvar_rows"] = int(data["coords"].shape[0])

        scores = None
        if scores_npz is not None:
            try:
                scores = np.asarray(np.load(scores_npz)["scores"])
            except Exception as exc:
                raise ValueError(
                    f"failed to load --scores-npz {scores_npz}: {exc}"
                ) from exc

        pb_valid = None
        if pb_valid_npz is not None:
            try:
                pb_valid = np.asarray(np.load(pb_valid_npz)["pb_valid"])
            except Exception as exc:
                raise ValueError(
                    f"failed to load --pb-valid-npz {pb_valid_npz}: {exc}"
                ) from exc

        lddt_pli = None
        if lddt_pli_npz is not None:
            try:
                lddt_pli = np.asarray(np.load(lddt_pli_npz)["lddt_pli"])
            except Exception as exc:
                raise ValueError(
                    f"failed to load --lddt-pli-npz {lddt_pli_npz}: {exc}"
                ) from exc

        opes_fes = None
        if opes_fes_npz is not None:
            from tps_cofolding.evaluation.tps.opes_fes_estimate import (
                load_opes_kernel_fes_npz,
            )

            try:
                opes_fes = load_opes_kernel_fes_npz(opes_fes_npz)
            except Exception as exc:
                raise ValueError(
                    f"failed to load --opes-fes-npz {opes_fes_npz}: {exc}"
                ) from exc

        from tps_cofolding.evaluation.suite.config import load_benchmark_case
        from tps_cofolding.evaluation.suite.report import (
            compute_case_metrics,
            write_case_metrics_json,
        )

        case = load_benchmark_case(manifest)
        metrics = compute_case_metrics(
            case,
            terminal_coords_ang,
            opes_weights=opes_weights,
            scores=scores,
            pb_valid=pb_valid,
            lddt_pli=lddt_pli,
            opes_fes=opes_fes,
            sample_cvs=sample_cvs,
            cv_names=cv_names,
            reweighting=reweighting,
            repo_root=repo_root,
        )
        if opes_fes is not None:
            metrics["baseline_mode"] = "enhanced_tps"
        output_dir = output if output is not None else run_dir
        written_path = write_case_metrics_json(metrics, output_dir)
    except (ValueError, FileNotFoundError, KeyError) as exc:
        raise typer.BadParameter(str(exc)) from exc

    typer.echo(f"case_id: {metrics['case_id']}")
    typer.echo(f"tier: {metrics['tier']}")
    typer.echo(f"n_terminal_samples: {metrics['n_terminal_samples']}")

    recall = metrics.get("recall")
    if recall is not None:
        typer.echo(f"recall success_at_b: {recall.get('success_at_b')}")

    precision = metrics.get("precision")
    if precision is not None:
        counts = precision.get("basin_membership_counts")
        if counts is not None:
            typer.echo(f"basin_membership_counts: {counts}")

    typer.echo(f"metrics written to: {written_path}")
