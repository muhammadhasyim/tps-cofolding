"""``tps-cofolding study`` subcommands for enhanced-sampling studies."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Annotated

import typer

study_app = typer.Typer(
    help="Run TPS+OPES enhanced-sampling studies.",
    no_args_is_help=True,
)


def register_study_commands(app: typer.Typer) -> None:
    """Attach the ``study`` command group to the root CLI."""
    app.add_typer(study_app, name="study")


def _run_replica_exchange_study(
    yaml: Path,
    output: Path,
    n_rounds: int,
    device: str,
    seed: int | None,
    checkpoint_interval: int | None,
    checkpoint_keep_last: int | None,
    resume: str | None,
    resume_from: Path | None,
    dry_run: bool,
) -> None:
    from tps_cofolding.evaluation.tps.studies.oneopes import main as replica_exchange_main

    argv = [
        "--yaml",
        str(yaml),
        "--output",
        str(output),
        "--n-rounds",
        str(n_rounds),
        "--device",
        device,
    ]
    if seed is not None:
        argv.extend(["--seed", str(seed)])
    if checkpoint_interval is not None:
        argv.extend(["--checkpoint-interval", str(checkpoint_interval)])
    if checkpoint_keep_last is not None:
        argv.extend(["--checkpoint-keep-last", str(checkpoint_keep_last)])
    if resume is not None:
        argv.extend(["--resume", resume])
    if resume_from is not None:
        argv.extend(["--resume-from", str(resume_from)])
    if dry_run:
        argv.append("--dry-run")
    try:
        code = replica_exchange_main(argv)
    except FileNotFoundError as exc:
        raise typer.BadParameter(str(exc)) from exc
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    raise typer.Exit(code)


@study_app.command("replica-exchange")
def study_replica_exchange(
    yaml: Annotated[Path, typer.Option("--yaml", help="Replica-exchange campaign YAML")],
    output: Annotated[Path, typer.Option("--output", "-o")] = Path("outputs/oneopes"),
    n_rounds: Annotated[int, typer.Option("--n-rounds")] = 10,
    device: Annotated[str, typer.Option("--device")] = "cpu",
    seed: Annotated[int | None, typer.Option("--seed", help="Master RNG seed")] = None,
    checkpoint_interval: Annotated[
        int | None,
        typer.Option("--checkpoint-interval", help="Checkpoint every N outer rounds"),
    ] = None,
    checkpoint_keep_last: Annotated[
        int | None,
        typer.Option("--checkpoint-keep-last", help="Retain N valid checkpoint generations"),
    ] = None,
    resume: Annotated[
        str | None,
        typer.Option("--resume", help="Resume policy: auto | required | never"),
    ] = None,
    resume_from: Annotated[
        Path | None,
        typer.Option("--resume-from", help="Explicit checkpoint generation directory"),
    ] = None,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Validate YAML and print replica layout only"),
    ] = False,
) -> None:
    """Run score-tempered replica-exchange TPS from campaign YAML."""
    _run_replica_exchange_study(
        yaml=yaml,
        output=output,
        n_rounds=n_rounds,
        device=device,
        seed=seed,
        checkpoint_interval=checkpoint_interval,
        checkpoint_keep_last=checkpoint_keep_last,
        resume=resume,
        resume_from=resume_from,
        dry_run=dry_run,
    )


@study_app.command("oneopes", hidden=True)
def study_oneopes(
    yaml: Annotated[Path, typer.Option("--yaml", help="Replica-exchange campaign YAML")],
    output: Annotated[Path, typer.Option("--output", "-o")] = Path("outputs/oneopes"),
    n_rounds: Annotated[int, typer.Option("--n-rounds")] = 10,
    device: Annotated[str, typer.Option("--device")] = "cpu",
    seed: Annotated[int | None, typer.Option("--seed", help="Master RNG seed")] = None,
    checkpoint_interval: Annotated[
        int | None,
        typer.Option("--checkpoint-interval", help="Checkpoint every N outer rounds"),
    ] = None,
    checkpoint_keep_last: Annotated[
        int | None,
        typer.Option("--checkpoint-keep-last", help="Retain N valid checkpoint generations"),
    ] = None,
    resume: Annotated[
        str | None,
        typer.Option("--resume", help="Resume policy: auto | required | never"),
    ] = None,
    resume_from: Annotated[
        Path | None,
        typer.Option("--resume-from", help="Explicit checkpoint generation directory"),
    ] = None,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Validate YAML and print replica layout only"),
    ] = False,
) -> None:
    """Deprecated alias for ``study replica-exchange``."""
    warnings.warn(
        "tps-cofolding study oneopes is renamed to "
        "tps-cofolding study replica-exchange",
        DeprecationWarning,
        stacklevel=2,
    )
    _run_replica_exchange_study(
        yaml=yaml,
        output=output,
        n_rounds=n_rounds,
        device=device,
        seed=seed,
        checkpoint_interval=checkpoint_interval,
        checkpoint_keep_last=checkpoint_keep_last,
        resume=resume,
        resume_from=resume_from,
        dry_run=dry_run,
    )
