"""Unified ``tps-cofolding`` CLI: prep, ref-fes, eval, plot."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Annotated

import typer

from tps_cofolding.cli.suite_commands import suite_app
from tps_cofolding.cli.study_commands import register_study_commands
from tps_cofolding.paths import repo_root

app = typer.Typer(
    name="tps-cofolding",
    help="TPS+OPES FES evaluation with pretrained co-folding models (MDD panel).",
    no_args_is_help=True,
)
prep_app = typer.Typer(help="Download MD data and build Boltz native X1 caches.")
ref_fes_app = typer.Typer(help="Estimate MD reference free energy landscapes.")
eval_app = typer.Typer(help="Run TPS+OPES model FES evaluation.")
plot_app = typer.Typer(help="Regenerate FES comparison plots from saved artifacts.")

app.add_typer(prep_app, name="prep")
app.add_typer(ref_fes_app, name="ref-fes")
app.add_typer(eval_app, name="eval")
app.add_typer(plot_app, name="plot")
app.add_typer(suite_app, name="suite")
register_study_commands(app)

Benchmark = Annotated[str, typer.Argument(help="Benchmark: mdd")]


def _scripts_dir() -> Path:
    return repo_root() / "scripts"


def _call_script(script: str, argv: list[str]) -> int:
    path = _scripts_dir() / script
    if not path.is_file():
        raise typer.BadParameter(f"script not found: {path}")
    cmd = [sys.executable, str(path), *argv]
    return subprocess.call(cmd)


def _run_script(script: str, argv: list[str]) -> None:
    raise typer.Exit(_call_script(script, argv))


def _require_mdd(benchmark: str) -> None:
    if benchmark.lower() != "mdd":
        raise typer.BadParameter(
            f"unknown benchmark {benchmark!r}; only mdd is supported on this branch"
        )


@prep_app.command("mdd")
def prep_mdd(
    target: Annotated[str, typer.Option("--target", "-t", help="MDD target name (e.g. 1a9u)")],
    device: Annotated[str, typer.Option("--device", help="CUDA device for Boltz prep")] = "cuda:0",
) -> None:
    """Build MDD holo PDB, stub MSA, Boltz prep, and native X1 cache."""
    import os

    monorepo = repo_root().parent if (repo_root().parent / "scripts" / "prep_mdd_1a9u.sh").is_file() else repo_root()
    script = monorepo / "scripts" / f"prep_mdd_{target}.sh"
    if not script.is_file():
        typer.echo(
            f"No dedicated prep script for {target!r}; use monorepo build_caches with tps_panel manifest.",
            err=True,
        )
        raise typer.Exit(1)
    env = os.environ.copy()
    env["BOLTZ_CACHE"] = env.get(
        "BOLTZ_CACHE",
        str(monorepo / ".cache" / "boltz"),
    )
    env["DEVICE"] = device
    raise typer.Exit(
        subprocess.call(["bash", str(script)], cwd=str(monorepo), env=env)
    )


@ref_fes_app.callback(invoke_without_command=True)
def ref_fes_dispatch(
    ctx: typer.Context,
    benchmark: Benchmark,
    target: Annotated[str, typer.Option("--target", "-t")],
    output: Annotated[Path, typer.Option("--output", "-o", help="Output directory")],
    stride: Annotated[int, typer.Option("--stride", help="Trajectory frame stride")] = 10,
) -> None:
    """Estimate reference MD FES for an MDD target."""
    if ctx.invoked_subcommand is not None:
        return
    _require_mdd(benchmark)
    _run_script(
        "estimate_mdd_fes.py",
        ["--target", target, "--output", str(output), "--stride", str(stride)],
    )


@eval_app.callback(invoke_without_command=True)
def eval_dispatch(
    ctx: typer.Context,
    benchmark: Benchmark,
    target: Annotated[str, typer.Option("--target", "-t")],
    yaml: Annotated[Path, typer.Option("--yaml", help="Eval campaign YAML")],
    output: Annotated[Path, typer.Option("--output", "-o")],
    reference_fes: Annotated[
        Path | None,
        typer.Option("--reference-fes", help="Reference FES .npz for compare plot"),
    ] = None,
    n_mc_steps: Annotated[int, typer.Option("--n-mc-steps")] = 200,
    n_sde_steps: Annotated[
        int | None,
        typer.Option("--n-sde-steps", help="SDE ladder steps (eval script default if omitted)"),
    ] = None,
    integrator: Annotated[
        str,
        typer.Option("--integrator", help="κ-Karras integrator for controller kernel"),
    ] = "heun",
    kernel: Annotated[str, typer.Option("--kernel")] = "boltz",
    device: Annotated[str, typer.Option("--device")] = "cuda:0",
) -> None:
    """Run TPS+OPES co-folding FES evaluation."""
    if ctx.invoked_subcommand is not None:
        return
    _require_mdd(benchmark)
    argv = [
        "--target",
        target,
        "--yaml",
        str(yaml),
        "--output",
        str(output),
        "--kernel",
        kernel,
        "--n-mc-steps",
        str(n_mc_steps),
        "--integrator",
        integrator,
        "--device",
        device,
        "--no-compile-denoiser",
    ]
    if n_sde_steps is not None:
        argv.extend(["--n-sde-steps", str(n_sde_steps)])
    if reference_fes is not None:
        argv.extend(["--reference-fes", str(reference_fes)])
    _run_script("eval_mdd_tps_fes.py", argv)


@plot_app.callback(invoke_without_command=True)
def plot_dispatch(
    ctx: typer.Context,
    benchmark: Benchmark,
    target: Annotated[str, typer.Option("--target", "-t")],
    run_dir: Annotated[Path, typer.Option("--run-dir", help="TPS eval output directory")],
    reference_fes: Annotated[Path | None, typer.Option("--reference-fes")] = None,
) -> None:
    """Regenerate OPES FES comparison plots from a completed eval run."""
    if ctx.invoked_subcommand is not None:
        return
    _require_mdd(benchmark)
    argv = ["--target", target, "--output-dir", str(run_dir)]
    if reference_fes is not None:
        argv.extend(["--reference-fes", str(reference_fes)])
    _run_script("regen_mdd_tps_fes_plots.py", argv)


if __name__ == "__main__":
    app()
