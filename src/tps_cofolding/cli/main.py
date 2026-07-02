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
    help="TPS+OPES FES evaluation with pretrained Boltz-2 (GB99dms, MDD, Trypsin, TorchMD).",
    no_args_is_help=True,
)
prep_app = typer.Typer(help="Download MD data and build Boltz native X1 caches.")
ref_fes_app = typer.Typer(help="Estimate MD reference free energy landscapes.")
eval_app = typer.Typer(help="Run TPS+OPES model FES evaluation (Boltz-2 only).")
plot_app = typer.Typer(help="Regenerate FES comparison plots from saved artifacts.")

app.add_typer(prep_app, name="prep")
app.add_typer(ref_fes_app, name="ref-fes")
app.add_typer(eval_app, name="eval")
app.add_typer(plot_app, name="plot")
app.add_typer(suite_app, name="suite")
register_study_commands(app)

Benchmark = Annotated[str, typer.Argument(help="Benchmark: gb99dms | mdd | trypsin | torchmd")]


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


@prep_app.command("gb99dms")
def prep_gb99dms(
    target: Annotated[str, typer.Option("--target", "-t", help="Catalog target name")],
    skip_msa: Annotated[bool, typer.Option("--skip-msa", help="Skip ColabFold MSA generation")] = False,
) -> None:
    """Download Zenodo trajectories (if needed) and build native X1 caches."""
    from tps_cofolding.data.gb99dms_build_caches import main as build_main

    argv = ["--target", target]
    if skip_msa:
        argv.append("--skip-msa")
    raise typer.Exit(build_main(argv))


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


@prep_app.command("torchmd")
def prep_torchmd(
    target: Annotated[str, typer.Option("--target", "-t", help="TorchMD protein name")],
    components: Annotated[
        str,
        typer.Option(
            "--components",
            help="Comma-separated prep steps: reference_md, caches (default: reference_md,caches)",
        ),
    ] = "reference_md,caches",
) -> None:
    """Download TorchMD reference trajectories and build Boltz caches."""
    _VALID_TORCHMD_COMPONENTS = frozenset({"reference_md", "caches"})
    steps = {part.strip() for part in components.split(",") if part.strip()}
    unknown = sorted(steps - _VALID_TORCHMD_COMPONENTS)
    if unknown:
        raise typer.BadParameter(
            f"unknown prep component(s) {unknown!r}; "
            f"use comma-separated subset of {sorted(_VALID_TORCHMD_COMPONENTS)}",
        )
    if not steps:
        raise typer.BadParameter(
            f"no prep components selected; use {sorted(_VALID_TORCHMD_COMPONENTS)}",
        )
    if "reference_md" in steps:
        code = _call_script(
            "download_torchmd_protein_thermodynamics.py",
            ["--proteins", target],
        )
        if code != 0:
            raise typer.Exit(code)
    if "caches" in steps:
        from tps_cofolding.data.torchmd_build_caches import main as build_main

        raise typer.Exit(build_main(["--target", target]))
    typer.echo(f"TorchMD prep complete for {target!r}")


@ref_fes_app.callback(invoke_without_command=True)
def ref_fes_dispatch(
    ctx: typer.Context,
    benchmark: Benchmark,
    target: Annotated[str, typer.Option("--target", "-t")],
    output: Annotated[Path, typer.Option("--output", "-o", help="Output directory")],
    stride: Annotated[int, typer.Option("--stride", help="Trajectory frame stride")] = 10,
) -> None:
    """Estimate reference MD FES for a benchmark target."""
    if ctx.invoked_subcommand is not None:
        return
    script_map = {
        "gb99dms": "estimate_gb99dms_fes.py",
        "mdd": "estimate_mdd_fes.py",
        "torchmd": "estimate_torchmd_fes.py",
    }
    script = script_map.get(benchmark.lower())
    if script is None:
        raise typer.BadParameter(f"unknown benchmark {benchmark!r}; use gb99dms, mdd, or torchmd")
    _run_script(
        script,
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
    """Run TPS+OPES Boltz-2 FES evaluation."""
    if ctx.invoked_subcommand is not None:
        return
    script_map = {
        "gb99dms": "eval_gb99dms_tps_fes.py",
        "mdd": "eval_mdd_tps_fes.py",
        "trypsin": "eval_mdd_tps_fes.py",
        "torchmd": "eval_torchmd_tps_fes.py",
    }
    script = script_map.get(benchmark.lower())
    if script is None:
        raise typer.BadParameter(
            f"unknown benchmark {benchmark!r}; use gb99dms, mdd, trypsin, or torchmd"
        )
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
    if benchmark.lower() == "trypsin":
        argv.extend(["--native-cache-dir", "cache/bm_targets/trypsin"])
    if reference_fes is not None:
        argv.extend(["--reference-fes", str(reference_fes)])
    _run_script(script, argv)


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
    script_map = {
        "gb99dms": "regen_gb99dms_tps_fes_plots.py",
        "mdd": "regen_mdd_tps_fes_plots.py",
        "torchmd": "regen_torchmd_tps_fes_plots.py",
    }
    script = script_map.get(benchmark.lower())
    if script is None:
        raise typer.BadParameter(f"unknown benchmark {benchmark!r}")
    argv = ["--target", target, "--output-dir", str(run_dir)]
    if reference_fes is not None:
        argv.extend(["--reference-fes", str(reference_fes)])
    _run_script(script, argv)


if __name__ == "__main__":
    app()
