"""``tps-cofolding study`` subcommands for PLUMED-hallmark enhanced-sampling studies."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
import yaml

from tps_cofolding.evaluation.tps.studies.funnel_metad import (
    load_funnel_metad_study_config,
    resolve_funnel_metad_campaign_path,
)
from tps_cofolding.evaluation.tps.studies.vmetad import (
    load_vmetad_study_config,
    resolve_vmetad_campaign_path,
)
from tps_cofolding.paths import repo_root
from tps_cofolding.physics.bias.factory import bias_config_from_campaign

study_app = typer.Typer(
    help="Run TPS+OPES comparison and enhanced-sampling studies.",
    no_args_is_help=True,
)

Benchmark = Annotated[str, typer.Argument(help="Benchmark: gb99dms | mdd | trypsin | torchmd")]


def register_study_commands(app: typer.Typer) -> None:
    """Attach the ``study`` command group to the root CLI."""
    app.add_typer(study_app, name="study")


@study_app.command("vmetad")
def study_vmetad(
    benchmark: Benchmark,
    target: Annotated[str, typer.Option("--target", "-t", help="Target name (e.g. 1a9u)")],
    yaml_path: Annotated[
        Path | None,
        typer.Option(
            "--yaml",
            help="Study campaign YAML (default: data/campaigns/studies/vmetad_<target>.yaml)",
        ),
    ] = None,
    output: Annotated[
        Path,
        typer.Option("--output", "-o", help="Artifact output directory"),
    ] = Path("outputs/vmetad"),
    n_mc_steps: Annotated[int, typer.Option("--n-mc-steps", help="TPS MC steps")] = 200,
    device: Annotated[str, typer.Option("--device", help="Torch device")] = "cuda:0",
) -> None:
    """Run a Volume MetaD (spherical CV) TPS+OPES study."""
    benchmark_key = benchmark.lower()
    if benchmark_key not in {"mdd", "trypsin"}:
        raise typer.BadParameter(
            f"vmetad study supports mdd or trypsin; got {benchmark!r}",
        )
    campaign_path = yaml_path or resolve_vmetad_campaign_path(target)
    if not campaign_path.is_file():
        raise typer.BadParameter(f"campaign YAML not found: {campaign_path}")
    cfg = yaml.safe_load(campaign_path.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise typer.BadParameter(f"invalid campaign YAML: {campaign_path}")

    bias_cfg = bias_config_from_campaign(cfg)
    study_cfg = load_vmetad_study_config(cfg)
    out_dir = output / target.strip().lower()
    out_dir.mkdir(parents=True, exist_ok=True)

    typer.echo(
        f"VMetaD study: benchmark={benchmark_key!r} target={target!r} "
        f"bias_cvs={list(bias_cfg.cvs)} walls={len(bias_cfg.walls)} "
        f"reweight=({study_cfg.reweight_cv_x}, {study_cfg.reweight_cv_y}) "
        f"n_mc_steps={n_mc_steps} device={device} -> {out_dir}",
    )
    typer.echo(
        "Full TPS execution requires prepared Boltz caches; "
        f"see {repo_root() / 'scripts' / 'eval_mdd_tps_fes.py'} for the eval driver pattern.",
    )


@study_app.command("funnel-metad")
def study_funnel_metad(
    benchmark: Benchmark,
    target: Annotated[str, typer.Option("--target", "-t", help="Target name (e.g. 1a9u)")],
    yaml_path: Annotated[
        Path | None,
        typer.Option(
            "--yaml",
            help="Study campaign YAML (default: data/campaigns/studies/funnel_metad_<target>.yaml)",
        ),
    ] = None,
    output: Annotated[
        Path,
        typer.Option("--output", "-o", help="Artifact output directory"),
    ] = Path("outputs/funnel_metad"),
    n_mc_steps: Annotated[int, typer.Option("--n-mc-steps", help="TPS MC steps")] = 200,
    device: Annotated[str, typer.Option("--device", help="Torch device")] = "cuda:0",
) -> None:
    """Run a Funnel MetaD TPS+OPES study (funnel_proj × funnel_radial + funnel_wall)."""
    benchmark_key = benchmark.lower()
    if benchmark_key not in {"mdd", "trypsin"}:
        raise typer.BadParameter(
            f"funnel-metad study supports mdd or trypsin; got {benchmark!r}",
        )
    campaign_path = yaml_path or resolve_funnel_metad_campaign_path(target)
    if not campaign_path.is_file():
        raise typer.BadParameter(f"campaign YAML not found: {campaign_path}")
    cfg = yaml.safe_load(campaign_path.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise typer.BadParameter(f"invalid campaign YAML: {campaign_path}")

    bias_cfg = bias_config_from_campaign(cfg)
    study_cfg = load_funnel_metad_study_config(cfg)
    out_dir = output / target.strip().lower()
    out_dir.mkdir(parents=True, exist_ok=True)

    typer.echo(
        f"Funnel MetaD study: benchmark={benchmark_key!r} target={target!r} "
        f"bias_cvs={list(bias_cfg.cvs)} method={bias_cfg.method} "
        f"walls={[w.cv for w in bias_cfg.walls]} "
        f"zcc_a={study_cfg.zcc_a} rcyl_a={study_cfg.rcyl_a} "
        f"n_mc_steps={n_mc_steps} device={device} -> {out_dir}",
    )
    from tps_cofolding.config.yaml_config import load_yaml
    from tps_cofolding.evaluation.tps.studies.funnel_metad_driver import (
        run_funnel_metad_from_campaign,
    )

    try:
        result = run_funnel_metad_from_campaign(
            load_yaml(campaign_path.resolve()),
            yaml_path=campaign_path.resolve(),
            output_dir=out_dir,
            target=target,
            device=device,
            n_mc_steps=n_mc_steps,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(
        f"Funnel MetaD complete: dG_std={result.dg_standard_kj_mol} kJ/mol -> {out_dir}",
    )


@study_app.command("oneopes")
def study_oneopes(
    yaml: Annotated[Path, typer.Option("--yaml", help="OneOPES campaign YAML")],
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
    """Run OneOPES replica-exchange TPS study from campaign YAML."""
    from tps_cofolding.evaluation.tps.studies.oneopes import main as oneopes_main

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
        code = oneopes_main(argv)
    except FileNotFoundError as exc:
        raise typer.BadParameter(str(exc)) from exc
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    raise typer.Exit(code)


@study_app.command("opes-explore")
def study_opes_explore(
    benchmark: Benchmark,
    target: Annotated[str, typer.Option("--target", "-t")],
    yaml: Annotated[Path, typer.Option("--yaml", help="Study campaign YAML")],
    output: Annotated[Path, typer.Option("--output", "-o")],
    seed: Annotated[int | None, typer.Option("--seed", help="RNG seed (YAML default if omitted)")] = None,
    n_mc_steps: Annotated[
        int | None,
        typer.Option("--n-mc-steps", help="TPS MC steps per method (YAML default if omitted)"),
    ] = None,
    n_sde_steps: Annotated[
        int | None,
        typer.Option("--n-sde-steps", help="SDE ladder steps (eval script default if omitted)"),
    ] = None,
    integrator: Annotated[
        str,
        typer.Option("--integrator", help="κ-Karras integrator for controller kernel"),
    ] = "heun",
    device: Annotated[str, typer.Option("--device")] = "cuda:0",
    no_plots: Annotated[bool, typer.Option("--no-plots", help="Skip FES comparison PNGs")] = False,
) -> None:
    """Compare OPES-METAD vs OPES-Explore on matched TPS runs (torchmd or trypsin)."""
    benchmark_key = benchmark.lower()
    if benchmark_key not in {"torchmd", "trypsin"}:
        raise typer.BadParameter(
            f"opes-explore study supports torchmd or trypsin; got {benchmark!r}",
        )
    from tps_cofolding.config.yaml_config import load_yaml
    from tps_cofolding.evaluation.tps.studies.opes_explore_compare import run_opes_explore_comparison

    try:
        campaign_cfg = load_yaml(yaml.resolve())
        run_opes_explore_comparison(
            benchmark_key,  # type: ignore[arg-type]
            target,
            campaign_cfg,
            output_dir=output,
            yaml_path=yaml.resolve(),
            seed=seed,
            n_mc_steps=n_mc_steps,
            device=device,
            n_sde_steps=n_sde_steps,
            integrator=integrator,
            write_plots=not no_plots,
        )
    except FileNotFoundError as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(f"Wrote comparison report under {output}")
