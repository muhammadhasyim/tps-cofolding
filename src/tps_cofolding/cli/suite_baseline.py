"""DEPRECATED. ``tps-cofolding suite baseline`` — B0/B1/B2 baseline runners + scoring."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any

import typer

from tps_cofolding.cli.suite_run import (
    _execute_suite_run,
    assert_kernel_native_atom_consistency,
    _lazy_build_tps_kernel,
    _lazy_resolve_eval_n_sde_steps,
    _resolve_native_reference_state,
    _resolve_topo_npz,
    build_reactivity_fn_from_case,
    infer_target_from_case,
)
from tps_cofolding.evaluation.suite.baseline_runner import (
    BaselineMode,
    run_iid_baseline,
    run_plain_tps_baseline,
    score_baseline_run,
)
from tps_cofolding.evaluation.suite.basins import load_case_references
from tps_cofolding.evaluation.suite.config import load_benchmark_case
from tps_cofolding.evaluation.suite.cv_builder import (
    case_has_generic_cvs,
    case_requires_topo_npz,
    make_benchmark_case_cv_fn,
)
from tps_cofolding.paths import repo_root as default_repo_root
from tps_cofolding.paths import resolve_repo_path


def _build_eval_context(
    *,
    manifest: Path,
    yaml: Path,
    output: Path,
    target: str | None,
    device: str,
    repo_root: Path | None,
    boltz_yaml: Path | None,
    cache: Path | None,
    n_sde_steps: int | None,
    integrator: str,
    compile_denoiser: bool,
    compile_mode: str,
) -> dict[str, Any]:
    """Shared Boltz session / kernel / CV setup for baseline commands."""
    from tps_cofolding.config.yaml_config import load_yaml
    from tps_cofolding.cli.suite_run import (
        _lazy_boltz_yaml_for_mdd_target,
        _lazy_build_boltz_eval_session,
    )

    root = repo_root if repo_root is not None else default_repo_root()
    case = load_benchmark_case(manifest)
    target_name = (target or infer_target_from_case(case)).strip().lower()
    output_dir = Path(output)
    output_dir.mkdir(parents=True, exist_ok=True)

    resolved_boltz_yaml = boltz_yaml
    if resolved_boltz_yaml is None:
        resolved_boltz_yaml = _lazy_boltz_yaml_for_mdd_target(target_name, repo_root=root)

    session = _lazy_build_boltz_eval_session(
        yaml.resolve(),
        out_dir=output_dir,
        device=device,
        cache=cache,
        boltz_yaml_override=resolved_boltz_yaml,
        cfg=load_yaml(yaml.resolve()),
    )
    if compile_denoiser:
        try:
            import torch._inductor.config as inductor_config

            inductor_config.triton.cudagraphs = False
        except Exception:
            pass
        session.controller.enable_boltz_denoiser_compile(mode=str(compile_mode))

    resolved_n_sde_steps = _lazy_resolve_eval_n_sde_steps(session, n_sde_steps)
    topo_npz: Path | None = None
    if case_requires_topo_npz(case):
        topo_npz = _resolve_topo_npz(session, case, root)
    elif case.topo_npz is not None:
        topo_npz = resolve_repo_path(case.topo_npz, root=root)

    references = load_case_references(case, repo_root=root)
    if case_has_generic_cvs(case):
        if case.cv_reference_state is None:
            raise ValueError(
                "case.cv_reference_state is required when cv includes generic CV names",
            )
        if case.cv_reference_state not in references:
            raise ValueError(
                f"cv_reference_state {case.cv_reference_state!r} not in references "
                f"{sorted(references)}"
            )
    from tps_cofolding.evaluation.tps.cv_setup import ensure_suite_native_references

    references = ensure_suite_native_references(
        session,
        case,
        references,
        repo_root=root,
        target=target_name,
    )
    native_ref_state = _resolve_native_reference_state(case, references)
    native_ang = references[native_ref_state]
    native_cache_path = resolve_repo_path(
        case.references[native_ref_state].native_x1_npz,
        root=root,
    )
    assert_kernel_native_atom_consistency(
        session,
        native_ang,
        target=target_name,
        native_cache_path=native_cache_path,
    )

    opes_cv = tuple(case.cv) if case.cv else ("ligand_rmsd", "ligand_contacts")
    if case.cv:
        cv_fn, opes_cv, _ndim = make_benchmark_case_cv_fn(case, references)
    else:
        from tps_cofolding.evaluation.tps.fes_runner import make_mdd_ligand_cv_fn

        if topo_npz is None:
            topo_npz = _resolve_topo_npz(session, case, root)
        cv_fn = make_mdd_ligand_cv_fn(native_ang, topo_npz, cv_names=opes_cv)

    kernel = _lazy_build_tps_kernel(
        session,
        "boltz",
        n_sde_steps=resolved_n_sde_steps,
        integrator=integrator,  # type: ignore[arg-type]
    )
    return {
        "case": case,
        "target_name": target_name,
        "output_dir": output_dir,
        "repo_root": root,
        "session": session,
        "kernel": kernel,
        "cv_fn": cv_fn,
        "cv_names": opes_cv,
        "topo_npz": topo_npz,
        "native_ang": native_ang,
    }


def register_baseline_commands(app: typer.Typer) -> None:
    """Register ``baseline iid`` and ``baseline plain-tps`` subcommands."""

    baseline_app = typer.Typer(
        help="Run B0/B1/B2 baselines that emit tps_terminal_ensemble.npz for suite score.",
        no_args_is_help=True,
    )
    app.add_typer(baseline_app, name="baseline")

    @baseline_app.command("iid")
    def baseline_iid(
        manifest: Annotated[Path, typer.Option("--manifest", "-m")],
        yaml: Annotated[Path, typer.Option("--yaml", "-y")],
        output: Annotated[Path, typer.Option("--output", "-o")],
        n_samples: Annotated[
            int,
            typer.Option("--n-samples", help="Independent Boltz-2 draws (B1); use 1 for B0"),
        ] = 50,
        target: Annotated[str | None, typer.Option("--target", "-t")] = None,
        device: Annotated[str, typer.Option("--device")] = "cuda:0",
        seed_base: Annotated[int, typer.Option("--seed-base")] = 42,
        score: Annotated[
            bool,
            typer.Option("--score/--no-score", help="Run suite score after sampling"),
        ] = True,
        repo_root: Annotated[Path | None, typer.Option("--repo-root")] = None,
        boltz_yaml: Annotated[Path | None, typer.Option("--boltz-yaml")] = None,
        cache: Annotated[Path | None, typer.Option("--cache")] = None,
        n_sde_steps: Annotated[int | None, typer.Option("--n-sde-steps")] = None,
        integrator: Annotated[str, typer.Option("--integrator")] = "heun",
        compile_denoiser: Annotated[bool, typer.Option("--compile-denoiser/--no-compile-denoiser")] = False,
        compile_mode: Annotated[str, typer.Option("--compile-mode")] = "default",
    ) -> None:
        """B1 i.i.d. multi-sample Boltz-2 baseline (B0 when ``--n-samples 1``)."""
        try:
            ctx = _build_eval_context(
                manifest=manifest,
                yaml=yaml,
                output=output,
                target=target,
                device=device,
                repo_root=repo_root,
                boltz_yaml=boltz_yaml,
                cache=cache,
                n_sde_steps=n_sde_steps,
                integrator=integrator,
                compile_denoiser=compile_denoiser,
                compile_mode=compile_mode,
            )
        except (ValueError, FileNotFoundError, KeyError, RuntimeError) as exc:
            raise typer.BadParameter(str(exc)) from exc
        mode = BaselineMode.SINGLE_SHOT if n_samples == 1 else BaselineMode.IID
        run_iid_baseline(
            ctx["session"].bundle.core,
            ctx["session"].device,
            n_samples=n_samples,
            output_dir=ctx["output_dir"],
            sampling_mode=mode,
            seed_base=seed_base,
        )
        typer.echo(f"baseline_mode: {mode.value}")
        typer.echo(f"n_samples: {n_samples}")
        if score:
            metrics, metrics_path = score_baseline_run(
                ctx["case"],
                ctx["output_dir"],
                repo_root=ctx["repo_root"],
            )
            typer.echo(f"success_at_b: {metrics.get('recall', {}).get('success_at_b')}")
            typer.echo(f"metrics written to: {metrics_path}")

    @baseline_app.command("plain-tps")
    def baseline_plain_tps(
        manifest: Annotated[Path, typer.Option("--manifest", "-m")],
        yaml: Annotated[Path, typer.Option("--yaml", "-y")],
        output: Annotated[Path, typer.Option("--output", "-o")],
        n_mc_steps: Annotated[int, typer.Option("--n-mc-steps")] = 200,
        target: Annotated[str | None, typer.Option("--target", "-t")] = None,
        device: Annotated[str, typer.Option("--device")] = "cuda:0",
        score: Annotated[bool, typer.Option("--score/--no-score")] = True,
        repo_root: Annotated[Path | None, typer.Option("--repo-root")] = None,
        boltz_yaml: Annotated[Path | None, typer.Option("--boltz-yaml")] = None,
        cache: Annotated[Path | None, typer.Option("--cache")] = None,
        n_sde_steps: Annotated[int | None, typer.Option("--n-sde-steps")] = None,
        integrator: Annotated[str, typer.Option("--integrator")] = "heun",
        compile_denoiser: Annotated[bool, typer.Option("--compile-denoiser/--no-compile-denoiser")] = False,
        compile_mode: Annotated[str, typer.Option("--compile-mode")] = "default",
        reshuffle_prob: Annotated[float, typer.Option("--reshuffle-prob")] = 0.20,
    ) -> None:
        """B2 plain TPS baseline (no OPES tilt)."""
        try:
            ctx = _build_eval_context(
                manifest=manifest,
                yaml=yaml,
                output=output,
                target=target,
                device=device,
                repo_root=repo_root,
                boltz_yaml=boltz_yaml,
                cache=cache,
                n_sde_steps=n_sde_steps,
                integrator=integrator,
                compile_denoiser=compile_denoiser,
                compile_mode=compile_mode,
            )
        except (ValueError, FileNotFoundError, KeyError, RuntimeError) as exc:
            raise typer.BadParameter(str(exc)) from exc
        reactivity_fn = build_reactivity_fn_from_case(ctx["case"])
        run_plain_tps_baseline(
            ctx["kernel"],
            n_mc_steps=n_mc_steps,
            output_dir=ctx["output_dir"],
            cv_fn=ctx["cv_fn"],
            cv_names=tuple(ctx["cv_names"]),
            reactivity_fn=reactivity_fn,
            reshuffle_prob=reshuffle_prob,
        )
        typer.echo("baseline_mode: plain_tps")
        if score:
            metrics, metrics_path = score_baseline_run(
                ctx["case"],
                ctx["output_dir"],
                repo_root=ctx["repo_root"],
            )
            typer.echo(f"success_at_b: {metrics.get('recall', {}).get('success_at_b')}")
            typer.echo(f"metrics written to: {metrics_path}")

    @baseline_app.command("enhanced")
    def baseline_enhanced_alias(
        manifest: Annotated[Path, typer.Option("--manifest", "-m")],
        yaml: Annotated[Path, typer.Option("--yaml", "-y")],
        output: Annotated[Path, typer.Option("--output", "-o")],
        n_mc_steps: Annotated[int, typer.Option("--n-mc-steps")] = 200,
        target: Annotated[str | None, typer.Option("--target", "-t")] = None,
        device: Annotated[str, typer.Option("--device")] = "cuda:0",
        repo_root: Annotated[Path | None, typer.Option("--repo-root")] = None,
        boltz_yaml: Annotated[Path | None, typer.Option("--boltz-yaml")] = None,
        cache: Annotated[Path | None, typer.Option("--cache")] = None,
        reference_fes: Annotated[Path | None, typer.Option("--reference-fes")] = None,
        n_sde_steps: Annotated[int | None, typer.Option("--n-sde-steps")] = None,
        integrator: Annotated[str, typer.Option("--integrator")] = "heun",
        compile_denoiser: Annotated[bool, typer.Option("--compile-denoiser/--no-compile-denoiser")] = False,
        compile_mode: Annotated[str, typer.Option("--compile-mode")] = "default",
        biasfactor: Annotated[float, typer.Option("--biasfactor")] = 10.0,
        barrier: Annotated[float, typer.Option("--barrier")] = 50.0,
        opes_pace: Annotated[int, typer.Option("--opes-pace")] = 1,
        reshuffle_prob: Annotated[float, typer.Option("--reshuffle-prob")] = 0.20,
        min_kernels: Annotated[int, typer.Option("--min-kernels")] = 3,
        fes_plot_interval: Annotated[int, typer.Option("--fes-plot-interval")] = 0,
        fes_reweight: Annotated[bool, typer.Option("--fes-reweight/--no-fes-reweight")] = False,
        kbt: Annotated[float | None, typer.Option("--kbt")] = None,
        cv_x: Annotated[str, typer.Option("--cv-x")] = "ligand_rmsd",
        cv_y: Annotated[str, typer.Option("--cv-y")] = "ligand_contacts",
    ) -> None:
        """Run enhanced TPS+OPES (alias of ``suite run`` for paper batch scripts)."""
        try:
            metrics_path = _execute_suite_run(
                manifest=manifest,
                yaml=yaml,
                output=output,
                target=target,
                n_mc_steps=n_mc_steps,
                device=device,
                repo_root=repo_root,
                boltz_yaml=boltz_yaml,
                cache=cache,
                reference_fes=reference_fes,
                n_sde_steps=n_sde_steps,
                integrator=integrator,
                compile_denoiser=compile_denoiser,
                compile_mode=compile_mode,
                biasfactor=biasfactor,
                barrier=barrier,
                opes_pace=opes_pace,
                reshuffle_prob=reshuffle_prob,
                min_kernels=min_kernels,
                fes_plot_interval=fes_plot_interval,
                fes_reweight=fes_reweight,
                kbt=kbt,
                cv_x=cv_x,
                cv_y=cv_y,
            )
        except (ValueError, FileNotFoundError, KeyError, RuntimeError) as exc:
            raise typer.BadParameter(str(exc)) from exc
        typer.echo(f"baseline_mode: enhanced_tps")
        typer.echo(f"metrics written to: {metrics_path}")
