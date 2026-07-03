"""``tps-cofolding suite run`` — TPS+OPES benchmark case driver."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import typer

from tps_cofolding.evaluation.suite.basins import (
    load_case_references,
    sigma_reactivity_fn_from_thresholds,
)
from tps_cofolding.evaluation.suite.config import BenchmarkCase, load_benchmark_case
from tps_cofolding.evaluation.suite.cv_builder import make_benchmark_case_cv_fn
from tps_cofolding.evaluation.suite.report import (
    compute_case_metrics,
    write_case_metrics_json,
)
from tps_cofolding.evaluation.tps.fes_runner import (
    TpsFesCollection,
    make_mdd_ligand_cv_fn,
    run_mdd_tps_fes,
)
from tps_cofolding.evaluation.tps.kernel import TPSForwardKernel
from tps_cofolding.evaluation.tps.opes_fes_estimate import save_opes_kernel_fes_npz
from tps_cofolding.paths import repo_root as default_repo_root
from tps_cofolding.paths import resolve_repo_path
from tps_cofolding.physics.bias import EnhancedSamplingBias, build_bias_from_config
from tps_cofolding.physics.bias.factory import resolve_bias_config_from_campaign

logger = logging.getLogger(__name__)

__all__ = [
    "build_reactivity_fn_from_case",
    "infer_target_from_case",
    "register_run_command",
    "run_benchmark_case_mdd",
]


def build_reactivity_fn_from_case(
    case: BenchmarkCase,
) -> Callable[[list[float]], bool] | None:
    """Thin wrapper around basins.sigma_reactivity_fn_from_thresholds(case.thresholds)."""
    return sigma_reactivity_fn_from_thresholds(case.thresholds)


def infer_target_from_case(case: BenchmarkCase) -> str:
    """Infer protein-ligand target name from ``case.id`` or reference cache paths."""
    parts = case.id.split("_")
    if parts[0] == "hero" and len(parts) >= 2:
        return "_".join(parts[1:]).lower()
    if len(parts) >= 2 and parts[0] in {"mdd", "trypsin"}:
        return parts[1].lower()
    for spec in case.references.values():
        stem = Path(spec.native_x1_npz).stem
        if stem.endswith("_native_x1"):
            return stem[: -len("_native_x1")].lower()
    raise ValueError(f"cannot infer MDD target name from case id {case.id!r}")


def _resolve_native_reference_state(
    case: BenchmarkCase,
    references: dict[str, np.ndarray],
) -> str:
    """Return the reference-state key used for native coordinates / generic CVs."""
    state = case.cv_reference_state if case.cv_reference_state is not None else case.target_state
    if state is None:
        raise ValueError(
            "cannot resolve native reference: set cv_reference_state or target_state in manifest",
        )
    if state not in references:
        raise ValueError(
            f"native reference state {state!r} not in references {sorted(references)}",
        )
    return state


def _native_atom_count(native_ang: np.ndarray) -> int:
    native = np.asarray(native_ang, dtype=np.float64)
    if native.ndim == 3:
        return int(native.shape[1])
    if native.ndim == 2:
        return int(native.shape[0])
    raise ValueError(f"native coords must be (N,3) or (1,N,3); got shape {native.shape}")


def _kernel_atom_count(session: object) -> int:
    atom_mask = getattr(session, "atom_mask", None)  # type: ignore[attr-defined]
    if atom_mask is not None:
        return int(atom_mask.shape[-1])
    bundle = session.bundle  # type: ignore[attr-defined]
    aa_topo = getattr(bundle, "all_atom_topology", None)
    if aa_topo is not None:
        return int(getattr(aa_topo, "n_all", 0))
    return int(getattr(session, "n_real", 0))  # type: ignore[attr-defined]


def assert_kernel_native_atom_consistency(
    session: object,
    native_ang: np.ndarray,
    *,
    target: str,
) -> None:
    """Fail fast when TPS kernel atom width disagrees with native reference caches."""
    n_native = _native_atom_count(native_ang)
    n_kernel = _kernel_atom_count(session)
    if n_kernel != n_native:
        raise RuntimeError(
            f"Atom-count mismatch for {target}: kernel={n_kernel} native_x1={n_native}. "
            "Check boltz_prep stamps/inventory and amber.all_atom_mode extension."
        )


def _lazy_build_boltz_eval_session(*args: Any, **kwargs: Any) -> Any:
    from tps_cofolding.core.inference.boltz_eval_session import build_boltz_eval_session

    return build_boltz_eval_session(*args, **kwargs)


def _import_eval_mdd_tps_fes() -> Any:
    import sys

    root = default_repo_root()
    root_str = str(root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    from scripts.eval_mdd_tps_fes import (  # noqa: PLC0415
        _resolve_eval_n_sde_steps,
        build_tps_kernel,
    )

    return build_tps_kernel, _resolve_eval_n_sde_steps


def _lazy_build_tps_kernel(*args: Any, **kwargs: Any) -> TPSForwardKernel:
    build_tps_kernel, _ = _import_eval_mdd_tps_fes()
    return build_tps_kernel(*args, **kwargs)


def _lazy_resolve_eval_n_sde_steps(session: object, n_sde_steps: int | None) -> int:
    _, resolve = _import_eval_mdd_tps_fes()
    return resolve(session, n_sde_steps)


def _lazy_boltz_yaml_for_mdd_target(target_name: str, *, repo_root: Path) -> Path:
    from tps_cofolding.evaluation.mdd_fes import boltz_yaml_for_mdd_target

    return boltz_yaml_for_mdd_target(target_name, repo_root=repo_root)


def _lazy_native_boltz_cv_values(
    native_ang: np.ndarray,
    cv_names: tuple[str, ...],
    *,
    topo_npz: Path,
) -> tuple[float, ...]:
    from tps_cofolding.evaluation.mdd_fes import native_boltz_cv_values

    return native_boltz_cv_values(native_ang, cv_names, topo_npz=topo_npz)


def run_benchmark_case_mdd(
    case: BenchmarkCase,
    kernel: TPSForwardKernel,
    native_ang: np.ndarray,
    *,
    topo_npz: Path,
    output_dir: Path,
    opes_bias: EnhancedSamplingBias,
    cv_fn: Callable,
    n_mc_steps: int = 200,
    reference_fes: Path | None = None,
    repo_root: Path | None = None,
    **kwargs: Any,
) -> TpsFesCollection:
    """Call run_mdd_tps_fes with manifest-driven reactivity_fn from case.thresholds."""
    reactivity_fn = build_reactivity_fn_from_case(case)
    target_name = infer_target_from_case(case)

    if reference_fes is None and case.md_reference_fes is not None:
        root = repo_root if repo_root is not None else default_repo_root()
        candidate = resolve_repo_path(case.md_reference_fes, root=root)
        if candidate.is_file():
            reference_fes = candidate

    cv_names = tuple(case.cv) if case.cv else kwargs.pop(
        "cv_names", ("ligand_rmsd", "ligand_contacts")
    )
    kwargs.pop("cv_names", None)
    cv_x = kwargs.pop("cv_x", cv_names[0] if cv_names else "ligand_rmsd")
    cv_y = kwargs.pop(
        "cv_y",
        cv_names[1] if len(cv_names) > 1 else "ligand_contacts",
    )

    _, _, collection = run_mdd_tps_fes(
        kernel,
        native_ang,
        target_name,
        topo_npz=topo_npz,
        n_mc_steps=n_mc_steps,
        opes_bias=opes_bias,
        cv_fn=cv_fn,
        output_dir=output_dir,
        cv_x=cv_x,
        cv_y=cv_y,
        cv_names=cv_names,
        reactivity_fn=reactivity_fn,
        reference_fes=reference_fes,
        **kwargs,
    )
    return collection


def _resolve_topo_npz(session: object, case: BenchmarkCase, root: Path) -> Path:
    if case.topo_npz is not None:
        path = resolve_repo_path(case.topo_npz, root=root)
        if not path.is_file():
            raise FileNotFoundError(f"case topo_npz not found: {path}")
        return path

    bundle = session.bundle  # type: ignore[attr-defined]
    aa_topo = getattr(bundle, "all_atom_topology", None)
    topo_npz = getattr(bundle, "topo_npz", None)
    if topo_npz is None and aa_topo is not None:
        topo_npz = getattr(aa_topo, "topo_npz", None)
    if aa_topo is None:
        raise RuntimeError("all_atom_topology required for MDD ligand CV computation")
    if topo_npz is None:
        raise RuntimeError(
            "bundle.topo_npz is required for MDD CVs; set topo_npz in manifest "
            "or rebuild Boltz prep for this target"
        )
    path = Path(str(topo_npz))
    if not path.is_file():
        raise FileNotFoundError(f"topo_npz not found: {path}")
    return path


def _execute_suite_run(
    *,
    manifest: Path,
    yaml: Path,
    output: Path,
    target: str | None,
    n_mc_steps: int,
    device: str,
    repo_root: Path | None,
    boltz_yaml: Path | None,
    cache: Path | None,
    reference_fes: Path | None,
    n_sde_steps: int | None,
    integrator: str,
    compile_denoiser: bool,
    compile_mode: str,
    biasfactor: float,
    barrier: float,
    opes_pace: int,
    reshuffle_prob: float,
    min_kernels: int,
    fes_plot_interval: int,
    fes_reweight: bool,
    kbt: float | None,
    cv_x: str,
    cv_y: str,
) -> Path:
    if not manifest.is_file():
        raise typer.BadParameter(f"benchmark manifest not found: {manifest}")
    if not yaml.is_file():
        raise typer.BadParameter(f"eval campaign YAML not found: {yaml}")

    root = repo_root if repo_root is not None else default_repo_root()
    case = load_benchmark_case(manifest)
    target_name = (target or infer_target_from_case(case)).strip().lower()
    output_dir = Path(output)
    output_dir.mkdir(parents=True, exist_ok=True)

    from tps_cofolding.config.yaml_config import load_yaml
    from tps_cofolding.evaluation.mdd_fes import _KBT_300K_KJ_MOL

    campaign_cfg = load_yaml(yaml.resolve())

    resolved_boltz_yaml = boltz_yaml
    if resolved_boltz_yaml is None:
        resolved_boltz_yaml = _lazy_boltz_yaml_for_mdd_target(target_name, repo_root=root)

    session = _lazy_build_boltz_eval_session(
        yaml.resolve(),
        out_dir=output_dir,
        device=device,
        cache=cache,
        boltz_yaml_override=resolved_boltz_yaml,
        cfg=campaign_cfg,
    )
    if compile_denoiser:
        try:
            import torch._inductor.config as inductor_config

            inductor_config.triton.cudagraphs = False
        except Exception:
            pass
        session.controller.enable_boltz_denoiser_compile(mode=str(compile_mode))

    resolved_n_sde_steps = _lazy_resolve_eval_n_sde_steps(session, n_sde_steps)
    topo_npz = _resolve_topo_npz(session, case, root)

    references = load_case_references(case, repo_root=root)
    native_ref_state = _resolve_native_reference_state(case, references)
    native_ang = references[native_ref_state]
    assert_kernel_native_atom_consistency(
        session, native_ang, target=target_name
    )

    default_opes_cv = tuple(case.cv) if case.cv else ("ligand_rmsd", "ligand_contacts")
    cli_bias_overrides: dict[str, Any] = {
        "pace": int(opes_pace),
        "params": {
            "barrier": float(barrier),
            "biasfactor": float(biasfactor),
        },
    }
    if kbt is not None:
        cli_bias_overrides["kbt"] = float(kbt)
    bias_cfg = resolve_bias_config_from_campaign(campaign_cfg, cli_bias_overrides)
    if not bias_cfg.cvs:
        bias_cfg = replace(bias_cfg, cvs=default_opes_cv)
    opes_cv = bias_cfg.cvs
    if case.cv:
        cv_fn, opes_cv, _ndim = make_benchmark_case_cv_fn(case, references)
    else:
        cv_fn = make_mdd_ligand_cv_fn(native_ang, topo_npz, cv_names=opes_cv)
    opes_bias = build_bias_from_config(
        bias_cfg,
        device=session.device,
        work_dir=output_dir,
    )
    kernel = _lazy_build_tps_kernel(
        session,
        "boltz",
        n_sde_steps=resolved_n_sde_steps,
        integrator=integrator,  # type: ignore[arg-type]
    )

    resolved_reference_fes = reference_fes
    if resolved_reference_fes is None and case.md_reference_fes is not None:
        candidate = resolve_repo_path(case.md_reference_fes, root=root)
        if candidate.is_file():
            resolved_reference_fes = candidate
        else:
            logger.warning(
                "Skipping md_reference_fes (missing): %s",
                candidate,
            )

    mc_log_path = output_dir / "tps_mc.jsonl"
    colvar_path = output_dir / "opes_colvar.dat" if fes_reweight else None
    native_cv = _lazy_native_boltz_cv_values(native_ang, opes_cv, topo_npz=topo_npz)

    collection = run_benchmark_case_mdd(
        case,
        kernel,
        native_ang,
        topo_npz=topo_npz,
        output_dir=output_dir,
        opes_bias=opes_bias,
        cv_fn=cv_fn,
        n_mc_steps=n_mc_steps,
        reference_fes=resolved_reference_fes,
        repo_root=root,
        kbt=float(kbt if kbt is not None else _KBT_300K_KJ_MOL),  # noqa: PLR1714
        cv_x=cv_x,
        cv_y=cv_y,
        cv_names=opes_cv,
        reshuffle_prob=float(reshuffle_prob),
        checkpoint_root=output_dir,
        log_path=mc_log_path,
        min_kernels=int(min_kernels),
        fes_reweight=bool(fes_reweight),
        colvar_path=colvar_path,
        device=session.device,
        fes_plot_interval=int(fes_plot_interval),
        native_cv=native_cv,
    )

    if collection.opes_fes is not None:
        stem = (
            f"model_fes_{collection.opes_fes.cv_x}_{collection.opes_fes.cv_y}"
        )
        save_opes_kernel_fes_npz(collection.opes_fes, output_dir / f"{stem}.npz")

    metrics = compute_case_metrics(
        case,
        collection.terminal_coords_ang,
        opes_weights=collection.opes_weights,
        opes_fes=collection.opes_fes,
        repo_root=root,
    )
    metrics["baseline_mode"] = "enhanced_tps"
    metrics_path = write_case_metrics_json(metrics, output_dir)

    typer.echo(f"case_id: {metrics['case_id']}")
    typer.echo(f"target: {target_name}")
    typer.echo(f"n_terminal_samples: {metrics['n_terminal_samples']}")
    typer.echo(f"metrics written to: {metrics_path}")
    return metrics_path


def register_run_command(app: typer.Typer) -> None:
    """Register ``run`` subcommand on the given typer app."""

    @app.command("run")
    def run(
        manifest: Annotated[
            Path, typer.Option("--manifest", "-m", help="Benchmark case YAML manifest")
        ],
        yaml: Annotated[
            Path,
            typer.Option(
                "--yaml",
                "-y",
                help="Adjoint / bridge-matching eval campaign YAML",
            ),
        ],
        output: Annotated[
            Path,
            typer.Option("--output", "-o", help="Artifact output directory"),
        ],
        target: Annotated[
            str | None,
            typer.Option(
                "--target",
                "-t",
                help="MDD target name override (default: infer from manifest id)",
            ),
        ] = None,
        n_mc_steps: Annotated[
            int, typer.Option("--n-mc-steps", help="TPS MC steps (default: 200)")
        ] = 200,
        device: Annotated[
            str, typer.Option("--device", help="Torch device (default: cuda:0)")
        ] = "cuda:0",
        repo_root: Annotated[
            Path | None,
            typer.Option(
                "--repo-root",
                help="Override repo root for resolving relative manifest paths",
            ),
        ] = None,
        boltz_yaml: Annotated[
            Path | None,
            typer.Option(
                "--boltz-yaml",
                help="Override Boltz target YAML (default: tps_panel or test split)",
            ),
        ] = None,
        cache: Annotated[
            Path | None, typer.Option("--cache", help="Boltz model cache directory")
        ] = None,
        reference_fes: Annotated[
            Path | None,
            typer.Option(
                "--reference-fes",
                help="Optional reference FES .npz for compare plots / landscape metrics",
            ),
        ] = None,
        n_sde_steps: Annotated[
            int | None,
            typer.Option(
                "--n-sde-steps",
                help="SDE ladder steps (default: min(diffusion_steps, rollout.n_sde_steps))",
            ),
        ] = None,
        integrator: Annotated[
            str,
            typer.Option(
                "--integrator",
                help="κ-Karras integrator for controller kernel (default: heun)",
            ),
        ] = "heun",
        compile_denoiser: Annotated[
            bool,
            typer.Option(
                "--compile-denoiser/--no-compile-denoiser",
                help="torch.compile Boltz denoiser (default: off)",
            ),
        ] = False,
        compile_mode: Annotated[
            str,
            typer.Option(
                "--compile-mode",
                help="torch.compile mode for denoiser (default: default)",
            ),
        ] = "default",
        biasfactor: Annotated[
            float, typer.Option("--biasfactor", help="OPES bias factor (default: 10)")
        ] = 10.0,
        barrier: Annotated[
            float, typer.Option("--barrier", help="OPES barrier height (default: 50)")
        ] = 50.0,
        opes_pace: Annotated[
            int,
            typer.Option(
                "--opes-pace",
                help="Deposit OPES kernel every N accepted TPS MC steps (default: 1)",
            ),
        ] = 1,
        reshuffle_prob: Annotated[
            float, typer.Option("--reshuffle-prob", help="TPS reshuffle probability")
        ] = 0.20,
        min_kernels: Annotated[
            int,
            typer.Option(
                "--min-kernels",
                help="Minimum deposited kernels for kernel STATE FES (default: 3)",
            ),
        ] = 3,
        fes_plot_interval: Annotated[
            int,
            typer.Option(
                "--fes-plot-interval",
                help="Regenerate OPES FES compare PNG every N MC steps (0=disable)",
            ),
        ] = 100,
        fes_reweight: Annotated[
            bool,
            typer.Option(
                "--fes-reweight",
                help="Also compute COLVAR reweighting diagnostic FES",
            ),
        ] = False,
        kbt: Annotated[
            float | None,
            typer.Option("--kbt", help="Thermal energy kBT in kJ/mol (default: 300 K)")
        ] = None,
        cv_x: Annotated[
            str,
            typer.Option(
                "--cv-x",
                help="X-axis CV name for FES plots (default: ligand_rmsd)",
            ),
        ] = "ligand_rmsd",
        cv_y: Annotated[
            str,
            typer.Option(
                "--cv-y",
                help="Y-axis CV name for FES plots (default: ligand_contacts)",
            ),
        ] = "ligand_contacts",
    ) -> None:
        """Run TPS+OPES for one benchmark case manifest, then score and write metrics.json."""
        try:
            _execute_suite_run(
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
