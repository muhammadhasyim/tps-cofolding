#!/usr/bin/env python3
"""TPS+OPES sampling with Boltz-2 Heun kernels and OPES kernel STATE FES.

Boltz-only evaluation driver for GB99dms protein targets using Cα Rg × RMSD CVs.

Generate reference FES first::

    python scripts/estimate_gb99dms_fes.py --target ubiquitin \\
        --output outputs/ref_fes/ubiquitin

Then run TPS+OPES FES evaluation (pretrained Boltz-2, no checkpoint)::

    python scripts/eval_gb99dms_tps_fes.py \\
        --yaml data/campaigns/eval/gb99dms_tps_boltz_eval.yaml \\
        --target ubiquitin \\
        --kernel boltz \\
        --n-sde-steps 32 --no-compile-denoiser \\
        --n-mc-steps 200 \\
        --opes-cv rg,rmsd \\
        --output outputs/tps_fes/ubiquitin \\
        --reference-fes outputs/ref_fes/ubiquitin/fes_rg_rmsd.npz
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Literal

from dataclasses import replace

import numpy as np

from tps_cofolding.evaluation.asbs_sampler_evaluator import (
    ca_indices_from_atom_keys,
    ca_indices_from_boltz_topo_npz,
)
from tps_cofolding.evaluation.gb99dms_fes import (
    boltz_yaml_for_target,
    load_native_coords_angstrom,
)
from tps_cofolding.evaluation.tps.bias_config import cli_bias_overrides_from_args
from tps_cofolding.evaluation.tps.fes_runner import make_ca_rg_rmsd_cv_fn, run_tps_fes
from tps_cofolding.evaluation.tps.opes_fes_estimate import (
    plot_opes_kernel_fes_compare,
    plot_opes_kernel_fes_with_native,
    postprocess_opes_kernel_fes_from_dir,
)
from tps_cofolding.evaluation.tps.boltzmann_cli import add_boltzmann_cli_args
from tps_cofolding.evaluation.tps.kernel import TPSForwardKernel
from tps_cofolding.physics.bias import build_bias, build_bias_from_config, resolve_bias_config_from_campaign

from tps_cofolding.paths import repo_root

logger = logging.getLogger(__name__)

KernelName = Literal["boltz", "controller"]
IntegratorName = Literal["heun", "euler"]


def _parse_opes_cv(raw: str) -> tuple[str, ...]:
    names = tuple(part.strip().lower() for part in raw.split(",") if part.strip())
    if not names:
        raise argparse.ArgumentTypeError("opes-cv must list at least one CV")
    allowed = {"rg", "rmsd"}
    unknown = [name for name in names if name not in allowed]
    if unknown:
        raise argparse.ArgumentTypeError(
            f"unsupported opes-cv {unknown!r}; allowed: {sorted(allowed)}"
        )
    return names


def _resolve_eval_n_sde_steps(session: object, n_sde_steps: int | None) -> int:
    """Default eval ladder length: min(system.diffusion_steps, rollout.n_sde_steps)."""
    if n_sde_steps is not None:
        return int(n_sde_steps)
    sys_cfg = getattr(session, "cfg", {}).get("system") or {}  # type: ignore[union-attr]
    diffusion_steps = int(sys_cfg.get("diffusion_steps", 32))
    rollout_steps = int(session.n_sde_steps)  # type: ignore[attr-defined]
    return min(diffusion_steps, rollout_steps)


def build_tps_kernel(
    session: object,
    kernel: KernelName,
    *,
    backend: str | None = None,
    n_sde_steps: int | None = None,
    integrator: IntegratorName = "heun",
) -> TPSForwardKernel:
    """Construct a forward kernel from an adjoint inference session."""
    del integrator
    from tps_cofolding.evaluation.tps.backend_setup import build_eval_tps_kernel, resolve_cli_backend

    resolved_steps = _resolve_eval_n_sde_steps(session, n_sde_steps)
    backend_name = resolve_cli_backend(backend=backend, kernel=kernel)
    return build_eval_tps_kernel(session, backend_name, n_sde_steps=resolved_steps)


def _validate_opes_cv(opes_cv: tuple[str, ...]) -> None:
    ndim = len(opes_cv)
    if ndim == 1:
        return
    if ndim == 2 and opes_cv == ("rg", "rmsd"):
        return
    raise ValueError(
        f"gb99dms TPS FES supports rg,rmsd (2D) or a single CV; got {opes_cv!r}"
    )


def build_opes_bias(
    *,
    opes_cv: tuple[str, ...],
    cv_fn: object,
    device: str | object,
    kbt: float,
    biasfactor: float,
    barrier: float,
    pace: int,
    engine: str = "plumed",
    work_dir: Path | None = None,
):
    """Build OPES bias for gb99dms Rg/RMSD CVs (nm).

    Thin wrapper over :func:`tps_cofolding.physics.bias.build_bias`; kept as a
    named entry point so the CLI/tests don't need the generic factory shape.
    """
    del cv_fn
    _validate_opes_cv(opes_cv)
    kwargs: dict = {}
    if work_dir is not None:
        kwargs["work_dir"] = work_dir
    return build_bias(
        opes_cv,
        engine=engine,
        method="opes_metad",
        kbt=float(kbt),
        params={"barrier": float(barrier), "biasfactor": float(biasfactor)},
        pace=int(pace),
        device=device,
        **kwargs,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True, help="GB99dms catalog target (e.g. ubiquitin)")
    parser.add_argument(
        "--yaml",
        type=Path,
        required=True,
        help="Eval campaign YAML (e.g. gb99dms_tps_boltz_eval.yaml)",
    )
    parser.add_argument(
        "--kernel",
        choices=("boltz", "controller"),
        default="boltz",
        help="Legacy alias for --backend boltz2 (default: boltz)",
    )
    add_boltzmann_cli_args(parser)
    parser.add_argument("--output", type=Path, required=True, help="Artifact output directory")
    parser.add_argument(
        "--n-mc-steps",
        type=int,
        default=200,
        help="TPS MC steps (default: 200; use 2000 for long production runs)",
    )
    parser.add_argument(
        "--n-sde-steps",
        type=int,
        default=None,
        help="SDE ladder steps (default: min(system.diffusion_steps, rollout.n_sde_steps))",
    )
    parser.add_argument(
        "--n-walkers",
        type=int,
        default=None,
        help=(
            "Number of parallel TPS walkers batched into one rollout "
            "(multiplicity). Default: system.tps_walkers or 1. Values >1 raise "
            "GPU utilization and samples/step; requires bias.engine: torch."
        ),
    )
    parser.add_argument(
        "--integrator",
        choices=("heun", "euler"),
        default="heun",
        help="κ-Karras integrator for controller kernel (default: heun)",
    )
    parser.add_argument(
        "--compile-denoiser",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="torch.compile Boltz denoiser (default: off for Boltz baseline eval)",
    )
    parser.add_argument(
        "--compile-mode",
        default="default",
        help="torch.compile mode for denoiser (default: default; avoid reduce-overhead with FlashIPA)",
    )
    parser.add_argument(
        "--opes-cv",
        type=_parse_opes_cv,
        default=None,
        help="Comma-separated OPES CVs in nm (default: campaign bias.cvs or rg,rmsd)",
    )
    parser.add_argument(
        "--bias-engine",
        choices=("torch", "plumed"),
        default=None,
        help="Bias backend override (default: campaign bias.engine or torch)",
    )
    parser.add_argument("--biasfactor", type=float, default=None)
    parser.add_argument("--barrier", type=float, default=None)
    parser.add_argument(
        "--opes-pace",
        type=int,
        default=None,
        help="Deposit OPES kernel every N accepted TPS MC steps (default: campaign bias.pace or 1)",
    )
    parser.add_argument("--reshuffle-prob", type=float, default=0.20)
    parser.add_argument(
        "--shoot-min-frac",
        type=float,
        default=0.0,
        help=(
            "Bias the shooting point k to the late fraction of the path, "
            "k ~ Uniform[ceil(frac*(L-1)), L-1] (default: 0.0, i.e. legacy "
            "uniform-over-full-path shooting). Larger values shrink the "
            "regenerated suffix and typically raise Metropolis acceptance."
        ),
    )
    parser.add_argument(
        "--min-kernels",
        type=int,
        default=3,
        help="Minimum deposited kernels for kernel STATE FES (default: 3)",
    )
    parser.add_argument(
        "--fes-reweight",
        action="store_true",
        help="Also compute COLVAR reweighting diagnostic FES",
    )
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--cache", type=Path, default=None, help="Boltz model cache")
    parser.add_argument(
        "--boltz-yaml",
        type=Path,
        default=None,
        help="Override Boltz target YAML (default: train manifest)",
    )
    parser.add_argument(
        "--native-cache-dir",
        type=Path,
        default=Path("cache/bm_targets/gb99dms"),
        help="Directory with {target}_native_x1.npz caches",
    )
    parser.add_argument(
        "--reference-fes",
        type=Path,
        default=None,
        help="Optional reference fes_rg_rmsd.npz for compare PNG",
    )
    parser.add_argument("--kbt", type=float, default=None)
    parser.add_argument("--cv-x", choices=("rg", "rmsd"), default="rg")
    parser.add_argument("--cv-y", choices=("rg", "rmsd"), default="rmsd")
    parser.add_argument(
        "--decaf-checkpoint",
        type=Path,
        default=None,
        help="DeCAF-Boltz1 checkpoint (default: cache/decaf/decaf_ckpt.ckpt)",
    )
    parser.add_argument("--repo-root", type=Path, default=None)
    parser.add_argument("--verbose", "-v", action="store_true")
    return parser


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    return build_arg_parser().parse_args(argv)


def _resolve_boltz_yaml_path(
    *,
    target_name: str,
    campaign_cfg: dict,
    root: Path,
    boltz_yaml_arg: Path | None,
) -> Path:
    """Resolve Boltz YAML: CLI override > campaign system.boltz_yaml > train/{target}.yaml."""
    if boltz_yaml_arg is not None:
        path = boltz_yaml_arg.expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"boltz_yaml not found: {path}")
        return path.resolve()

    sys_cfg = campaign_cfg.get("system") or {}
    campaign_yaml = sys_cfg.get("boltz_yaml")
    if campaign_yaml:
        path = Path(str(campaign_yaml)).expanduser()
        if not path.is_file():
            repo_candidate = (root / path).resolve()
            if repo_candidate.is_file():
                return repo_candidate
            raise FileNotFoundError(f"campaign system.boltz_yaml not found: {path}")
        return path.resolve()

    yaml_candidate = root / "data" / "boltz_yamls" / "gb99dms" / "train" / f"{target_name}.yaml"
    if yaml_candidate.is_file():
        return yaml_candidate.resolve()
    return boltz_yaml_for_target(target_name, repo_root=root)


def _native_cv_nm(native_ang: np.ndarray, ca_indices: np.ndarray) -> tuple[float, float]:
    from tps_cofolding.evaluation.asbs_sampler_evaluator import compute_generated_cv_samples_nm

    native_np = np.asarray(native_ang, dtype=np.float64)
    if native_np.ndim == 2:
        native_np = native_np[np.newaxis, ...]
    rg_nm, rmsd_nm = compute_generated_cv_samples_nm(native_np, native_ang, ca_indices)
    return float(rg_nm[0]), float(rmsd_nm[0])


def _run_one_target(args: argparse.Namespace) -> None:
    from tps_cofolding.config.yaml_config import load_yaml
    from tps_cofolding.core.inference.boltz_eval_session import build_boltz_eval_session

    import torch

    target_name = str(args.target)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    root = args.repo_root or repo_root()

    campaign_cfg = load_yaml(args.yaml.resolve())

    boltz_yaml = _resolve_boltz_yaml_path(
        target_name=target_name,
        campaign_cfg=campaign_cfg,
        root=root,
        boltz_yaml_arg=args.boltz_yaml,
    )

    if args.kernel == "controller":
        raise ValueError("controller kernel is not supported in tps-cofolding v1; use --backend boltz2")

    from tps_cofolding.evaluation.tps.backend_setup import (
        build_boltzmann_energy_fn,
        capability_for_eval_session,
        resolve_cli_backend,
    )

    backend_name = resolve_cli_backend(backend=args.backend, kernel=args.kernel)

    logger.info(
        "TPS+OPES FES for %s (backend=%s, n_mc_steps=%d, energy=%s)",
        target_name,
        backend_name,
        args.n_mc_steps,
        args.energy_backend,
    )

    cli_overrides = cli_bias_overrides_from_args(args)
    bias_cfg = resolve_bias_config_from_campaign(campaign_cfg, cli_overrides)
    if not bias_cfg.cvs:
        bias_cfg = replace(bias_cfg, cvs=("rg", "rmsd"))
    _validate_opes_cv(bias_cfg.cvs)
    opes_cv = bias_cfg.cvs

    cache_dir = args.cache or (root / ".cache" / "boltz")
    aa_topo = None
    n_walkers = 1
    if backend_name == "boltz2":
        session = build_boltz_eval_session(
            args.yaml.resolve(),
            out_dir=output_dir,
            device=args.device,
            cache=cache_dir,
            boltz_yaml_override=boltz_yaml,
            cfg=campaign_cfg,
            multiplicity=args.n_walkers,
        )
        if args.compile_denoiser:
            try:
                import torch._inductor.config as inductor_config

                inductor_config.triton.cudagraphs = False
            except Exception:
                pass
            session.controller.enable_boltz_denoiser_compile(mode=str(args.compile_mode))
            logger.info(
                "Enabled Boltz denoiser torch.compile for inference (mode=%s, cudagraphs=off)",
                args.compile_mode,
            )
        n_sde_steps = _resolve_eval_n_sde_steps(session, args.n_sde_steps)
        aa_topo = getattr(session.bundle, "all_atom_topology", None)
        n_walkers = int(getattr(session.bundle.core, "multiplicity", 1))
    elif backend_name == "decaf_boltz1":
        from tps_cofolding.backends.boltz.session import boltz_results_run_dir
        from tps_cofolding.backends.decaf.session import build_decaf_session

        run_dir = boltz_results_run_dir(output_dir, boltz_yaml.stem)
        n_sde_steps = int(args.n_sde_steps or 10)
        session = build_decaf_session(
            yaml_path=boltz_yaml.resolve(),
            cache=cache_dir,
            boltz_run_dir=run_dir,
            device=torch.device(args.device),
            checkpoint=args.decaf_checkpoint,
            num_sampling_steps=n_sde_steps,
            multiplicity=1,
        )
    else:
        raise ValueError(f"unsupported backend for gb99dms eval: {backend_name!r}")

    logger.info(
        "Session ready: n_atoms=%d n_sde_steps=%d integrator=%s",
        int(session.n_real),
        n_sde_steps,
        args.integrator,
    )

    if aa_topo is None:
        aa_topo = getattr(session.bundle, "all_atom_topology", None)
    if aa_topo is not None:
        ca_indices = ca_indices_from_atom_keys(aa_topo.atom_keys)
    else:
        topo_npz = getattr(session.bundle, "topo_npz", None)
        if topo_npz is None:
            raise RuntimeError(
                "Cα CV computation requires all_atom_topology or bundle.topo_npz"
            )
        ca_indices = ca_indices_from_boltz_topo_npz(topo_npz)
    if ca_indices.size == 0:
        raise RuntimeError(f"no Cα atoms found for target {target_name!r}")

    kernel = build_tps_kernel(
        session,
        args.kernel,
        backend=args.backend,
        n_sde_steps=n_sde_steps,
        integrator=args.integrator,
    )
    native_cache_path = args.native_cache_dir / f"{target_name}_native_x1.npz"
    try:
        native_ang = load_native_coords_angstrom(
            target_name,
            cache_dir=args.native_cache_dir,
            repo_root=root,
        )
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"Native X1 cache required for Rg/RMSD CVs (RMSD reference = folded structure): "
            f"{native_cache_path}. "
            "Build with: tps-cofolding prep gb99dms --target {target} --skip-msa "
            "(requires third_party/GB99dms/structures/folded/{target}.pdb and Boltz prep)."
        ).format(target=target_name) from exc
    native_rg_nm, native_rmsd_nm = _native_cv_nm(native_ang, ca_indices)
    logger.info(
        "Native reference CVs (Rg × RMSD): rg=%.4f nm rmsd=%.6f nm from %s",
        native_rg_nm,
        native_rmsd_nm,
        native_cache_path,
    )
    cv_fn = make_ca_rg_rmsd_cv_fn(native_ang, ca_indices)
    opes_bias = build_bias_from_config(
        bias_cfg, device=session.device, work_dir=output_dir
    )
    capability = capability_for_eval_session(session, backend_name)
    amaro_beads = None
    if aa_topo is None and args.energy_backend in {"auto", "amaro"}:
        amaro_beads = assign_amaro_bead_types_from_boltz_feats(session.bundle.batch)
    energy_fn, energy_meta = build_boltzmann_energy_fn(
        capability,
        energy_backend=args.energy_backend,
        artifact_path=args.energy_artifact,
        target_name=target_name,
        amaro_checkpoint=args.amaro_checkpoint,
        amaro_bead_assignment=amaro_beads,
        all_atom_topology=aa_topo,
        device=session.device,
        repo=root,
    )
    if energy_fn is not None:
        logger.info(
            "Boltzmann sampling enabled: resolved=%s artifact=%s",
            energy_meta.get("energy_backend_resolved"),
            energy_meta.get("energy_artifact", "n/a"),
        )
    logger.info(
        "TPS kernel built (backend=%s, n_sde_steps=%d, integrator=%s)",
        backend_name,
        getattr(kernel, "n_steps", n_sde_steps),
        args.integrator,
    )

    mc_log_path = output_dir / "tps_mc.jsonl"
    colvar_path = output_dir / "opes_colvar.dat" if args.fes_reweight else None
    collection = None
    samples = None
    try:
        _legacy, samples, collection = run_tps_fes(
            kernel,
            native_ang,
            ca_indices,
            target_name,
            n_mc_steps=int(args.n_mc_steps),
            opes_bias=opes_bias,
            cv_fn=cv_fn,
            output_dir=output_dir,
            kbt=float(bias_cfg.kbt),
            cv_x=args.cv_x,
            cv_y=args.cv_y,
            cv_names=opes_cv,  # type: ignore[arg-type]
            reshuffle_prob=float(args.reshuffle_prob),
            shoot_min_frac=float(args.shoot_min_frac),
            checkpoint_root=output_dir,
            log_path=mc_log_path,
            reference_fes=args.reference_fes,
            min_kernels=int(args.min_kernels),
            fes_reweight=bool(args.fes_reweight),
            colvar_path=colvar_path,
            device=session.device,
            energy_fn=energy_fn,
            amaro_uncalibrated=bool(energy_meta.get("amaro_uncalibrated_absolute")),
            n_walkers=n_walkers,
        )
    except RuntimeError as exc:
        if mc_log_path.is_file():
            logger.warning(
                "TPS FES pipeline raised %s; post-processing OPES kernel FES from artifacts",
                exc,
            )
        else:
            raise

    opes_fes = collection.opes_fes if collection is not None else None
    native_rg_nm, native_rmsd_nm = _native_cv_nm(native_ang, ca_indices)
    native_cv = (native_rg_nm, native_rmsd_nm)
    if opes_fes is None:
        opes_fes = postprocess_opes_kernel_fes_from_dir(
            output_dir,
            target_name=target_name,
            cv_x=str(args.cv_x),
            cv_y=str(args.cv_y),
            cv_names=opes_cv,  # type: ignore[arg-type]
            min_kernels=1,
            native_cv=native_cv,
            reference_fes=args.reference_fes,
            device=session.device,
        )
    finite = opes_fes.fes_2d_kbt[np.isfinite(opes_fes.fes_2d_kbt)]
    min_f = float(finite.min()) if finite.size else float("nan")
    logger.info(
        "TPS OPES kernel FES for %s: n_accepted=%d n_kernels=%d min(F/kBT)=%.3f -> %s",
        target_name,
        int(collection.terminal_coords_ang.shape[0]) if collection is not None else int(
            np.load(output_dir / "tps_terminal_ensemble.npz")["n_accepted"]
            if (output_dir / "tps_terminal_ensemble.npz").is_file()
            else 0
        ),
        opes_fes.n_kernels,
        min_f,
        output_dir,
    )
    if samples is not None:
        logger.info("Collected %d terminal frames", samples.n_frames)

    stem = f"opes_fes_{opes_fes.cv_x}_{opes_fes.cv_y}"
    if collection is not None:
        plot_opes_kernel_fes_with_native(
            opes_fes,
            output_dir / f"{stem}_native.png",
            native_cv=native_cv,
        )
        if args.reference_fes is not None:
            compare_png = output_dir / f"{stem}_compare.png"
            plot_opes_kernel_fes_compare(
                opes_fes,
                args.reference_fes,
                compare_png,
                opes_bias=opes_bias,
                native_cv=native_cv,
            )
            logger.info("Wrote compare plot: %s", compare_png)


def main(argv: list[str] | None = None) -> None:
    from tps_cofolding.utils.runtime_env import configure_runtime_defaults

    configure_runtime_defaults()
    args = _parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s  %(message)s",
    )
    _run_one_target(args)


if __name__ == "__main__":
    main()
