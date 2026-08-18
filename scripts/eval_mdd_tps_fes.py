#!/usr/bin/env python3
"""TPS+OPES sampling with κ-Heun kernels and MDD OPES kernel STATE FES.

Architecture-agnostic evaluation driver for protein-ligand MDD targets using
``ligand_rmsd`` × ``ligand_contacts`` CVs (same as reference MD FES).

Primary FES estimator: OPES kernel STATE (``fes_state_grid_2d``, PLUMED
``FES_from_State`` parity). Terminal-sample histogram/GPR is **not** used.

Generate reference FES first::

    python scripts/estimate_mdd_fes.py --target 1a9u \\
        --output outputs/mdd_fes/1a9u

Then run TPS+OPES FES evaluation (pretrained Boltz-2, no adjoint checkpoint)::

    python scripts/eval_mdd_tps_fes.py \\
        --yaml data/campaigns/eval/mdd_tps_boltz_eval.yaml \\
        --target 1a9u \\
        --boltz-yaml data/boltz_yamls/mdd/tps_panel/1a9u.yaml \\
        --kernel boltz \\
        --n-sde-steps 32 --integrator heun --no-compile-denoiser \\
        --n-mc-steps 50 \\
        --opes-cv ligand_rmsd,ligand_contacts \\
        --output outputs/mdd_tps_fes/1a9u \\
        --reference-fes outputs/mdd_fes/1a9u/fes_ligand_rmsd_ligand_contacts.npz
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Literal

from dataclasses import replace

import numpy as np
import torch

from tps_cofolding.evaluation.mdd_fes import boltz_yaml_for_mdd_target
from tps_cofolding.evaluation.tps.cv_setup import resolve_mdd_tps_cv_context
from tps_cofolding.evaluation.tps.bias_config import cli_bias_overrides_from_args
from tps_cofolding.evaluation.tps.fes_runner import make_mdd_ligand_cv_fn, run_mdd_tps_fes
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
    allowed = {"ligand_rmsd", "ligand_contacts", "ligand_pocket_dist"}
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
    n_sde_steps: int | None = None,
    integrator: IntegratorName = "heun",
) -> TPSForwardKernel:
    """Construct a forward kernel from an adjoint inference session."""
    resolved_steps = _resolve_eval_n_sde_steps(session, n_sde_steps)
    match kernel:
        case "boltz":
            from tps_cofolding.evaluation.tps.boltz_heun_kernel import BoltzHeunKernel

            bundle = session.bundle  # type: ignore[attr-defined]
            return BoltzHeunKernel(bundle.core, n_steps=resolved_steps)
        case "controller":
            raise ValueError(
                "controller kernel is not supported in tps-cofolding v1; use --kernel boltz"
            )
        case _:
            raise ValueError(f"unknown kernel: {kernel!r}")


def _validate_opes_cv(opes_cv: tuple[str, ...]) -> None:
    ndim = len(opes_cv)
    if ndim == 1:
        return
    if ndim == 2 and opes_cv in {
        ("ligand_rmsd", "ligand_contacts"),
        ("ligand_pocket_dist", "ligand_rmsd"),
        ("ligand_rmsd", "ligand_pocket_dist"),
    }:
        return
    raise ValueError(
        "MDD TPS FES supports ligand_rmsd×ligand_contacts, "
        "ligand_pocket_dist×ligand_rmsd (2D), or a single CV; "
        f"got {opes_cv!r}"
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
    """Build OPES bias for MDD ligand RMSD / contact CVs.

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
        params={
            "barrier": float(barrier),
            "biasfactor": float(biasfactor),
            "sigma": 0.2,
        },
        pace=int(pace),
        device=device,
        **kwargs,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True, help="MDD target name (e.g. 1a9u)")
    parser.add_argument(
        "--yaml",
        type=Path,
        required=True,
        help="Adjoint / bridge-matching campaign YAML",
    )
    parser.add_argument(
        "--kernel",
        choices=("boltz", "controller"),
        default="boltz",
        help="Forward integrator backend (default: boltz)",
    )
    parser.add_argument("--output", type=Path, required=True, help="Artifact output directory")
    parser.add_argument(
        "--n-mc-steps",
        type=int,
        default=200,
        help="TPS MC steps (default: 200)",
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
            "GPU utilization and samples/step; requires --bias-engine torch."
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
        help="torch.compile mode for denoiser (default: default)",
    )
    parser.add_argument(
        "--opes-cv",
        type=_parse_opes_cv,
        default=None,
        help="Comma-separated OPES CVs (default: campaign bias.cvs or ligand_rmsd,ligand_contacts)",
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
        help="Minimum shoot index as fraction of path length (0=anywhere; "
        "higher biases shooting toward path end for convergence)",
    )
    parser.add_argument(
        "--min-kernels",
        type=int,
        default=3,
        help="Minimum deposited kernels required for kernel STATE FES (default: 3)",
    )
    parser.add_argument(
        "--fes-plot-interval",
        type=int,
        default=100,
        help="Regenerate OPES FES compare PNG every N MC steps (0=disable; default: 100)",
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
        help="Override Boltz target YAML (default: tps_panel or test split)",
    )
    parser.add_argument(
        "--native-cache-dir",
        type=Path,
        default=Path("cache/bm_targets/mdd"),
        help="Directory with {target}_native_x1.npz caches",
    )
    parser.add_argument(
        "--reference-fes",
        type=Path,
        default=None,
        help="Optional reference fes_ligand_rmsd_ligand_contacts.npz for compare PNG",
    )
    parser.add_argument("--kbt", type=float, default=None)
    parser.add_argument(
        "--cv-x",
        choices=("ligand_rmsd", "ligand_contacts", "ligand_pocket_dist"),
        default="ligand_rmsd",
    )
    parser.add_argument(
        "--cv-y",
        choices=("ligand_rmsd", "ligand_contacts", "ligand_pocket_dist"),
        default="ligand_contacts",
    )
    parser.add_argument("--repo-root", type=Path, default=None)
    parser.add_argument("--verbose", "-v", action="store_true")
    return parser


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    return build_arg_parser().parse_args(argv)


def _resolve_topo_npz(session: object) -> Path:
    bundle = session.bundle  # type: ignore[attr-defined]
    aa_topo = getattr(bundle, "all_atom_topology", None)
    topo_npz = getattr(bundle, "topo_npz", None)
    if topo_npz is None and aa_topo is not None:
        topo_npz = getattr(aa_topo, "topo_npz", None)
    if aa_topo is None:
        raise RuntimeError("all_atom_topology required for MDD ligand CV computation")
    if topo_npz is None:
        raise RuntimeError(
            "bundle.topo_npz is required for MDD CVs; rebuild Boltz prep for this target"
        )
    path = Path(str(topo_npz))
    if not path.is_file():
        raise FileNotFoundError(f"topo_npz not found: {path}")
    return path


def _run_one_target(args: argparse.Namespace) -> None:
    from tps_cofolding.config.yaml_config import load_yaml
    from tps_cofolding.core.inference.boltz_eval_session import build_boltz_eval_session

    target_name = str(args.target)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    root = args.repo_root or repo_root()

    boltz_yaml = args.boltz_yaml
    if boltz_yaml is None:
        boltz_yaml = boltz_yaml_for_mdd_target(target_name, repo_root=root)

    if args.kernel == "controller":
        raise ValueError("controller kernel is not supported in tps-cofolding v1; use --kernel boltz")

    logger.info(
        "TPS+OPES MDD FES for %s (kernel=%s, pretrained Boltz-2, n_mc_steps=%d)",
        target_name,
        args.kernel,
        args.n_mc_steps,
    )

    campaign_cfg = load_yaml(args.yaml.resolve())
    cli_overrides = cli_bias_overrides_from_args(args)
    bias_cfg = resolve_bias_config_from_campaign(campaign_cfg, cli_overrides)
    if not bias_cfg.cvs:
        bias_cfg = replace(bias_cfg, cvs=("ligand_rmsd", "ligand_contacts"))
    _validate_opes_cv(bias_cfg.cvs)
    opes_cv = bias_cfg.cvs
    cv_x = str(opes_cv[0]) if len(opes_cv) >= 1 else args.cv_x
    cv_y = str(opes_cv[1]) if len(opes_cv) >= 2 else args.cv_y

    session = build_boltz_eval_session(
        args.yaml.resolve(),
        out_dir=output_dir,
        device=args.device,
        cache=args.cache,
        boltz_yaml_override=boltz_yaml,
        cfg=campaign_cfg,
        multiplicity=args.n_walkers,
    )
    n_walkers = int(getattr(session.bundle.core, "multiplicity", 1))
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
    logger.info(
        "Session ready: n_atoms=%d n_sde_steps=%d (rollout=%d) integrator=%s compile=%s n_walkers=%d",
        int(session.n_real),
        n_sde_steps,
        int(session.n_sde_steps),
        args.integrator,
        bool(args.compile_denoiser),
        n_walkers,
    )

    topo_npz = _resolve_topo_npz(session)
    cv_ctx = resolve_mdd_tps_cv_context(
        session,
        target_name,
        topo_npz=topo_npz,
        cache_dir=args.native_cache_dir,
        repo_root=root,
    )
    native_ang = cv_ctx.native_ang
    cv_fn = make_mdd_ligand_cv_fn(
        native_ang,
        topo_npz,
        cv_names=opes_cv,
        all_atom_topology=cv_ctx.all_atom_topology,
    )
    opes_bias = build_bias_from_config(
        bias_cfg, device=session.device, work_dir=output_dir
    )
    kernel = build_tps_kernel(
        session,
        args.kernel,
        n_sde_steps=n_sde_steps,
        integrator=args.integrator,
    )
    logger.info(
        "TPS kernel built (kernel=%s, n_sde_steps=%d, integrator=%s)",
        args.kernel,
        getattr(kernel, "n_steps", n_sde_steps),
        args.integrator,
    )

    mc_log_path = output_dir / "tps_mc.jsonl"
    colvar_path = output_dir / "opes_colvar.dat" if args.fes_reweight else None
    from tps_cofolding.evaluation.mdd_fes import native_boltz_cv_values
    from tps_cofolding.physics.bias.cv_contract import validate_cv_bias_contract

    validate_cv_bias_contract(
        opes_cv,
        opes_bias,
        cv_fn,
        reference_coords=torch.as_tensor(native_ang, dtype=torch.float64),
    )
    native_cv = native_boltz_cv_values(
        native_ang,
        opes_cv,
        topo_npz=topo_npz,
        all_atom_topology=cv_ctx.all_atom_topology,
    )
    logger.info(
        "Native holo CV marker (%s): %s=%.4f, %s=%.4f",
        target_name,
        opes_cv[0],
        native_cv[0],
        opes_cv[1],
        native_cv[1],
    )
    _legacy, samples, collection = run_mdd_tps_fes(
        kernel,
        native_ang,
        target_name,
        topo_npz=topo_npz,
        n_mc_steps=int(args.n_mc_steps),
        opes_bias=opes_bias,
        cv_fn=cv_fn,
        output_dir=output_dir,
        kbt=float(bias_cfg.kbt),
        cv_x=cv_x,
        cv_y=cv_y,
        cv_names=opes_cv,
        reshuffle_prob=float(args.reshuffle_prob),
        shoot_min_frac=float(args.shoot_min_frac),
        checkpoint_root=output_dir,
        log_path=mc_log_path,
        reference_fes=args.reference_fes,
        min_kernels=int(args.min_kernels),
        fes_reweight=bool(args.fes_reweight),
        colvar_path=colvar_path,
        device=session.device,
        fes_plot_interval=int(args.fes_plot_interval),
        native_cv=native_cv,
        n_walkers=n_walkers,
    )

    opes_fes = collection.opes_fes
    if opes_fes is None:
        raise RuntimeError("TPS run did not produce OPES kernel FES")
    finite = opes_fes.fes_2d_kbt[np.isfinite(opes_fes.fes_2d_kbt)]
    min_f = float(finite.min()) if finite.size else float("nan")
    logger.info(
        "TPS OPES kernel FES for %s: n_accepted=%d n_kernels=%d min(F/kBT)=%.3f -> %s",
        target_name,
        collection.terminal_coords_ang.shape[0],
        opes_fes.n_kernels,
        min_f,
        output_dir,
    )
    logger.info("Collected %d terminal frames", samples.n_frames)

    stem = f"model_fes_{opes_fes.cv_x}_{opes_fes.cv_y}"
    logger.info("Wrote rich FES plot: %s", output_dir / f"{stem}.png")
    if args.reference_fes is not None:
        logger.info("Wrote compare plot: %s", output_dir / f"{stem}_compare.png")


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
