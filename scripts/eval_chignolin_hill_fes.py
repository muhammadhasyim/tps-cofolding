#!/usr/bin/env python3
"""TPS+OPES FES for chignolin Hill CVs with Boltz-2 + AMARO energy.

Generate reference FES first::

    tps-cofolding prep torchmd --target chignolin --components reference_md
    python scripts/estimate_chignolin_hill_fes.py --target chignolin \\
        --output outputs/torchmd_fes/chignolin

Then run Boltz-2 + AMARO TPS+OPES (~500 MC steps)::

    python scripts/eval_chignolin_hill_fes.py \\
        --yaml data/campaigns/eval/chignolin_hill_boltz_amaro.yaml \\
        --reference-fes outputs/torchmd_fes/chignolin/fes_d_asp3n_gly7o_d_asp3n_thr8o.npz \\
        --output outputs/chignolin_hill_fes/boltz2_amaro
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import replace
from pathlib import Path
from typing import Literal

import numpy as np

from tps_cofolding.evaluation.asbs_sampler_evaluator import ca_indices_from_atom_keys
from tps_cofolding.evaluation.chignolin_hill_cvs import (
    CV_X,
    CV_Y,
    HILL_CV_NAMES,
    atom_keys_from_boltz_bundle,
    make_chignolin_hill_cv_fn,
    native_hill_cv,
)
from tps_cofolding.evaluation.torchmd_fes import (
    boltz_yaml_for_target,
    load_native_coords_angstrom,
)
from tps_cofolding.evaluation.tps.backend_setup import (
    assign_amaro_bead_types_from_boltz_feats,
    build_boltzmann_energy_fn,
    build_eval_tps_kernel,
    capability_for_eval_session,
    resolve_cli_backend,
)
from tps_cofolding.evaluation.tps.bias_config import cli_bias_overrides_from_args
from tps_cofolding.evaluation.tps.boltzmann_cli import add_boltzmann_cli_args
from tps_cofolding.evaluation.tps.fes_runner import run_tps_fes
from tps_cofolding.evaluation.tps.kernel import TPSForwardKernel
from tps_cofolding.evaluation.tps.opes_fes_estimate import (
    plot_opes_kernel_fes_compare,
    plot_opes_kernel_fes_with_native,
    postprocess_opes_kernel_fes_from_dir,
)
from tps_cofolding.physics.bias import build_bias_from_config, resolve_bias_config_from_campaign
from tps_cofolding.paths import repo_root

logger = logging.getLogger(__name__)

IntegratorName = Literal["heun", "euler"]


def _resolve_eval_n_sde_steps(session: object, n_sde_steps: int | None) -> int:
    if n_sde_steps is not None:
        return int(n_sde_steps)
    sys_cfg = getattr(session, "cfg", {}).get("system") or {}  # type: ignore[union-attr]
    diffusion_steps = int(sys_cfg.get("diffusion_steps", 32))
    rollout_steps = int(session.n_sde_steps)  # type: ignore[attr-defined]
    return min(diffusion_steps, rollout_steps)


def _validate_hill_opes_cv(opes_cv: tuple[str, ...]) -> None:
    if opes_cv == HILL_CV_NAMES:
        return
    raise ValueError(f"chignolin Hill FES requires OPES CVs {HILL_CV_NAMES!r}; got {opes_cv!r}")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", default="chignolin", help="TorchMD catalog target")
    parser.add_argument(
        "--yaml",
        type=Path,
        default=Path("data/campaigns/eval/chignolin_hill_boltz_amaro.yaml"),
        help="Eval campaign YAML",
    )
    parser.add_argument("--output", type=Path, required=True, help="Artifact output directory")
    parser.add_argument(
        "--n-mc-steps",
        type=int,
        default=500,
        help="TPS MC steps (default: 500)",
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
        help="Integrator (default: heun)",
    )
    parser.add_argument(
        "--compile-denoiser",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="torch.compile Boltz denoiser (default: off)",
    )
    parser.add_argument(
        "--compile-mode",
        default="default",
        help="torch.compile mode for denoiser",
    )
    add_boltzmann_cli_args(parser)
    parser.add_argument(
        "--bias-engine",
        choices=("torch", "plumed"),
        default=None,
        help="Bias backend override (default: campaign)",
    )
    parser.add_argument("--biasfactor", type=float, default=None)
    parser.add_argument("--barrier", type=float, default=None)
    parser.add_argument("--opes-pace", type=int, default=None)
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
        help="Override Boltz target YAML (default: torchmd manifest)",
    )
    parser.add_argument(
        "--native-cache-dir",
        type=Path,
        default=Path("cache/bm_targets/torchmd_all_atom"),
        help="Directory with {target}_native_x1.npz caches",
    )
    parser.add_argument(
        "--reference-fes",
        type=Path,
        default=None,
        help="Optional TorchMD Hill-CV reference npz for compare PNG",
    )
    parser.add_argument("--kbt", type=float, default=None)
    parser.add_argument(
        "--fes-grid-min",
        type=float,
        default=0.0,
        help="Fixed OPES FES grid minimum (Å, default: 0)",
    )
    parser.add_argument(
        "--fes-grid-max",
        type=float,
        default=20.0,
        help="Fixed OPES FES grid maximum (Å, default: 20)",
    )
    parser.add_argument(
        "--n-grid-points",
        type=int,
        default=80,
        help="OPES FES grid points per axis (default: 80)",
    )
    parser.add_argument("--repo-root", type=Path, default=None)
    parser.add_argument("--verbose", "-v", action="store_true")
    return parser


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    return build_arg_parser().parse_args(argv)


def _run_one_target(args: argparse.Namespace) -> None:
    from tps_cofolding.config.yaml_config import load_yaml
    from tps_cofolding.core.inference.boltz_eval_session import build_boltz_eval_session

    target_name = str(args.target)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    root = args.repo_root or repo_root()

    boltz_yaml = args.boltz_yaml
    if boltz_yaml is None:
        boltz_yaml = boltz_yaml_for_target(target_name, repo_root=root)

    campaign_cfg = load_yaml(args.yaml.resolve())
    cli_overrides = cli_bias_overrides_from_args(args)
    bias_cfg = resolve_bias_config_from_campaign(campaign_cfg, cli_overrides)
    if not bias_cfg.cvs:
        bias_cfg = replace(bias_cfg, cvs=HILL_CV_NAMES)
    _validate_hill_opes_cv(bias_cfg.cvs)
    opes_cv = bias_cfg.cvs

    logger.info(
        "Chignolin Hill TPS+OPES (Boltz-2 + AMARO, n_mc_steps=%d, CVs=%s)",
        args.n_mc_steps,
        opes_cv,
    )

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

    n_sde_steps = _resolve_eval_n_sde_steps(session, args.n_sde_steps)
    backend_name = resolve_cli_backend(backend="boltz2")
    kernel: TPSForwardKernel = build_eval_tps_kernel(
        session, backend_name, n_sde_steps=n_sde_steps
    )

    atom_keys = atom_keys_from_boltz_bundle(session.bundle)
    cv_fn, _, hill_indices = make_chignolin_hill_cv_fn(atom_keys)
    logger.info(
        "Hill atom indices: asp3_n=%d gly7_o=%d thr8_o=%d (n_atoms=%d)",
        hill_indices.asp3_n,
        hill_indices.gly7_o,
        hill_indices.thr8_o,
        int(session.n_real),
    )

    aa_topo = getattr(session.bundle, "all_atom_topology", None)
    if aa_topo is not None:
        ca_indices = ca_indices_from_atom_keys(aa_topo.atom_keys)
    else:
        ca_indices = np.array([hill_indices.asp3_n], dtype=np.int64)

    try:
        native_ang = load_native_coords_angstrom(
            target_name,
            cache_dir=args.native_cache_dir,
            repo_root=root,
        )
    except FileNotFoundError:
        init_path = kernel.generate_path(batch_size=1)
        native_ang = init_path.terminal.detach().cpu().numpy().astype(np.float64)
        if native_ang.ndim == 3:
            native_ang = native_ang[0]
        logger.warning(
            "Native X1 cache missing (%s); using Boltz initial structure for native_cv",
            args.native_cache_dir / f"{target_name}_native_x1.npz",
        )
    native_cv = native_hill_cv(native_ang, hill_indices)
    logger.info("Native Hill CV (Å): %s=%.3f %s=%.3f", CV_X, native_cv[0], CV_Y, native_cv[1])

    opes_bias = build_bias_from_config(
        bias_cfg, device=session.device, work_dir=output_dir
    )
    capability = capability_for_eval_session(session, backend_name)
    amaro_beads = None
    if aa_topo is None:
        amaro_beads = assign_amaro_bead_types_from_boltz_feats(session.bundle.batch)
    energy_fn, energy_meta = build_boltzmann_energy_fn(
        capability,
        energy_backend=args.energy_backend,
        amaro_bead_assignment=amaro_beads,
        all_atom_topology=aa_topo,
        device=session.device,
        repo=root,
    )
    if energy_fn is not None:
        logger.info(
            "Boltzmann sampling: resolved=%s",
            energy_meta.get("energy_backend_resolved"),
        )

    axis_bounds = (float(args.fes_grid_min), float(args.fes_grid_max))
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
            cv_x=CV_X,
            cv_y=CV_Y,
            cv_names=opes_cv,  # type: ignore[arg-type]
            reshuffle_prob=float(args.reshuffle_prob),
            shoot_min_frac=float(args.shoot_min_frac),
            checkpoint_root=output_dir,
            log_path=mc_log_path,
            reference_fes=args.reference_fes,
            min_kernels=int(args.min_kernels),
            n_grid_points=int(args.n_grid_points),
            fes_reweight=bool(args.fes_reweight),
            colvar_path=colvar_path,
            device=session.device,
            native_cv=native_cv,
            energy_fn=energy_fn,
            amaro_uncalibrated=bool(energy_meta.get("amaro_uncalibrated_absolute")),
            axis_x_bounds=axis_bounds,
            axis_y_bounds=axis_bounds,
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
    if opes_fes is None:
        opes_fes = postprocess_opes_kernel_fes_from_dir(
            output_dir,
            target_name=target_name,
            cv_x=CV_X,
            cv_y=CV_Y,
            cv_names=opes_cv,  # type: ignore[arg-type]
            min_kernels=1,
            n_grid_points=int(args.n_grid_points),
            axis_x_bounds=axis_bounds,
            axis_y_bounds=axis_bounds,
            native_cv=native_cv,
            reference_fes=args.reference_fes,
            device=session.device,
        )

    finite = opes_fes.fes_2d_kbt[np.isfinite(opes_fes.fes_2d_kbt)]
    min_f = float(finite.min()) if finite.size else float("nan")
    n_accepted = int(collection.terminal_coords_ang.shape[0]) if collection is not None else 0
    if collection is None and (output_dir / "tps_terminal_ensemble.npz").is_file():
        n_accepted = int(np.load(output_dir / "tps_terminal_ensemble.npz")["n_accepted"])
    logger.info(
        "OPES kernel FES: n_accepted=%d n_kernels=%d min(F/kBT)=%.3f -> %s",
        n_accepted,
        opes_fes.n_kernels,
        min_f,
        output_dir,
    )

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
                model_panel_title="Boltz-2+AMARO TPS+OPES",
            )
            logger.info("Wrote compare plot: %s", compare_png)

    _ = samples if collection is not None else None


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
