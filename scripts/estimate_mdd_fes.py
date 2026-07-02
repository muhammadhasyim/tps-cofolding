#!/usr/bin/env python3
"""Estimate MDD free energy landscapes from protein-ligand MD trajectories.

MDD trajectories are much shorter (~2k frames) than GB99dms (~40k), so defaults
use stride=1, coarser histogram bins, and broader KDE/GPR smoothing.

Examples
--------
Single target:

    export PYTHONPATH=src/python
    python scripts/estimate_mdd_fes.py --target 1a9u \\
        --output outputs/mdd_fes/1a9u

Batch over all targets with trajectories:

    python scripts/estimate_mdd_fes.py --all-with-trajectories \\
        --output outputs/mdd_fes
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from tps_cofolding.data.mdd_catalog import build_catalog
from tps_cofolding.evaluation.mdd_fes import (
    MDD_DEFAULT_GPR_STD_MASK_KBT,
    MDD_DEFAULT_GPR_SUPPORT_CLOSE_ITERATIONS,
    MDD_DEFAULT_KDE_2D_BW_SCALE,
    MDD_DEFAULT_N_BINS,
    MDD_DEFAULT_STRIDE,
    _KBT_300K_KJ_MOL,
    estimate_target_fes,
    find_target,
)
from tps_cofolding.evaluation.fes_smoothing import FesMethod


def _parse_methods(raw: str) -> tuple[FesMethod, ...]:
    methods = tuple(part.strip() for part in raw.split(",") if part.strip())
    valid: set[FesMethod] = {"histogram", "kde", "gpr"}
    unknown = [method for method in methods if method not in valid]
    if unknown:
        raise argparse.ArgumentTypeError(f"unknown methods: {', '.join(unknown)}")
    if not methods:
        raise argparse.ArgumentTypeError("methods must be non-empty")
    return methods  # type: ignore[return-value]


def _parse_bw_method(raw: str) -> str | float:
    if raw in {"scott", "silverman"}:
        return raw
    try:
        return float(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"bw-method must be scott, silverman, or a float; got {raw!r}"
        ) from exc


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--target", help="MDD catalog target name")
    group.add_argument(
        "--all-with-trajectories",
        action="store_true",
        help="Run every catalog target that has at least one trajectory file",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output directory (per-target subdirs created for batch mode)",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=MDD_DEFAULT_STRIDE,
        help=f"Frame stride when loading trajectories (default: {MDD_DEFAULT_STRIDE})",
    )
    parser.add_argument(
        "--max-frames-per-traj",
        type=int,
        default=None,
        help="Optional cap on frames loaded per trajectory (after stride)",
    )
    parser.add_argument(
        "--bins",
        type=int,
        default=MDD_DEFAULT_N_BINS,
        help=f"Histogram bins per CV axis (default: {MDD_DEFAULT_N_BINS})",
    )
    parser.add_argument(
        "--kbt",
        type=float,
        default=_KBT_300K_KJ_MOL,
        help="Thermal energy kBT in kJ/mol (default: 300 K)",
    )
    parser.add_argument("--cv-x", choices=("rg", "ligand_rmsd", "ligand_contacts"), default="ligand_rmsd")
    parser.add_argument("--cv-y", choices=("rg", "ligand_rmsd", "ligand_contacts"), default="ligand_contacts")
    parser.add_argument(
        "--cv-reference",
        choices=("boltz_x1", "mdtraj"),
        default="boltz_x1",
        help="CV reference frame: boltz_x1 (Boltz X1*, default) or mdtraj (frame 0)",
    )
    parser.add_argument(
        "--methods",
        type=_parse_methods,
        default=_parse_methods("histogram,kde,gpr"),
        help="Comma-separated FES methods (default: histogram,kde,gpr)",
    )
    parser.add_argument(
        "--bw-method",
        default="scott",
        help="KDE bandwidth selector: scott, silverman, or a float",
    )
    parser.add_argument(
        "--kde-2d-bw-scale",
        type=float,
        default=MDD_DEFAULT_KDE_2D_BW_SCALE,
        help=(
            "Scale factor for 2-D KDE bandwidth relative to 1-D Scott/Silverman "
            f"(default: {MDD_DEFAULT_KDE_2D_BW_SCALE})"
        ),
    )
    parser.add_argument(
        "--kde-density-floor",
        type=float,
        default=1e-3,
        help="Mask 2-D KDE where density < floor * max density (default: 1e-3)",
    )
    parser.add_argument(
        "--gpr-std-mask-kbt",
        type=float,
        default=MDD_DEFAULT_GPR_STD_MASK_KBT,
        help=f"Mask GPR where posterior std exceeds this many kBT (default: {MDD_DEFAULT_GPR_STD_MASK_KBT})",
    )
    parser.add_argument(
        "--gpr-support-close-iterations",
        type=int,
        default=MDD_DEFAULT_GPR_SUPPORT_CLOSE_ITERATIONS,
        help=(
            "GPR support mask: distance margin in bin spacings from occupied "
            f"histogram cells (default: {MDD_DEFAULT_GPR_SUPPORT_CLOSE_ITERATIONS})"
        ),
    )
    parser.add_argument("--repo-root", type=Path, default=_repo_root())
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    repo_root = args.repo_root

    if args.target:
        targets = [find_target(args.target, repo_root=repo_root)]
        output_dirs = [args.output]
    else:
        targets = [t for t in build_catalog(repo_root=repo_root) if t.trajectories]
        output_dirs = [args.output / t.name for t in targets]

    if not targets:
        raise SystemExit("No targets with trajectories found (download Zenodo data first).")

    for target, out_dir in zip(targets, output_dirs):
        if not target.trajectories:
            print(f"Skipping {target.name!r}: no trajectories on disk.")
            continue
        print(
            f"Estimating FES for {target.name} "
            f"({len(target.trajectories)} trajectory file(s)) -> {out_dir}"
        )
        result = estimate_target_fes(
            target,
            repo_root=repo_root,
            output_dir=out_dir,
            stride=args.stride,
            max_frames_per_traj=args.max_frames_per_traj,
            n_bins=args.bins,
            kbt=args.kbt,
            cv_x=args.cv_x,
            cv_y=args.cv_y,
            cv_reference=args.cv_reference,  # type: ignore[arg-type]
            methods=args.methods,
            bw_method=_parse_bw_method(args.bw_method),
            kde_2d_bw_scale=args.kde_2d_bw_scale,
            kde_density_floor=args.kde_density_floor,
            gpr_std_mask_kbt=args.gpr_std_mask_kbt,
            gpr_support_close_iterations=args.gpr_support_close_iterations,
        )
        print(
            f"  frames={result.n_frames}  "
            f"min(F/kBT)={float(result.fes_2d[np.isfinite(result.fes_2d)].min()) / result.kbt:.3f}"
        )


if __name__ == "__main__":
    main()
