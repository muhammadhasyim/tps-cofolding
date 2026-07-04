#!/usr/bin/env python3
"""Estimate TorchMD reference FES for chignolin Hill CVs (Asp3N–Gly7O × Asp3N–Thr8O).

Examples
--------
    export PYTHONPATH=src
    tps-cofolding prep torchmd --target chignolin --components reference_md
    python scripts/estimate_chignolin_hill_fes.py --target chignolin \\
        --output outputs/torchmd_fes/chignolin
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from tps_cofolding.data.torchmd_catalog import find_target
from tps_cofolding.evaluation.chignolin_hill_cvs import (
    CV_X,
    CV_Y,
    collect_chignolin_hill_cvs_from_trajectories,
)
from tps_cofolding.evaluation.fes_smoothing import FesMethod, compute_multimethod_fes
from tps_cofolding.evaluation.gb99dms_fes import (
    TargetFesResult,
    _KBT_300K_KJ_MOL,
    save_fes_artifacts,
)
from tps_cofolding.paths import repo_root


def _parse_methods(raw: str) -> tuple[FesMethod, ...]:
    methods = tuple(part.strip() for part in raw.split(",") if part.strip())
    valid: set[FesMethod] = {"histogram", "kde", "gpr"}
    unknown = [method for method in methods if method not in valid]
    if unknown:
        raise argparse.ArgumentTypeError(f"unknown methods: {', '.join(unknown)}")
    if not methods:
        raise argparse.ArgumentTypeError("methods must be non-empty")
    return methods  # type: ignore[return-value]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", default="chignolin", help="TorchMD catalog target")
    parser.add_argument("--output", type=Path, required=True, help="Output directory")
    parser.add_argument("--stride", type=int, default=10, help="Frame stride per trajectory")
    parser.add_argument(
        "--max-frames-per-traj",
        type=int,
        default=None,
        help="Optional cap on frames loaded per trajectory (after stride)",
    )
    parser.add_argument(
        "--max-trajectories",
        type=int,
        default=100,
        help="Cap trajectories pooled into reference FES (default: 100)",
    )
    parser.add_argument("--bins", type=int, default=80, help="Histogram bins per CV axis")
    parser.add_argument("--grid-min", type=float, default=0.0, help="Fixed CV grid minimum (Å)")
    parser.add_argument("--grid-max", type=float, default=20.0, help="Fixed CV grid maximum (Å)")
    parser.add_argument(
        "--kbt",
        type=float,
        default=_KBT_300K_KJ_MOL,
        help="Thermal energy kBT in kJ/mol (default: 300 K)",
    )
    parser.add_argument(
        "--methods",
        type=_parse_methods,
        default=_parse_methods("histogram,kde,gpr"),
        help="Comma-separated FES methods (default: histogram,kde,gpr)",
    )
    parser.add_argument("--repo-root", type=Path, default=None)
    return parser.parse_args()


def _ensure_trajectories_extracted(target_name: str, *, repo_root: Path) -> None:
    """Extract ``{name}_trajectories.tar.gz`` if catalog scan would find no DCD/XTC."""
    from tps_cofolding.data.torchmd_catalog import build_catalog

    catalog = build_catalog(repo_root=repo_root)
    target = next((t for t in catalog if t.name == target_name), None)
    if target is None:
        raise ValueError(f"unknown TorchMD target: {target_name!r}")
    if target.trajectories:
        return

    traj_root = repo_root / "data" / "torchmd_protein_thermodynamics" / "reference_trajectories"
    archive = traj_root / f"{target_name}_trajectories.tar.gz"
    if not archive.is_file():
        raise ValueError(
            f"target {target_name!r} has no trajectories and no archive at {archive}",
        )
    import tarfile

    with tarfile.open(archive, "r:gz") as tar:
        tar.extractall(path=traj_root)


def estimate_chignolin_hill_fes(
    target_name: str,
    *,
    repo_root: Path | str | None = None,
    output_dir: Path | str | None = None,
    stride: int = 10,
    max_frames_per_traj: int | None = None,
    max_trajectories: int | None = 100,
    n_bins: int = 80,
    grid_min: float = 0.0,
    grid_max: float = 20.0,
    kbt: float = _KBT_300K_KJ_MOL,
    methods: tuple[FesMethod, ...] | list[FesMethod] = ("histogram", "kde", "gpr"),
) -> TargetFesResult:
    """Estimate reference Hill-CV FES from TorchMD trajectories."""
    root = Path(repo_root) if repo_root is not None else repo_root()
    _ensure_trajectories_extracted(target_name, repo_root=root)
    target = find_target(target_name, repo_root=root)
    if not target.trajectories:
        raise ValueError(
            f"target {target_name!r} has no trajectories; run "
            f"'tps-cofolding prep torchmd --target {target_name} --components reference_md'",
        )

    traj_refs = list(target.trajectories)
    if max_trajectories is not None:
        traj_refs = [
            ref for ref in traj_refs if not Path(ref.path).name.startswith(".")
        ][: int(max_trajectories)]

    x_vals, y_vals, n_traj = collect_chignolin_hill_cvs_from_trajectories(
        traj_refs,
        repo_root=root,
        stride=stride,
        max_frames_per_traj=max_frames_per_traj,
    )
    bundle = compute_multimethod_fes(
        x_vals,
        y_vals,
        None,
        n_bins=n_bins,
        kbt=kbt,
        methods=methods,
        x_min=float(grid_min),
        x_max=float(grid_max),
        y_min=float(grid_min),
        y_max=float(grid_max),
        gpr_std_mask_kbt=5.0,
        gpr_support_close_iterations=3,
    )
    result = TargetFesResult(
        target_name=target.name,
        cv_x=CV_X,  # type: ignore[arg-type]
        cv_y=CV_Y,  # type: ignore[arg-type]
        x_centres=bundle.x_centres,
        y_centres=bundle.y_centres,
        fes_2d=bundle.fes_2d,
        fes_x=bundle.fes_x,
        fes_y=bundle.fes_y,
        kbt=kbt,
        n_frames=int(x_vals.size),
        fes_2d_kde=bundle.fes_2d_kde,
        fes_x_kde=bundle.fes_x_kde,
        fes_y_kde=bundle.fes_y_kde,
        fes_2d_gpr=bundle.fes_2d_gpr,
        fes_x_gpr=bundle.fes_x_gpr,
        fes_y_gpr=bundle.fes_y_gpr,
        fes_2d_gpr_std=bundle.fes_2d_gpr_std,
        fes_x_gpr_std=bundle.fes_x_gpr_std,
        fes_y_gpr_std=bundle.fes_y_gpr_std,
        methods=bundle.methods,
    )
    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        stem = f"fes_{CV_X}_{CV_Y}"
        save_fes_artifacts(
            result,
            out,
            bundle=bundle,
            artifact_stem=stem,
            plot_title_suffix=f" ({n_traj} trajectories)",
            gpr_std_mask_kbt=5.0,
        )
        np.savez_compressed(
            out / f"{stem}_samples.npz",
            cv_x=x_vals,
            cv_y=y_vals,
            cv_x_name=CV_X,
            cv_y_name=CV_Y,
            n_trajectories=n_traj,
        )
    return result


def main() -> None:
    args = _parse_args()
    root = args.repo_root or repo_root()
    result = estimate_chignolin_hill_fes(
        args.target,
        repo_root=root,
        output_dir=args.output,
        stride=int(args.stride),
        max_frames_per_traj=args.max_frames_per_traj,
        max_trajectories=args.max_trajectories,
        n_bins=int(args.bins),
        grid_min=float(args.grid_min),
        grid_max=float(args.grid_max),
        kbt=float(args.kbt),
        methods=args.methods,
    )
    print(
        f"Wrote Hill-CV reference FES for {result.target_name}: "
        f"{result.n_frames} frames -> {args.output}",
    )


if __name__ == "__main__":
    main()
