#!/usr/bin/env python3
"""Pre-compute GB99dms reference Rg/RMSD CV distributions for ASBS Wasserstein eval.

Loads Zenodo implicit-solvent trajectories via the GB99dms catalog, pools Cα
collective variables (same definitions as ``gb99dms_fes``), and writes per-target
``.npz`` caches consumed by ASBS sampler evaluation.

Example::

    export PYTHONPATH=src/python
    python scripts/precompute_gb99dms_ref_cvs.py \\
        --targets drkn,bpti,ubiquitin \\
        --output cache/gb99dms_ref_cvs \\
        --stride 10
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from tps_cofolding.evaluation.gb99dms_fes import collect_target_cvs, find_target


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--targets",
        type=str,
        default="drkn,bpti,ubiquitin",
        help="Comma-separated GB99dms catalog target names",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("cache/gb99dms_ref_cvs"),
        help="Directory for per-target {name}_ref_cvs.npz files",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=10,
        help="Frame stride when loading trajectories",
    )
    parser.add_argument(
        "--max-frames-per-traj",
        type=int,
        default=None,
        help="Optional cap on frames per trajectory (debug / smoke)",
    )
    return parser.parse_args()


def save_target_ref_cvs(
    target_name: str,
    samples,
    output_dir: Path,
) -> Path:
    """Write ``{target}_ref_cvs.npz`` with pooled Rg/RMSD arrays (nm)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"{target_name}_ref_cvs.npz"
    np.savez_compressed(
        out_path,
        rg=np.asarray(samples.rg, dtype=np.float64),
        rmsd=np.asarray(samples.rmsd, dtype=np.float64),
        n_frames=int(samples.n_frames),
        n_trajectories=int(samples.n_trajectories),
        target_name=target_name,
        units="nm",
    )
    return out_path


def main() -> None:
    args = _parse_args()
    repo_root = _repo_root()
    target_names = [part.strip() for part in args.targets.split(",") if part.strip()]
    if not target_names:
        raise SystemExit("no targets specified")

    for name in target_names:
        target = find_target(name, repo_root=repo_root)
        if not target.trajectories:
            raise RuntimeError(f"target {name!r} has no trajectories in catalog")

        samples = collect_target_cvs(
            target,
            repo_root=repo_root,
            stride=int(args.stride),
            max_frames_per_traj=args.max_frames_per_traj,
        )
        out_path = save_target_ref_cvs(name, samples, args.output)
        print(
            f"{name}: n_frames={samples.n_frames} "
            f"n_traj={samples.n_trajectories} -> {out_path}"
        )


if __name__ == "__main__":
    main()
