#!/usr/bin/env python3
"""Estimate trypsin-benzamidine reference FES (ligand_rmsd × ligand_contacts).

Requires Boltz prep under ``cache/boltz_prep/trypsin/`` and MD trajectories under
``data/external/trypsin/<target>/`` (XTC/DCD). Without trajectories the script
exits non-zero so batch drivers can ``--skip-missing``.

Examples
--------
    pixi run python scripts/estimate_trypsin_fes.py \\
        --target benzamidine --output outputs/trypsin_fes/benzamidine
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from tps_cofolding.data.mdd_catalog import MddTarget, TrajectoryRef
from tps_cofolding.evaluation.fes_smoothing import FesMethod
from tps_cofolding.evaluation.mdd_fes import (
    MDD_DEFAULT_GPR_STD_MASK_KBT,
    MDD_DEFAULT_KDE_2D_BW_SCALE,
    MDD_DEFAULT_N_BINS,
    MDD_DEFAULT_STRIDE,
    estimate_target_fes,
)
from tps_cofolding.paths import repo_root

logger = logging.getLogger(__name__)

EXTERNAL_TRAJ_ROOT = Path("data/external/trypsin")


def _parse_methods(raw: str) -> tuple[FesMethod, ...]:
    methods = tuple(part.strip() for part in raw.split(",") if part.strip())
    valid: set[FesMethod] = {"histogram", "kde", "gpr"}
    unknown = [method for method in methods if method not in valid]
    if unknown:
        raise argparse.ArgumentTypeError(f"unknown methods: {', '.join(unknown)}")
    if not methods:
        raise argparse.ArgumentTypeError("methods must be non-empty")
    return methods  # type: ignore[return-value]


def _discover_trajectories(target: str, root: Path) -> list[TrajectoryRef]:
    external = root / EXTERNAL_TRAJ_ROOT / target
    if not external.is_dir():
        return []
    refs: list[TrajectoryRef] = []
    for path in sorted(external.rglob("*")):
        if path.suffix.lower() not in {".xtc", ".dcd", ".trr"}:
            continue
        rel = path.relative_to(root) if path.is_relative_to(root) else path
        refs.append(TrajectoryRef(kind=path.suffix.lstrip("."), path=str(rel)))
    return refs


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", default="benzamidine", help="Trypsin ligand target name")
    parser.add_argument("--output", type=Path, required=True, help="Output directory")
    parser.add_argument(
        "--methods",
        type=_parse_methods,
        default=_parse_methods("histogram,kde,gpr"),
    )
    parser.add_argument("--cv-reference", choices=("boltz_x1", "mdtraj"), default="boltz_x1")
    parser.add_argument("--stride", type=int, default=MDD_DEFAULT_STRIDE)
    parser.add_argument("--bins", type=int, default=MDD_DEFAULT_N_BINS)
    parser.add_argument("--repo-root", type=Path, default=None)
    return parser.parse_args()


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = _parse_args()
    root = args.repo_root or repo_root()
    target_name = args.target.strip().lower()
    trajectories = _discover_trajectories(target_name, root)
    if not trajectories:
        logger.error(
            "No trypsin MD trajectories under %s; add XTC/DCD files to run reference FES.",
            root / EXTERNAL_TRAJ_ROOT / target_name,
        )
        return 1

    target = MddTarget(
        name=target_name,
        complex_dir=str(EXTERNAL_TRAJ_ROOT / target_name),
        gro_path="",
        pdb_path="",
        n_chains=2,
        n_res=0,
        n_ligands=1,
        chain_sequences={"A": ""},
        ligands=[],
        trajectories=trajectories,
    )
    result = estimate_target_fes(
        target,
        repo_root=root,
        output_dir=args.output,
        stride=args.stride,
        n_bins=args.bins,
        methods=args.methods,
        cv_reference=args.cv_reference,
        boltz_prep_dir="cache/boltz_prep/trypsin",
        native_cache_dir="cache/bm_targets/trypsin",
        structures_dir="cache/bm_targets/trypsin_structures",
        kde_2d_bw_scale=MDD_DEFAULT_KDE_2D_BW_SCALE,
        gpr_std_mask_kbt=MDD_DEFAULT_GPR_STD_MASK_KBT,
    )
    logger.info(
        "Wrote trypsin reference FES -> %s (%d frames)",
        args.output,
        result.n_frames,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
