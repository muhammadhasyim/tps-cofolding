#!/usr/bin/env python3
"""Estimate alanine dipeptide Ramachandran FES from Boltz TPS+OPES kernels."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

from tps_cofolding.evaluation.alanine_dipeptide_cvs import ALANINE_CV_NAMES
from tps_cofolding.paths import repo_root

logger = logging.getLogger(__name__)


def _load_native_pdb_angstrom(pdb_path: Path) -> np.ndarray:
    coords: list[list[float]] = []
    with pdb_path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.startswith("ATOM"):
                continue
            coords.append(
                [float(line[30:38]), float(line[38:46]), float(line[46:54])],
            )
    if not coords:
        raise ValueError(f"No ATOM records in {pdb_path}")
    return np.asarray(coords, dtype=np.float64)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--yaml", type=Path, required=True)
    parser.add_argument("--output", "-o", type=Path, required=True)
    parser.add_argument("--n-mc-steps", type=int, default=200)
    parser.add_argument("--n-walkers", type=int, default=1)
    parser.add_argument(
        "--native-pdb",
        type=Path,
        default=repo_root()
        / "third_party/plumed_studies/oneopes/Alanine/OneOPES/0/input.ala2.pdb",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)

    native = _load_native_pdb_angstrom(args.native_pdb)
    logger.info(
        "Alanine Ramachandran eval stub: native %d atoms, CVs=%s, out=%s",
        native.shape[0],
        ALANINE_CV_NAMES,
        args.output,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
