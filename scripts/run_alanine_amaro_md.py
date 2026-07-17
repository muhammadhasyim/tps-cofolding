#!/usr/bin/env python3
"""Brute-force AMARO Langevin MD for capped alanine dipeptide Ramachandran sampling.

Uses torchmd-net (AMARO checkpoint) for energies/forces and ASE Langevin integration.
Default production run: 200,000 saved frames spaced 50 fs apart (10 ns total).

Examples:
  # Smoke (100 frames, ~5 ps)
  pixi run python scripts/run_alanine_amaro_md.py --smoke

  # Full production on GPU 0
  pixi run python scripts/run_alanine_amaro_md.py --device cuda:0

  # Custom output directory
  pixi run python scripts/run_alanine_amaro_md.py \\
    --output outputs/amaro_md/alanine_200k_50fs \\
    --n-frames 200000 --frame-stride-fs 50
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from tps_cofolding.paths import repo_root, resolve_repo_path
from tps_cofolding.physics.amaro_md import (
    AmaroMdConfig,
    load_alanine_dipeptide_noh,
    run_amaro_langevin_md,
)
from tps_cofolding.utils.runtime_env import configure_runtime_defaults

DEFAULT_PDB = repo_root() / "data/external/alanine_dipeptide.pdb"
DEFAULT_OUTPUT = repo_root() / "outputs/amaro_md/alanine_200k_50fs_cuda0"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pdb",
        type=Path,
        default=DEFAULT_PDB,
        help="All-atom capped ACE-ALA-NME PDB (hydrogens stripped for AMARO)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Run output directory",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--temperature-k", type=float, default=300.0)
    parser.add_argument("--friction", type=float, default=0.01)
    parser.add_argument("--dt-fs", type=float, default=1.0, help="Integrator timestep (fs)")
    parser.add_argument(
        "--frame-stride-fs",
        type=float,
        default=50.0,
        help="Time between saved frames (fs)",
    )
    parser.add_argument("--n-frames", type=int, default=200_000)
    parser.add_argument("--equilibration-steps", type=int, default=5_000)
    parser.add_argument("--seed", type=int, default=20260716)
    parser.add_argument(
        "--checkpoint-every-frames",
        type=int,
        default=500,
        help="Log progress every N saved frames (default: 500)",
    )
    parser.add_argument("--amaro-checkpoint", type=Path, default=None)
    parser.add_argument(
        "--amaro-cache-dir",
        type=Path,
        default=repo_root() / ".cache/amaro",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Short run: 100 frames, 1k equilibration steps",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    configure_runtime_defaults()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    pdb_path = resolve_repo_path(args.pdb)
    if not pdb_path.is_file():
        raise FileNotFoundError(f"missing PDB: {pdb_path}")

    n_frames = 100 if args.smoke else int(args.n_frames)
    equil_steps = 1_000 if args.smoke else int(args.equilibration_steps)
    output = resolve_repo_path(args.output)
    if args.smoke and not output.name.endswith("_smoke"):
        output = output.parent / f"{output.name}_smoke"

    bundle = load_alanine_dipeptide_noh(pdb_path)
    logging.info(
        "Loaded %d heavy atoms from %s",
        len(bundle.atoms),
        pdb_path,
    )

    config = AmaroMdConfig(
        temperature_k=float(args.temperature_k),
        friction=float(args.friction),
        dt_fs=float(args.dt_fs),
        frame_stride_fs=float(args.frame_stride_fs),
        n_frames=n_frames,
        seed=int(args.seed),
        equilibration_steps=equil_steps,
        checkpoint_every_frames=int(args.checkpoint_every_frames),
        device=str(args.device),
        amaro_checkpoint=args.amaro_checkpoint,
        amaro_cache_dir=resolve_repo_path(args.amaro_cache_dir),
    )
    meta = run_amaro_langevin_md(bundle, output, config=config)
    print(json_dumps(meta))
    return 0


def json_dumps(obj: object) -> str:
    import json

    return json.dumps(obj, indent=2, sort_keys=True)


if __name__ == "__main__":
    raise SystemExit(main())
