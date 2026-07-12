#!/usr/bin/env python3
"""Run PLUMED OPES WALKERS_MPI parity under MPI (``mpirun -n 2``)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from tps_cofolding.physics.bias.plumed_mpi_walkers import run_walkers_mpi_parity  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=Path("outputs/plumed_walkers_mpi_parity"),
    )
    args = parser.parse_args(argv)

    result = run_walkers_mpi_parity(args.output)
    try:
        from mpi4py import MPI  # noqa: PLC0415

        if int(MPI.COMM_WORLD.Get_rank()) == 0:
            print(json.dumps(result, indent=2))
    except ImportError:
        print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
