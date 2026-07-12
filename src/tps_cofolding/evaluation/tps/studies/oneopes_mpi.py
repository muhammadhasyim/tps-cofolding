"""PLUMED WALKERS_MPI parity launcher (``mpirun -n 2`` required)."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

logger = logging.getLogger(__name__)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run PLUMED OPES WALKERS_MPI parity (not independent replica copies).",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=Path("outputs/oneopes_mpi"),
        help="Shared work directory for MPI walkers (all ranks write here).",
    )
    parser.add_argument(
        "--mode",
        choices=("walkers", "study"),
        default="walkers",
        help="walkers: WALKERS_MPI kernel parity; study: legacy per-rank study (deprecated).",
    )
    parser.add_argument("--yaml", type=Path, default=None, help="Campaign YAML (study mode only)")
    parser.add_argument("--n-rounds", type=int, default=2)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)

    try:
        from mpi4py import MPI  # noqa: PLC0415
    except ImportError:
        logger.error("mpi4py required; install with pixi/plumed extras")
        return 1

    comm = MPI.COMM_WORLD
    rank = int(comm.Get_rank())
    size = int(comm.Get_size())

    if args.mode == "walkers":
        from tps_cofolding.physics.bias.plumed_mpi_walkers import run_walkers_mpi_parity

        result = run_walkers_mpi_parity(args.output, expected_ranks=size)
        if rank == 0:
            payload = {"mode": "walkers", "mpi_size": size, **result}
            args.output.mkdir(parents=True, exist_ok=True)
            with (args.output / "oneopes_mpi_summary.json").open("w", encoding="utf-8") as fh:
                json.dump(payload, fh, indent=2)
            print(json.dumps(payload, indent=2))
        comm.Barrier()
        return 0

    if args.yaml is None:
        if rank == 0:
            print("study mode requires --yaml", file=sys.stderr)
        return 2

    from tps_cofolding.evaluation.tps.studies.oneopes import load_campaign_yaml, run_oneopes_study

    campaign = load_campaign_yaml(args.yaml)
    summary = run_oneopes_study(
        campaign,
        n_rounds=args.n_rounds,
        output_dir=args.output,
        device=args.device,
        yaml_path=args.yaml,
        mpi_comm=comm,
        walkers_mpi=True,
        rank=rank,
        world_size=size,
    )
    if rank == 0:
        payload = {"mode": "study", "mpi_size": size, **summary}
        args.output.mkdir(parents=True, exist_ok=True)
        with (args.output / "oneopes_mpi_summary.json").open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
        print(json.dumps(payload, indent=2))
    comm.Barrier()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
