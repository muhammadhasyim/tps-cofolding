"""PLUMED OPES WALKERS_MPI parity driver (requires ``mpirun -n 2+``)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

_CV_STREAM = (0.12, 0.18, 0.18, 0.22, 0.22, 0.15, 0.28, 0.31, 0.31, 0.25)


from tps_cofolding.physics.bias.plumed_md import plumed_kernel_has_mpi


def run_walkers_mpi_parity(
    work_dir: Path,
    *,
    kbt: float = 2.4943398,
    expected_ranks: int = 2,
) -> dict[str, Any]:
    """Drive one shared OPES bias with ``WALKERS_MPI`` across MPI ranks.

    Each rank commits a slightly offset CV stream on the same step counter.
    After the stream, all ranks must report the same ``n_kernels`` (shared bias).
    """
    try:
        from mpi4py import MPI  # noqa: PLC0415
    except ImportError as exc:
        raise RuntimeError("mpi4py required for WALKERS_MPI parity") from exc

    from tps_cofolding.physics.bias.plumed_bias import PlumedBias

    if not plumed_kernel_has_mpi():
        raise RuntimeError(
            "PLUMED kernel lacks MPI support; rebuild PLUMED with --enable-mpi "
            "to exercise WALKERS_MPI parity",
        )

    comm = MPI.COMM_WORLD
    rank = int(comm.Get_rank())
    size = int(comm.Get_size())
    if size != int(expected_ranks):
        raise ValueError(f"WALKERS_MPI parity requires {expected_ranks} ranks, got {size}")

    work_dir.mkdir(parents=True, exist_ok=True)
    params = {
        "barrier": 5.0,
        "biasfactor": 10.0,
        "sigma": 0.1,
        "no_zed": True,
        "walkers_mpi": True,
    }
    with PlumedBias(
        ["cv"],
        kbt=kbt,
        method="opes_metad",
        params=params,
        pace=1,
        work_dir=work_dir,
        label="opes",
        mpi_comm=MPI.COMM_SELF,
        mpi_multisim_comm=comm,
    ) as bias:
        for step, cv_base in enumerate(_CV_STREAM, start=1):
            cv = float(cv_base) + 0.01 * float(rank)
            bias.update(cv, step)
        n_local = int(bias.n_kernels)

    n_all = comm.allgather(n_local)
    if len(set(n_all)) != 1:
        raise RuntimeError(f"WALKERS_MPI kernel counts differ across ranks: {n_all}")
    if n_local < 1:
        raise RuntimeError("WALKERS_MPI parity produced zero kernels")

    result = {"rank": rank, "size": size, "n_kernels": n_local, "n_kernels_all": n_all}
    if rank == 0:
        summary_path = work_dir / "walkers_mpi_parity.json"
        with summary_path.open("w", encoding="utf-8") as fh:
            json.dump(result, fh, indent=2)
    comm.Barrier()
    return result


__all__ = ["run_walkers_mpi_parity"]
