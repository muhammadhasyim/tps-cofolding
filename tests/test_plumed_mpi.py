"""PLUMED MPI constructor wiring."""

from __future__ import annotations

import pytest

from tests.plumed_helpers import requires_plumed_mpi


@requires_plumed_mpi
def test_mpi_comm_via_constructor() -> None:
    from mpi4py import MPI  # noqa: PLC0415

    from tps_cofolding.physics.bias.plumed_md import PlumedMDSession

    session = PlumedMDSession(("cv1",), kbt=2.5, n_atoms=0, mpi_comm=MPI.COMM_WORLD)
    session.finalize()
