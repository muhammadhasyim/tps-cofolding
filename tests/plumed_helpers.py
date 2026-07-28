"""Shared helpers for PLUMED integration tests."""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from tps_cofolding.physics.bias.plumed_md import default_opes_module_path, plumed_kernel_has_mpi

_OPES_SO = default_opes_module_path()


def plumed_available() -> bool:
    try:
        import plumed  # noqa: F401, PLC0415
    except ImportError:
        return False
    return True


def opes_available() -> bool:
    if not plumed_available() or not _OPES_SO.is_file():
        return False
    try:
        from tps_cofolding.physics.bias.plumed_md import PlumedMDSession

        session = PlumedMDSession(("cv",), kbt=2.5, n_atoms=0)
        session.load_module(_OPES_SO)
        session.finalize()
        return True
    except Exception:
        return False


def plumed_mpi_available() -> bool:
    """True when the active PLUMED kernel was compiled with MPI support."""
    if not plumed_available():
        return False
    try:
        from mpi4py import MPI  # noqa: PLC0415
    except ImportError:
        return False
    if not plumed_kernel_has_mpi():
        return False
    try:
        from tps_cofolding.physics.bias.plumed_md import PlumedMDSession

        session = PlumedMDSession(("cv",), kbt=2.5, n_atoms=0, mpi_comm=MPI.COMM_SELF)
        session.finalize()
        return True
    except Exception:
        return False


requires_plumed = pytest.mark.skipif(
    not plumed_available(),
    reason="plumed python package not installed",
)
requires_opes = pytest.mark.skipif(
    not opes_available(),
    reason=f"Opes.so not found at {_OPES_SO}",
)
requires_plumed_mpi = pytest.mark.skipif(
    not plumed_mpi_available(),
    reason="PLUMED kernel lacks MPI support (rebuild with --enable-mpi) or mpi4py missing",
)
pytestmark_plumed = pytest.mark.plumed


@dataclass
class SyncCounter:
    """Count ``Tensor.item()`` and ``Tensor.cpu()`` calls during a block."""

    item_calls: int = 0
    cpu_calls: int = 0

    def patch(self, monkeypatch) -> None:
        import torch

        orig_item = torch.Tensor.item
        orig_cpu = torch.Tensor.cpu
        counter = self

        def counted_item(tensor, *args, **kwargs):
            counter.item_calls += 1
            return orig_item(tensor, *args, **kwargs)

        def counted_cpu(tensor, *args, **kwargs):
            counter.cpu_calls += 1
            return orig_cpu(tensor, *args, **kwargs)

        monkeypatch.setattr(torch.Tensor, "item", counted_item)
        monkeypatch.setattr(torch.Tensor, "cpu", counted_cpu)


def harmonic_restraint_energy(cv: float, *, at: float, kappa: float) -> float:
    delta = float(cv) - float(at)
    return 0.5 * float(kappa) * delta * delta
