"""Live PLUMED WALKERS_MPI parity (spawns ``mpirun -n 2`` when available)."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tests.plumed_helpers import opes_available, pytestmark_plumed, requires_opes, requires_plumed_mpi

pytestmark = [pytestmark_plumed, requires_opes]


def _mpi4py_available() -> bool:
    try:
        import mpi4py  # noqa: F401, PLC0415

        return True
    except ImportError:
        return False


def _mpi_launch_cmd(n: int, script: str, *args: str) -> list[str]:
    """Launch with mpirun from the active pixi env (conda OpenMPI, single-node)."""
    mpirun = shutil.which("mpirun")
    if not mpirun:
        pytest.skip("mpirun not on PATH (use pixi run -e mpi)")
    return [mpirun, "-n", str(n), "--oversubscribe", sys.executable, script, *args]


@pytest.mark.skipif(
    shutil.which("mpirun") is None,
    reason="no MPI launcher (mpirun); use pixi run -e mpi",
)
@pytest.mark.skipif(not _mpi4py_available(), reason="mpi4py not installed")
@pytest.mark.skipif(not opes_available(), reason="Opes.so not available")
@requires_plumed_mpi
def test_walkers_mpi_shared_kernel_count(tmp_path: Path) -> None:
    """Two MPI ranks with WALKERS_MPI must agree on kernel count after CV stream."""
    repo = Path(__file__).resolve().parents[1]
    out = tmp_path / "mpi_parity"
    script = str(repo / "scripts/run_plumed_walkers_mpi_parity.py")
    cmd = _mpi_launch_cmd(2, script, "--output", str(out))
    proc = subprocess.run(
        cmd,
        cwd=str(repo),
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    summary = out / "walkers_mpi_parity.json"
    assert summary.is_file(), proc.stdout
    import json

    data = json.loads(summary.read_text(encoding="utf-8"))
    assert data["n_kernels"] >= 1
    assert len(set(data["n_kernels_all"])) == 1


def test_set_mpi_comm_after_init_raises() -> None:
    pytest.importorskip("plumed")
    try:
        from mpi4py import MPI  # noqa: PLC0415
    except ImportError:
        pytest.skip("mpi4py not installed")

    from tps_cofolding.physics.bias.plumed_md import PlumedMDSession

    session = PlumedMDSession(("cv",), kbt=2.5, n_atoms=0)
    with pytest.raises(RuntimeError, match="constructor"):
        session.set_mpi_comm(MPI.COMM_WORLD)
    session.finalize()
