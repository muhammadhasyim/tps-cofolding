"""tps_cofolding.plumed: PLUMED as a Potential (openmmplumed analogue)."""

from __future__ import annotations

from pathlib import Path

from tps_cofolding.api.potential import Potential
from tps_cofolding.physics.bias.plumed_script import PlumedScriptBias

__all__ = ["PlumedPotential"]


class PlumedPotential(Potential):
    role = "bias"

    def __init__(
        self,
        script: str,
        *,
        cvs: tuple[str, ...] | None = None,
        kbt: float | None = None,
        work_dir: str | Path | None = None,
        opes_module_path: str | Path | None = None,
        mpi_comm: object | None = None,
    ) -> None:
        self.script = script
        self.cvs = tuple(cvs) if cvs else None
        self.kbt = kbt
        self.work_dir = work_dir
        self.opes_module_path = opes_module_path
        self.mpi_comm = mpi_comm

    def getScript(self) -> str:
        return self.script

    def _build_bias(self, system: object, *, kbt: float) -> PlumedScriptBias:
        cvs = self.cvs or getattr(system, "cv_names", ())
        if not cvs:
            raise ValueError(
                "PlumedPotential requires CVs; call system.setCollectiveVariables(...)",
            )
        return PlumedScriptBias(
            cvs,
            script=self.script,
            kbt=self.kbt if self.kbt is not None else kbt,
            work_dir=self.work_dir,
            opes_module_path=self.opes_module_path,
            mpi_comm=self.mpi_comm,
        )
