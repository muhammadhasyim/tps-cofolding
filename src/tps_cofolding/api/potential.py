"""Potentials contributing to the Metropolis acceptance (bias or energy)."""

from __future__ import annotations

from typing import Any, ClassVar

from tps_cofolding.physics.bias.factory import build_bias
from tps_cofolding.physics.bias.walls import WallSpec

__all__ = [
    "Potential",
    "TorchOPESPotential",
    "WallPotential",
    "AmberGBPotential",
    "AMAROPotential",
]


class Potential:
    role: ClassVar[str] = "bias"  # "bias" | "energy" | "wall"


class TorchOPESPotential(Potential):
    role = "bias"

    def __init__(
        self,
        *,
        cvs: tuple[str, ...] | None = None,
        barrier: float = 5.0,
        biasfactor: float | None = None,
        pace: int = 1,
        sigma: Any = None,
        explore: bool = False,
        kbt: float | None = None,
        **params: Any,
    ) -> None:
        self.cvs = tuple(cvs) if cvs else None
        self.pace = int(pace)
        self.explore = bool(explore)
        self.kbt = kbt
        self._params: dict[str, Any] = {"barrier": barrier, **params}
        if biasfactor is not None:
            self._params["biasfactor"] = biasfactor
        if sigma is not None:
            self._params["sigma"] = sigma

    def _build_bias(self, system: Any, *, kbt: float) -> Any:
        cvs = self.cvs or system.cv_names
        if not cvs:
            raise ValueError(
                "TorchOPESPotential requires CVs; call system.setCollectiveVariables(...)",
            )
        return build_bias(
            cvs,
            engine="torch",
            method="opes_explore" if self.explore else "opes_metad",
            kbt=self.kbt if self.kbt is not None else kbt,
            pace=self.pace,
            params=self._params,
            device=system.device,
        )


class WallPotential(Potential):
    role = "wall"

    def __init__(
        self,
        *,
        cv: str,
        at: float,
        kappa: float,
        kind: str = "upper",
    ) -> None:
        self.spec = WallSpec(cv=cv, at=float(at), kappa=float(kappa), kind=kind)


class AmberGBPotential(Potential):
    role = "energy"

    def __init__(
        self,
        *,
        artifact_path: str | Any,
        backend: str = "gb99dms",
    ) -> None:
        self.artifact_path = artifact_path
        self.backend = backend

    def _build_energy(self, system: Any, *, kbt: float) -> Any:
        from tps_cofolding.physics.forcefield import build_energy_fn

        return build_energy_fn(
            system.capability,
            energy_backend=self.backend,
            artifact_path=self.artifact_path,
            device=system.device,
        )


class AMAROPotential(Potential):
    role = "energy"

    def __init__(
        self,
        *,
        checkpoint: str | Any | None = None,
        bead_assignment: Any | None = None,
    ) -> None:
        self.checkpoint = checkpoint
        self.bead_assignment = bead_assignment

    def _build_energy(self, system: Any, *, kbt: float) -> Any:
        from tps_cofolding.evaluation.tps.backend_setup import build_boltzmann_energy_fn

        energy_fn, _ = build_boltzmann_energy_fn(
            system.capability,
            energy_backend="amaro",
            amaro_checkpoint=self.checkpoint,
            amaro_bead_assignment=self.bead_assignment,
            all_atom_topology=system.all_atom_topology,
            device=system.device,
        )
        return energy_fn
