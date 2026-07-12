"""System: holds the cofolding kernel, its capability, CVs, and Potentials."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from tps_cofolding.backends.base import CofoldBackendCapability
from tps_cofolding.evaluation.tps.kernel import TPSForwardKernel
from tps_cofolding.physics.bias.cv_registry import make_gpu_cv_fn_from_specs

__all__ = ["System"]


class System:
    def __init__(
        self,
        *,
        kernel: TPSForwardKernel,
        capability: CofoldBackendCapability,
        device: str = "cpu",
        all_atom_topology: Any | None = None,
    ) -> None:
        self.kernel = kernel
        self.capability = capability
        self.device = str(device)
        self.all_atom_topology = all_atom_topology
        self.potentials: list[Any] = []
        self.cv_fn = None
        self.cv_names: tuple[str, ...] = ()
        self._session: Any | None = None

    def addPotential(self, potential: Any) -> int:
        self.potentials.append(potential)
        return len(self.potentials) - 1

    def setCollectiveVariables(
        self,
        specs: Sequence[str | dict[str, Any]],
        *,
        reference_coords: np.ndarray | None = None,
        ca_indices: np.ndarray | None = None,
        topo_npz: str | None = None,
        scale_distance_to_nm: bool = True,
    ) -> None:
        cv_fn, names, _ = make_gpu_cv_fn_from_specs(
            list(specs),
            reference_coords=np.asarray(reference_coords) if reference_coords is not None else None,
            ca_indices=np.asarray(ca_indices) if ca_indices is not None else None,
            topo_npz=topo_npz,
            scale_distance_to_nm=scale_distance_to_nm,
        )
        self.cv_fn = cv_fn
        self.cv_names = tuple(names)

    def _compose(self, *, kbt: float) -> tuple[Any | None, Any | None, Any | None]:
        from tps_cofolding.physics.bias.walls import CompositeBias, build_wall_biases

        sampling = [p for p in self.potentials if getattr(p, "role", None) == "bias"]
        walls = [p.spec for p in self.potentials if getattr(p, "role", None) == "wall"]
        energies = [p for p in self.potentials if getattr(p, "role", None) == "energy"]
        if len(sampling) > 1:
            raise ValueError("v1 supports at most one sampling bias potential")
        if len(energies) > 1:
            raise ValueError("v1 supports at most one energy potential")
        main = sampling[0]._build_bias(self, kbt=kbt) if sampling else None
        if walls:
            if main is None:
                raise ValueError("WallPotential requires a sampling bias potential in v1")
            names = self.cv_names
            main = CompositeBias(
                main,
                build_wall_biases(tuple(walls), names, kbt=kbt),
                cv_names=names,
                main_ndim=len(self.cv_names),
            )
        energy_fn = energies[0]._build_energy(self, kbt=kbt) if energies else None
        return main, self.cv_fn, energy_fn
