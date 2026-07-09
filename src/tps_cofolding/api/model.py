"""Model: choose a cofolding backend (like picking a force field)."""

from __future__ import annotations

from pathlib import Path

import torch

from tps_cofolding.api.system import System
from tps_cofolding.api.topology import Topology
from tps_cofolding.backends.factory import build_tps_kernel_from_session, capability_for_session
from tps_cofolding.evaluation.tps.backend_setup import resolve_cli_backend

__all__ = ["Model"]


class Model:
    def __init__(self, name: str = "boltz-2") -> None:
        self.name = name
        self.backend = resolve_cli_backend(backend=name.replace("-", ""))

    def createSystem(
        self,
        topology: Topology,
        *,
        device: str = "cpu",
        n_sde_steps: int | None = None,
        work_dir: str | Path = "outputs/api",
    ) -> System:
        from tps_cofolding.core.inference.boltz_eval_session import build_boltz_eval_session

        out_dir = Path(work_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        session = build_boltz_eval_session(
            topology.boltz_yaml,
            out_dir=out_dir,
            device=torch.device(device),
        )
        kernel = build_tps_kernel_from_session(session, self.backend, n_sde_steps=n_sde_steps)
        capability = capability_for_session(session, self.backend)
        all_atom = getattr(getattr(session, "bundle", None), "all_atom_topology", None)
        system = System(
            kernel=kernel,
            capability=capability,
            device=device,
            all_atom_topology=all_atom,
        )
        system._session = session
        return system
