"""Amber+GB / GB99dms classical force-field energy for explicit-hydrogen backends."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Literal

import torch

from tps_cofolding.physics.torchmd_amber.forcefield import TorchAmberGBForceField
from tps_cofolding.physics.torchmd_amber.gb99dms_forcefield import TorchGB99dmsForceField
from tps_cofolding.physics.torchmd_amber.gb99dms_params import TorchGB99dmsParams
from tps_cofolding.physics.torchmd_amber.params import TorchAmberGBParams

EV_TO_KJ_PER_MOL = 96.4853414946

BackendKind = Literal["amber_gb", "gb99dms"]

__all__ = [
    "EV_TO_KJ_PER_MOL",
    "AmberGBEnergyFunction",
    "build_amber_gb_energy_fn",
]


class AmberGBEnergyFunction:
    """Wrap baked torch Amber/GB99dms parameters as ``energy_fn(terminal) -> (B,)`` kJ/mol."""

    def __init__(
        self,
        forcefield: TorchAmberGBForceField | TorchGB99dmsForceField,
        *,
        device: torch.device | str,
    ) -> None:
        self._ff = forcefield.to(torch.device(device))
        self.device = torch.device(device)

    def __call__(self, coords_ang: torch.Tensor) -> torch.Tensor:
        if coords_ang.ndim == 2:
            coords_ang = coords_ang.unsqueeze(0)
        x = coords_ang.to(device=self.device, dtype=self._ff.dtype)
        ev = self._ff.total_energy(x)
        return ev.to(dtype=torch.float64) * EV_TO_KJ_PER_MOL


def build_amber_gb_energy_fn(
    artifact_path: Path | str,
    *,
    backend: BackendKind = "amber_gb",
    device: torch.device | str = "cpu",
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Load a baked ``.pt`` artifact and return a terminal energy scorer."""
    path = Path(artifact_path)
    if backend == "gb99dms":
        params = TorchGB99dmsParams.load(path)
        ff: TorchAmberGBForceField | TorchGB99dmsForceField = TorchGB99dmsForceField(params)
    else:
        params = TorchAmberGBParams.load(path)
        ff = TorchAmberGBForceField(params)
    scorer = AmberGBEnergyFunction(ff, device=device)
    return scorer
