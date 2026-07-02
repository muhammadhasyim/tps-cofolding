"""Physical energy functions for Boltzmann-sampling TPS acceptance."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Literal, Protocol, runtime_checkable

import torch

from tps_cofolding.backends.base import CofoldBackendCapability
from tps_cofolding.physics.forcefield.amber_gb import BackendKind, build_amber_gb_energy_fn
from tps_cofolding.physics.forcefield.amaro import build_amaro_energy_fn
from tps_cofolding.physics.forcefield.bead_types import AmaroBeadAssignment

EnergyBackendName = Literal["auto", "none", "amber_gb", "gb99dms", "amaro"]

__all__ = [
    "EnergyFunction",
    "EnergyBackendName",
    "build_energy_fn",
    "resolve_energy_backend",
]


@runtime_checkable
class EnergyFunction(Protocol):
    """Terminal-frame potential energy scorer (kJ/mol, shape ``(B,)``)."""

    def __call__(self, coords_ang: torch.Tensor) -> torch.Tensor:
        ...


def resolve_energy_backend(
    requested: EnergyBackendName,
    capability: CofoldBackendCapability,
) -> BackendKind | Literal["amaro"] | None:
    """Map CLI/config ``energy_backend`` + backend capability to concrete backend."""
    if requested == "none":
        return None
    if requested == "auto":
        if capability.has_explicit_hydrogens:
            return "gb99dms"
        return "amaro"
    if requested in {"amber_gb", "gb99dms"}:
        if not capability.has_explicit_hydrogens:
            raise ValueError(
                f"energy backend {requested!r} requires explicit hydrogens; "
                f"backend {capability.name!r} is heavy-atom-only"
            )
        return requested  # type: ignore[return-value]
    if requested == "amaro":
        return "amaro"
    raise ValueError(f"unknown energy backend: {requested!r}")


def build_energy_fn(
    capability: CofoldBackendCapability,
    *,
    energy_backend: EnergyBackendName = "auto",
    artifact_path: Path | str | None = None,
    amaro_checkpoint: Path | str | None = None,
    amaro_bead_assignment: AmaroBeadAssignment | None = None,
    device: torch.device | str = "cpu",
    cache_dir: Path | str | None = None,
) -> Callable[[torch.Tensor], torch.Tensor] | None:
    """Build ``energy_fn`` for TPS Boltzmann sampling, or ``None`` when disabled."""
    resolved = resolve_energy_backend(energy_backend, capability)
    if resolved is None:
        return None

    if resolved == "amaro":
        if amaro_bead_assignment is None:
            raise ValueError("amaro energy backend requires amaro_bead_assignment")
        return build_amaro_energy_fn(
            amaro_bead_assignment,
            checkpoint=amaro_checkpoint,
            device=device,
            cache_dir=cache_dir,
        )

    if artifact_path is None:
        raise ValueError(
            f"energy backend {resolved!r} requires --energy-artifact PATH to a baked .pt file"
        )
    return build_amber_gb_energy_fn(
        artifact_path,
        backend=resolved,
        device=device,
    )
