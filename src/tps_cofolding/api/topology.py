"""Topology: the molecular-system spec fed to a cofolding Model."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

__all__ = ["Topology"]


@dataclass
class Topology:
    """Cofolding system definition (Boltz YAML) plus optional reference geometry."""

    boltz_yaml: Path | str
    reference_coords: np.ndarray | None = None
    ca_indices: np.ndarray | None = None
    all_atom_topology: Any | None = None
    name: str | None = None

    def __post_init__(self) -> None:
        self.boltz_yaml = Path(self.boltz_yaml)

    @classmethod
    def from_yaml(
        cls,
        path: str | Path,
        *,
        reference_coords: np.ndarray | None = None,
        ca_indices: np.ndarray | None = None,
        name: str | None = None,
    ) -> Topology:
        return cls(
            boltz_yaml=Path(path),
            reference_coords=np.asarray(reference_coords) if reference_coords is not None else None,
            ca_indices=np.asarray(ca_indices) if ca_indices is not None else None,
            name=name,
        )
