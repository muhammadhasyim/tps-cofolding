"""Optional post-placement hydrogen polish (no-op without legacy Amber artifacts)."""

from __future__ import annotations

from typing import Any

import torch

from tps_cofolding.io.all_atom_topology import AllAtomTopology


def finalize_native_all_atom_x1(
    x1: torch.Tensor,
    mask: torch.Tensor,
    *,
    all_atom_topology: AllAtomTopology,
    torch_amber_artifact: str | Any | None = None,
    target_name: str = "",
) -> torch.Tensor:
    """Return coordinates unchanged; legacy Amber polish was removed from main."""
    _ = (mask, all_atom_topology, torch_amber_artifact, target_name)
    return x1
