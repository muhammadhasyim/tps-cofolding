"""Hydrogen coordinate gap-fill helpers for all-atom Boltz inventories."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from tps_cofolding.io.all_atom_topology import AllAtomTopology

__all__ = ["fill_hydrogen_coords_from_templates"]

_H_BOND_ANGSTROM = 1.08


def fill_hydrogen_coords_from_templates(
    all_atom_topology: AllAtomTopology,
    coord_by_key: dict[tuple[str, int, str], list[float]],
    *,
    pH: float = 7.0,
    strict: bool = False,
) -> dict[tuple[str, int, str], list[float]]:
    """Gap-fill missing hydrogen slots using parent heavy-atom coordinates.

    When CCD template libraries are unavailable, place each missing hydrogen
    on a fixed bond length along +x from its parent heavy atom. This is only
    intended for alignment/cache workflows that require complete inventories.
    """
    del pH  # reserved for future CCD/protonation-aware placement
    placed: dict[tuple[str, int, str], list[float]] = {}
    missing: list[tuple[str, int, str]] = []

    for idx, key in enumerate(all_atom_topology.atom_keys):
        if bool(all_atom_topology.heavy_atom_mask[idx]):
            continue
        if key in coord_by_key:
            continue
        missing.append(key)
        parent_idx = int(all_atom_topology.parent_heavy_index[idx])
        if parent_idx < 0:
            continue
        parent_key = all_atom_topology.atom_keys[parent_idx]
        parent_xyz = coord_by_key.get(parent_key)
        if parent_xyz is None:
            continue
        placed[key] = [
            float(parent_xyz[0]) + _H_BOND_ANGSTROM,
            float(parent_xyz[1]),
            float(parent_xyz[2]),
        ]

    still_missing = [key for key in missing if key not in coord_by_key and key not in placed]
    if strict and still_missing:
        raise ValueError(
            f"unable to gap-fill {len(still_missing)} hydrogen slot(s) from templates",
        )
    return placed
