"""Round 4 WS15: holo_coords hydrogen gap-fill."""

from __future__ import annotations

import numpy as np
import pytest

from tps_cofolding.io.all_atom_topology import AllAtomTopology
from tps_cofolding.io.allatom.holo_coords import fill_hydrogen_coords_from_templates


def test_fill_hydrogen_coords_from_templates_places_missing_h_from_parent() -> None:
    topo = AllAtomTopology(
        atom_keys=(("A", 1, "CA"), ("A", 1, "HA")),
        atomic_numbers=np.array([6, 1], dtype=np.int64),
        heavy_atom_mask=np.array([True, False]),
        parent_heavy_index=np.array([-1, 0], dtype=np.int64),
        heavy_to_all_index=np.array([0], dtype=np.int64),
    )
    placed = fill_hydrogen_coords_from_templates(
        topo,
        {("A", 1, "CA"): [1.0, 2.0, 3.0]},
    )
    assert ("A", 1, "HA") in placed
    assert placed[("A", 1, "HA")][0] == pytest.approx(2.08)


def test_fill_hydrogen_coords_from_templates_strict_requires_parent_coords() -> None:
    topo = AllAtomTopology(
        atom_keys=(("A", 1, "CA"), ("A", 1, "HA")),
        atomic_numbers=np.array([6, 1], dtype=np.int64),
        heavy_atom_mask=np.array([True, False]),
        parent_heavy_index=np.array([-1, 0], dtype=np.int64),
        heavy_to_all_index=np.array([0], dtype=np.int64),
    )
    with pytest.raises(ValueError, match="gap-fill"):
        fill_hydrogen_coords_from_templates(topo, {}, strict=True)
