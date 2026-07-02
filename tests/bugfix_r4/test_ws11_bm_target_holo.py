"""Round 4 WS11: bm_target_holo element parsing and OpenMM H merge."""

from __future__ import annotations

import numpy as np

from tps_cofolding.io.all_atom_topology import AllAtomTopology
from tps_cofolding.training.bm_target_holo import (
    _atomic_number_from_atom_name,
    _element_from_atom_name,
    _fill_protein_h_slots_from_openmm,
)


def test_element_from_atom_name_parses_common_metals() -> None:
    """Bug: FE/ZN were parsed as fluorine/nitrogen via the one-letter fallback."""
    assert _element_from_atom_name("FE") == "FE"
    assert _element_from_atom_name("FE2") == "FE"
    assert _element_from_atom_name("ZN") == "ZN"
    assert _atomic_number_from_atom_name("FE") == 26
    assert _atomic_number_from_atom_name("ZN1") == 30


def test_element_from_atom_name_keeps_protein_ca_as_carbon() -> None:
    """Alpha-carbon names must not be interpreted as calcium."""
    assert _element_from_atom_name("CA") == "C"
    assert _atomic_number_from_atom_name("CA") == 6


def test_fill_protein_h_slots_from_openmm_normalizes_blank_chain() -> None:
    """Bug: blank inventory chain ids did not match OpenMM 'A' hydrogen keys."""
    topo = AllAtomTopology(
        atom_keys=((" ", 1, "HA"),),
        atomic_numbers=np.array([1]),
        heavy_atom_mask=np.array([False]),
        parent_heavy_index=np.array([-1]),
        heavy_to_all_index=np.array([], dtype=np.int64),
    )
    coord_by_key: dict[tuple[str, int, str], list[float]] = {}
    omm_h = {("A", 1, "HA"): [1.0, 2.0, 3.0]}
    _fill_protein_h_slots_from_openmm(topo, coord_by_key, omm_h)
    assert coord_by_key[(" ", 1, "HA")] == [1.0, 2.0, 3.0]
