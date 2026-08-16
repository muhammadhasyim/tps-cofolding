"""Boltz-1 Structure atom names are packed as ord(c)-32 int arrays."""

from __future__ import annotations

import numpy as np

from tps_cofolding.io.all_atom_topology import _decode_structure_atom_name


def test_decode_boltz1_packed_atom_names() -> None:
    # convert_atom_name("N") -> (ord('N')-32, 0, 0, 0) = (46, 0, 0, 0)
    assert _decode_structure_atom_name(np.array([46, 0, 0, 0], dtype=np.int8)) == "N"
    # "CA" -> (35, 33, 0, 0)
    assert _decode_structure_atom_name(np.array([35, 33, 0, 0], dtype=np.int8)) == "CA"
    assert _decode_structure_atom_name(np.array([47, 0, 0, 0], dtype=np.int8)) == "O"


def test_decode_plain_string_atom_names() -> None:
    assert _decode_structure_atom_name("CA") == "CA"
    assert _decode_structure_atom_name(b"N") == "N"
