"""Workstream F: all_atom_topology orphan H parent fix."""

from __future__ import annotations

import sys
import types
from unittest.mock import MagicMock

from tps_cofolding.io.all_atom_topology import _openmm_inventory


def test_openmm_inventory_skips_orphan_h_without_guessed_parent() -> None:
    pdb = (
        "HEADER\n"
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      2  H   ALA A   1       1.000   0.000   0.000  1.00  0.00           H\n"
        "END\n"
    )

    mock_atom_ca = MagicMock()
    mock_atom_ca.index = 0
    mock_atom_ca.residue.chain.id = "A"
    mock_atom_ca.residue.id = "1"
    mock_atom_ca.name = "CA"
    mock_atom_ca.element.symbol = "C"

    mock_atom_h = MagicMock()
    mock_atom_h.index = 1
    mock_atom_h.residue.chain.id = "A"
    mock_atom_h.residue.id = "1"
    mock_atom_h.name = "H"
    mock_atom_h.element.symbol = "H"

    mock_topology = MagicMock()
    mock_topology.atoms.return_value = [mock_atom_ca, mock_atom_h]
    mock_topology.bonds.return_value = []

    mock_modeller = MagicMock()
    mock_modeller.topology = mock_topology
    mock_modeller.positions = [
        MagicMock(x=0.0, y=0.0, z=0.0),
        MagicMock(x=0.1, y=0.0, z=0.0),
    ]

    mock_app = types.ModuleType("openmm.app")
    mock_app.PDBFile = MagicMock()
    mock_app.Modeller = MagicMock(return_value=mock_modeller)
    openmm_mod = types.ModuleType("openmm")
    openmm_mod.app = mock_app

    with patch_modules(openmm_mod, mock_app):
        _keys, _pos, h_parents, _bonds = _openmm_inventory(pdb)

    h_parent_indices = {h for h, _ in h_parents}
    assert 1 not in h_parent_indices, "orphan H must not get h_idx-1 fallback parent"


class patch_modules:
    def __init__(self, openmm_mod, mock_app):
        self.openmm_mod = openmm_mod
        self.mock_app = mock_app
        self._saved: dict[str, object] = {}

    def __enter__(self):
        for name, mod in (
            ("openmm", self.openmm_mod),
            ("openmm.app", self.mock_app),
        ):
            self._saved[name] = sys.modules.get(name)
            sys.modules[name] = mod
        return self

    def __exit__(self, *exc):
        for name, prev in self._saved.items():
            if prev is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = prev
