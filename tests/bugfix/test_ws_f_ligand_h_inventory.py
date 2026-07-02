"""Workstream F: ligand_h_inventory parent guard and slot key matching."""

from __future__ import annotations

import sys
import types
from dataclasses import dataclass
from unittest.mock import MagicMock, patch

import numpy as np

from tps_cofolding.io.ligand_h_inventory import (
    LigandHSlot,
    ligand_h_names_by_parent_from_topology,
    rdkit_ligand_h_coords_by_key,
)


@dataclass
class _FakeTopo:
    atom_keys: list[tuple[str, int, str]]
    heavy_atom_mask: np.ndarray
    parent_heavy_index: np.ndarray


def test_ligand_h_names_by_parent_skips_unassigned_parent() -> None:
    topo = _FakeTopo(
        atom_keys=[("B", 1, "C1"), ("B", 1, "H1"), ("B", 1, "H2")],
        heavy_atom_mask=np.array([True, False, False]),
        parent_heavy_index=np.array([-1, -1, -1], dtype=np.int64),
    )
    residue_names = {("B", 1): "LIG"}
    out = ligand_h_names_by_parent_from_topology(topo, residue_names)
    assert out == {}


def _install_openmm_cv_stubs() -> None:
    cv_mod = types.ModuleType("tps_cofolding.physics.openmm.cv")
    cv_mod.ligand_smiles_dict_for_boltz_structure = lambda structure, mol_dirs: {"B": "C"}
    cv_mod.ligand_ccd_dict_for_boltz_structure = lambda structure, mol_dirs: {}
    openmm_mod = types.ModuleType("tps_cofolding.physics.openmm")
    openmm_mod.cv = cv_mod
    sys.modules["tps_cofolding.physics.openmm"] = openmm_mod
    sys.modules["tps_cofolding.physics.openmm.cv"] = cv_mod


def test_rdkit_ligand_h_coords_by_key_matches_slots_by_key_not_iterator_order() -> None:
    """Reordered slot list must not mis-assign coordinates."""
    slots = [
        LigandHSlot(
            key=("B", 1, "HC1"),
            parent_heavy_key=("B", 1, "C1"),
            parent_heavy_index=0,
        ),
        LigandHSlot(
            key=("B", 1, "H1C1"),
            parent_heavy_key=("B", 1, "C1"),
            parent_heavy_index=0,
        ),
    ]

    def fake_embed(*args, **kwargs):
        mol = MagicMock()
        conf = MagicMock()
        mol.GetConformer.return_value = conf

        h_atom_a = MagicMock()
        h_atom_a.GetAtomicNum.return_value = 1
        h_atom_a.GetIdx.return_value = 10
        h_atom_b = MagicMock()
        h_atom_b.GetAtomicNum.return_value = 1
        h_atom_b.GetIdx.return_value = 11

        parent_atom = MagicMock()
        parent_atom.GetIdx.return_value = 5
        bond = MagicMock()
        bond.GetOtherAtom.return_value = parent_atom
        h_atom_a.GetBonds.return_value = [bond]
        h_atom_b.GetBonds.return_value = [bond]

        mol.GetAtoms.return_value = [h_atom_a, h_atom_b]

        pos_a = MagicMock(x=1.0, y=2.0, z=3.0)
        pos_b = MagicMock(x=4.0, y=5.0, z=6.0)

        def get_pos(idx):
            return pos_a if idx == 10 else pos_b

        conf.GetAtomPosition.side_effect = get_pos
        return mol, {0: 5}, [5]

    _install_openmm_cv_stubs()
    with patch(
        "tps_cofolding.io.ligand_h_inventory.enumerate_ligand_h_slots",
        return_value=slots,
    ):
        with patch(
            "tps_cofolding.io.ligand_h_inventory._embed_rdkit_ligand_h",
            side_effect=fake_embed,
        ):
            with patch(
                "tps_cofolding.io.ligand_h_inventory._ligand_heavy_groups",
                return_value={("B", 1): [(0, ("B", 1, "C1"))]},
            ):
                with patch(
                    "tps_cofolding.io.ligand_h_inventory._filter_ligand_heavy_entries",
                    side_effect=lambda entries, sz, **kw: entries,
                ):
                    with patch(
                        "tps_cofolding.io.ligand_h_inventory.boltz_atom_keys_from_structure",
                        return_value=[("B", 1, "C1")],
                    ):
                        with patch(
                            "tps_cofolding.io.ligand_h_inventory.boltz_atom_z_from_structure",
                            return_value=np.array([6]),
                        ):
                            with patch(
                                "tps_cofolding.io.ligand_h_inventory._residue_name_by_chain_resseq",
                                return_value={("B", 1): "LIG"},
                            ):
                                coords_out = rdkit_ligand_h_coords_by_key(
                                    structure=MagicMock(),
                                    reference_coords_angstrom=np.zeros((1, 3)),
                                    all_atom_topology=MagicMock(),
                                )
    assert ("B", 1, "HC1") in coords_out
    assert ("B", 1, "H1C1") in coords_out
    assert coords_out[("B", 1, "HC1")] != coords_out[("B", 1, "H1C1")]
