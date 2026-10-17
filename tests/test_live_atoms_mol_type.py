"""LiveAtomTable classifies atoms by Boltz chain type when it knows it.

An RNA chain is nucleic acid (not ligand), and a free amino acid entered as a
CCD ligand (PHE in its own NONPOLYMER chain) is a ligand (not protein). With no
chain types the residue-name rules of old hold.
"""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest

from tps_cofolding.backends.boltz.constants import (
    DNA_MOL_TYPE,
    NONPOLYMER_MOL_TYPE,
    PROTEIN_MOL_TYPE,
    RNA_MOL_TYPE,
)
from tps_cofolding.io.all_atom_topology import AllAtomTopology
from tps_cofolding.physics.cv.live_atoms import LiveAtomTable, live_atom_table_from_session

pytest.importorskip("boltz")

# (chain name, mol_type, [(residue name, [atom names])])
_CHAINS = [
    ("A", PROTEIN_MOL_TYPE, [("ALA", ["N", "CA", "C", "O", "CB"]), ("GLY", ["N", "CA", "C", "O"])]),
    ("B", RNA_MOL_TYPE, [("A", ["P", "OP1", "C1'", "N9"]), ("C", ["P", "OP1", "C1'", "N1"])]),
    ("C", NONPOLYMER_MOL_TYPE, [("PHE", ["N", "CA", "C", "O", "CB"])]),
    ("D", NONPOLYMER_MOL_TYPE, [("MG", ["MG"])]),
]


def _toy_structure():
    """Boltz-2 ``StructureV2``: protein, RNA, a PHE ligand chain and an MG ion."""
    from boltz.data.types import (  # noqa: PLC0415
        AtomV2,
        BondV2,
        Chain,
        Coords,
        Ensemble,
        Interface,
        Residue,
        StructureV2,
    )

    n_res = sum(len(res) for _c, _m, res in _CHAINS)
    n_atoms = sum(len(names) for _c, _m, res in _CHAINS for _r, names in res)
    atoms = np.zeros(n_atoms, dtype=AtomV2)
    residues = np.zeros(n_res, dtype=Residue)
    chains = np.zeros(len(_CHAINS), dtype=Chain)
    a_i = r_i = 0
    for c_i, (cname, mol_type, res_list) in enumerate(_CHAINS):
        chains[c_i]["name"] = cname
        chains[c_i]["mol_type"] = mol_type
        chains[c_i]["entity_id"] = c_i
        chains[c_i]["asym_id"] = c_i
        chains[c_i]["atom_idx"] = a_i
        chains[c_i]["res_idx"] = r_i
        chains[c_i]["res_num"] = len(res_list)
        for k, (rname, names) in enumerate(res_list):
            residues[r_i]["name"] = rname
            residues[r_i]["res_idx"] = k
            residues[r_i]["atom_idx"] = a_i
            residues[r_i]["atom_num"] = len(names)
            residues[r_i]["atom_center"] = a_i
            residues[r_i]["atom_disto"] = a_i
            residues[r_i]["is_standard"] = mol_type != NONPOLYMER_MOL_TYPE
            residues[r_i]["is_present"] = True
            for name in names:
                atoms[a_i]["name"] = name
                atoms[a_i]["coords"] = (float(a_i), 0.0, 0.0)
                atoms[a_i]["is_present"] = True
                a_i += 1
            r_i += 1
        chains[c_i]["atom_num"] = a_i - int(chains[c_i]["atom_idx"])
    coords = np.array([(row,) for row in atoms["coords"]], dtype=Coords)
    ensemble = np.zeros(1, dtype=Ensemble)
    ensemble[0]["atom_num"] = n_atoms
    return StructureV2(
        atoms=atoms,
        bonds=np.zeros(0, dtype=BondV2),
        residues=residues,
        chains=chains,
        interfaces=np.zeros(0, dtype=Interface),
        mask=np.ones(len(chains), dtype=bool),
        coords=coords,
        ensemble=ensemble,
    )


def _slots(table: LiveAtomTable, chain: str) -> np.ndarray:
    return table.real & (table.chain == chain)


@pytest.fixture
def table() -> LiveAtomTable:
    return LiveAtomTable.from_boltz_structure(_toy_structure())


def test_boltz_structure_carries_chain_mol_type(table: LiveAtomTable) -> None:
    want = [m for _c, m, res in _CHAINS for _r, names in res for _n in names]
    assert table.mol_type is not None
    np.testing.assert_array_equal(table.mol_type, want)


def test_protein_chain_is_protein(table: LiveAtomTable) -> None:
    prot = _slots(table, "A")
    assert table.is_protein[prot].all()
    assert not table.is_ligand[prot].any()
    assert not table.is_nucleic[prot].any()


def test_rna_chain_is_nucleic_not_ligand(table: LiveAtomTable) -> None:
    rna = _slots(table, "B")
    assert table.is_nucleic[rna].all()
    assert not table.is_ligand[rna].any()
    assert not table.is_protein[rna].any()


def test_ccd_amino_acid_ligand_is_ligand_not_protein(table: LiveAtomTable) -> None:
    phe = _slots(table, "C")
    assert set(table.res_name[phe]) == {"PHE"}
    assert table.is_ligand[phe].all()
    assert not table.is_protein[phe].any()
    assert not table.is_nucleic[phe].any()


def test_ion_is_ligand(table: LiveAtomTable) -> None:
    mg = _slots(table, "D")
    assert list(table.element[mg]) == ["MG"]
    assert table.is_ligand[mg].all()


def test_dna_counts_as_nucleic() -> None:
    t = LiveAtomTable.from_keys(
        [("A", 1, "P"), ("A", 1, "C1'")], res_names=["DA", "DA"], elements=["P", "C"],
        mol_type=[DNA_MOL_TYPE, DNA_MOL_TYPE],
    )
    assert t.is_nucleic.all()
    assert not t.is_ligand.any()


def test_without_mol_type_residue_names_decide(table: LiveAtomTable) -> None:
    old = dataclasses.replace(table, mol_type=None)
    assert old.mol_type is None
    assert old.is_protein[_slots(old, "A")].all()
    # The pre-chain-type rules: RNA reads as ligand, a PHE ligand as protein.
    assert old.is_ligand[_slots(old, "B")].all()
    assert old.is_protein[_slots(old, "C")].all()
    assert not old.is_ligand[_slots(old, "C")].any()
    assert old.is_ligand[_slots(old, "D")].all()
    assert not old.is_nucleic.any()


def test_from_keys_default_has_no_mol_type() -> None:
    t = LiveAtomTable.from_keys([("A", 1, "CA")], res_names=["GLY"], elements=["C"])
    assert t.mol_type is None
    assert t.is_protein.all()
    assert not t.is_nucleic.any()


def test_mol_type_length_is_checked(table: LiveAtomTable) -> None:
    with pytest.raises(ValueError, match="mol_type"):
        dataclasses.replace(table, mol_type=table.mol_type[:-1])


def test_padded_to_fills_mol_type_with_minus_one(table: LiveAtomTable) -> None:
    n = table.n_live
    padded = table.padded_to(n + 5)
    assert padded.mol_type is not None
    np.testing.assert_array_equal(padded.mol_type[:n], table.mol_type)
    np.testing.assert_array_equal(padded.mol_type[n:], -1)
    for mask in ("is_protein", "is_ligand", "is_nucleic"):
        assert not getattr(padded, mask)[n:].any()
        assert int(getattr(padded, mask).sum()) == int(getattr(table, mask).sum())


def test_padded_to_without_mol_type_stays_none() -> None:
    t = LiveAtomTable.from_keys([("A", 1, "CA")], res_names=["GLY"], elements=["C"])
    assert t.padded_to(4).mol_type is None


def _all_atom_topology_with_h() -> AllAtomTopology:
    """Heavy slots in Boltz walk order, then one H on each of two chains."""
    keys = [
        (c, k + 1, name)
        for c, _m, res in _CHAINS
        for k, (_r, names) in enumerate(res)
        for name in names
    ]
    n_heavy = len(keys)
    keys += [("A", 1, "H"), ("C", 1, "H")]
    z = {"N": 7, "C": 6, "O": 8, "P": 15, "M": 12}
    atomic = [z[name[0]] for _c, _r, name in keys[:n_heavy]] + [1, 1]
    residue_names = {
        (c, k + 1): r for c, _m, res in _CHAINS for k, (r, _names) in enumerate(res)
    }
    return AllAtomTopology(
        atom_keys=tuple(keys),
        atomic_numbers=np.asarray(atomic, dtype=np.int64),
        heavy_atom_mask=np.asarray([True] * n_heavy + [False, False]),
        parent_heavy_index=np.asarray(list(range(n_heavy)) + [0, 17], dtype=np.int64),
        heavy_to_all_index=np.arange(n_heavy, dtype=np.int64),
        residue_names=residue_names,
    )


def test_session_all_atom_topology_takes_mol_type_from_topo_npz(tmp_path) -> None:
    npz = tmp_path / "toy.npz"
    _toy_structure().dump(npz)
    bundle = SimpleNamespace(all_atom_topology=_all_atom_topology_with_h(), topo_npz=npz)
    t = live_atom_table_from_session(SimpleNamespace(bundle=bundle), n_live=40)
    by_chain = {c: m for c, m, _res in _CHAINS}
    n_atoms = bundle.all_atom_topology.n_all
    assert t.mol_type is not None
    np.testing.assert_array_equal(
        t.mol_type[:n_atoms], [by_chain[str(c)] for c in t.chain[:n_atoms]],
    )
    np.testing.assert_array_equal(t.mol_type[n_atoms:], -1)
    # Hydrogen slots carry their chain's type too.
    assert t.mol_type[n_atoms - 2] == PROTEIN_MOL_TYPE
    assert t.mol_type[n_atoms - 1] == NONPOLYMER_MOL_TYPE
    assert t.is_nucleic[_slots(t, "B")].all()
    assert t.is_ligand[_slots(t, "C") & t.is_heavy].all()
    assert not t.is_protein[_slots(t, "C")].any()


def test_session_without_topo_npz_keeps_residue_name_rules(tmp_path) -> None:
    for npz in (None, tmp_path / "missing.npz"):
        bundle = SimpleNamespace(all_atom_topology=_all_atom_topology_with_h(), topo_npz=npz)
        t = live_atom_table_from_session(bundle)
        assert t.mol_type is None
        assert t.is_ligand[_slots(t, "B")].all()
        assert t.is_protein[_slots(t, "C") & t.is_heavy].all()


def test_session_topo_npz_with_unknown_chain_keeps_mol_type_none(tmp_path) -> None:
    npz = tmp_path / "toy.npz"
    _toy_structure().dump(npz)
    topo = _all_atom_topology_with_h()
    topo = dataclasses.replace(
        topo, atom_keys=topo.atom_keys[:-1] + (("Z", 1, "H"),),
    )
    t = live_atom_table_from_session(SimpleNamespace(all_atom_topology=topo, topo_npz=npz))
    assert t.mol_type is None
