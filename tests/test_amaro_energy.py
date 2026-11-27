"""AMARO heavy-atom energy CV: bead typing, neighbour list and derivatives."""

from __future__ import annotations

import numpy as np
import pytest

from tps_cofolding.cvs import energy as ae
from tps_cofolding.cvs.live_atoms import LiveAtomTable

def _peptide(res: list[str], atoms: dict[str, list[tuple[str, str]]]) -> LiveAtomTable:
    keys, rn, el = [], [], []
    for i, r in enumerate(res, start=1):
        for name, e in atoms[r]:
            keys.append(("A", i, name))
            rn.append(r)
            el.append(e)
    return LiveAtomTable.from_keys(keys, res_names=rn, elements=el)


_BB = [("N", "N"), ("CA", "C"), ("C", "C"), ("O", "O")]
_ATOMS = {
    "GLY": _BB,
    "PRO": _BB + [("CB", "C"), ("CG", "C"), ("CD", "C")],
    "HIS": _BB + [("CB", "C"), ("CG", "C"), ("ND1", "N"), ("CD2", "C"), ("CE1", "C"), ("NE2", "N")],
    "CYS": _BB + [("CB", "C"), ("SG", "S")],
    "ALA": _BB + [("CB", "C"), ("OXT", "O")],
    "FZC": [("C1", "C"), ("N2", "N")],
}


def _types(table: LiveAtomTable, **kw) -> dict[tuple[int, str], str]:
    z, mask = ae.amaro_bead_types(table, **kw)
    inv = {v: k for k, v in ae.AMARO_BEAD_TYPE_MAP.items()}
    return {
        (int(table.resseq[i]), str(table.atom_name[i])): inv[int(z[i])]
        for i in np.flatnonzero(mask)
    }


def test_charged_termini_his_and_ligand_exclusion() -> None:
    table = _peptide(["GLY", "HIS", "ALA", "FZC"], _ATOMS)
    t = _types(table)
    assert t[(1, "N")] == "NH3"  # charged N-terminus
    assert t[(2, "N")] == "NH1"
    assert t[(2, "ND1")] == "NH1" and t[(2, "NE2")] == "NH0"  # HIS -> HSD
    assert t[(3, "OXT")] == "OH0" and t[(3, "O")] == "OH0"
    assert (4, "C1") not in t  # ligands are not scored
    assert t[(1, "CA")] == "CH2"


def test_proline_n_terminus_is_nh2() -> None:
    assert _types(_peptide(["PRO", "GLY"], _ATOMS))[(1, "N")] == "NH2"


def test_disulfide_sulfur_loses_its_hydrogen() -> None:
    table = _peptide(["CYS", "GLY", "CYS"], _ATOMS)
    xyz = np.arange(table.n_live * 3, dtype=float).reshape(-1, 3) * 10.0
    sg = [i for i in range(table.n_live) if table.atom_name[i] == "SG"]
    xyz[sg[1]] = xyz[sg[0]] + np.array([2.04, 0.0, 0.0])
    assert _types(table, reference_coords=xyz)[(1, "SG")] == "SH0"
    assert _types(table)[(1, "SG")] == "SH1"


def test_bonded_hydrogens_override_templates() -> None:
    table = _peptide(["GLY"], _ATOMS)
    counted = LiveAtomTable(
        chain=table.chain, resseq=table.resseq, atom_name=table.atom_name,
        res_name=table.res_name, element=table.element, real=table.real,
        bonded_h=np.asarray([2, 2, 0, 0]),
    )
    assert _types(counted)[(1, "N")] == "NH2"


def test_unknown_protein_atom_fails_loudly() -> None:
    table = _peptide(["GLY"], {"GLY": _BB + [("CX", "C")]})
    with pytest.raises(ValueError, match="do not cover"):
        ae.amaro_bead_types(table)
