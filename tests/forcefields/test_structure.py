"""Reading the heavy atoms of a model structure."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

gemmi = pytest.importorskip("gemmi")

from tps_cofolding.forcefields.structure import read_heavy_atoms, residue_names  # noqa: E402

CHIGNOLIN = Path(__file__).parent / "reference" / "chignolin_S1.cif"


def test_chignolin_heavy_atoms():
    atoms, x = read_heavy_atoms(CHIGNOLIN)
    assert len(atoms) == 76 and x.shape == (76, 3)
    assert atoms[0] == (1, "GLY", "N", "N")
    assert [a[1] for a in atoms if a[2] == "CA"] == ["GLY", "TYR", "ASP", "PRO", "GLU", "THR", "GLY", "THR", "TRP", "GLY"]
    assert {a[3] for a in atoms} == {"C", "N", "O"}
    assert "OXT" not in {a[2] for a in atoms}  # the model writes no terminal oxygen
    assert residue_names(CHIGNOLIN) == [a[1] for a in atoms]
    ca = x[[i for i, a in enumerate(atoms) if a[2] == "CA"]]
    np.testing.assert_allclose(np.linalg.norm(np.diff(ca, axis=0), axis=1), 3.8, atol=0.15)  # trans peptides


def test_non_polymer_residues_are_called_lig(tmp_path):
    st = gemmi.read_structure(str(CHIGNOLIN))
    ion = gemmi.Residue()
    ion.name = "MG"
    ion.seqid = gemmi.SeqId("1")
    at = gemmi.Atom()
    at.name, at.element, at.pos = "MG", gemmi.Element("Mg"), gemmi.Position(1.0, 2.0, 3.0)
    ion.add_atom(at)
    chain = gemmi.Chain("B")
    chain.add_residue(ion)
    st[0].add_chain(chain)
    st.setup_entities()
    f = tmp_path / "with_ion.cif"
    st.make_mmcif_document().write_file(str(f))
    atoms, x = read_heavy_atoms(f)
    assert len(atoms) == 77 and atoms[-1] == (1, "LIG", "MG", "Mg")
    assert residue_names(f)[-1] == "MG"
    np.testing.assert_allclose(x[-1], [1.0, 2.0, 3.0])
