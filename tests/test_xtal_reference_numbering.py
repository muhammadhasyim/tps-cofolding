"""The crystal's residue numbering is aligned to the live sequence.

A crystal entity often carries residues the sampled construct does not (a
tag, a longer N-terminus), so ``label_seq_id`` runs ahead of the live residue
index. 1A9U's entity starts three residues before the sampled p38 construct;
matched as-is, 34 % of the receptor atoms went unmatched and the rest were
paired with the wrong residue (Cα RMSD 22 Å to Boltz-2 samples of the
crystal fold, LDDT-PLI 0.03).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tps_cofolding.cvs import crystal_pose as xtal_pose
from tps_cofolding.cvs.live_atoms import LiveAtomTable

gemmi = pytest.importorskip("gemmi")

RESIDUES = ["MET", "ALA", "GLY", "SER", "LEU", "VAL", "THR", "LYS", "GLU", "ASP", "PHE", "ILE"]
BACKBONE = ("N", "CA", "C", "O")
LIGAND = [("C1", "C"), ("C2", "C"), ("N1", "N")]


def _coords(rng: np.random.Generator, n_res: int) -> tuple[np.ndarray, np.ndarray]:
    """A receptor chain of backbone atoms on a helix and a ligand next to residue 5."""
    prot = []
    for r in range(n_res):
        base = np.array([4.0 * np.cos(r * 1.7), 4.0 * np.sin(r * 1.7), 1.5 * r])
        for k in range(len(BACKBONE)):
            prot.append(base + rng.normal(0, 0.3, 3) + np.array([0.0, 0.0, 0.3 * k]))
    lig = np.array([[4.0, 0.0, 6.0], [5.4, 0.0, 6.2], [4.6, 1.2, 6.5]])
    return np.asarray(prot), lig


def _live_table(n_res: int) -> LiveAtomTable:
    chain, resseq, aname, rname, elem = [], [], [], [], []
    for r in range(n_res):
        for a in BACKBONE:
            chain.append("A"); resseq.append(r + 1); aname.append(a); rname.append(RESIDUES[r]); elem.append(a[0])
    for a, e in LIGAND:
        chain.append("B"); resseq.append(1); aname.append(a); rname.append("LIG"); elem.append(e)
    n = len(chain)
    return LiveAtomTable(
        chain=np.array(chain), resseq=np.array(resseq, dtype=np.int64), atom_name=np.array(aname),
        res_name=np.array(rname), element=np.array(elem), real=np.ones(n, dtype=bool),
    )


def _write_cif(path: Path, prot: np.ndarray, lig: np.ndarray, n_res: int, offset: int) -> None:
    """The same complex, protein residues numbered ``offset`` residues ahead of the live table."""
    st = gemmi.Structure()
    model = gemmi.Model("1")
    ch = gemmi.Chain("A")
    k = 0
    for r in range(n_res):
        res = gemmi.Residue()
        res.name = RESIDUES[r]
        res.seqid = gemmi.SeqId(r + 1 + offset, " ")
        res.label_seq = r + 1 + offset
        res.het_flag = "A"
        for a in BACKBONE:
            atom = gemmi.Atom()
            atom.name = a
            atom.element = gemmi.Element(a[0])
            atom.pos = gemmi.Position(*prot[k])
            res.add_atom(atom)
            k += 1
        ch.add_residue(res)
    model.add_chain(ch)
    lc = gemmi.Chain("B")
    res = gemmi.Residue()
    res.name = "LIG"
    res.seqid = gemmi.SeqId(1, " ")
    res.het_flag = "H"
    for (a, e), xyz in zip(LIGAND, lig, strict=True):
        atom = gemmi.Atom()
        atom.name = a
        atom.element = gemmi.Element(e)
        atom.pos = gemmi.Position(*xyz)
        res.add_atom(atom)
    lc.add_residue(res)
    model.add_chain(lc)
    st.add_model(model)
    st.setup_entities()
    st.make_mmcif_document().write_file(str(path))


@pytest.fixture(autouse=True)
def _identity_symmetry(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        xtal_pose, "_ligand_symmetries",
        lambda code, names, max_perms: np.arange(len(names), dtype=np.int64)[None, :],
    )


@pytest.mark.parametrize("offset", [0, 3])
def test_crystal_residues_are_matched_to_the_live_sequence(tmp_path: Path, offset: int) -> None:
    n_res = len(RESIDUES)
    prot, lig = _coords(np.random.default_rng(1), n_res)
    cif = tmp_path / "complex.cif"
    _write_cif(cif, prot, lig, n_res, offset)
    table = _live_table(n_res)

    ref, summary = xtal_pose.build_xtal_reference(table, cif, ligand_code="LIG")

    assert summary["protein_heavy_resolved"] == n_res * len(BACKBONE)
    assert summary["residue_offset"] == {"A": offset}
    np.testing.assert_allclose(ref.prot_ref, prot[ref.prot_idx], atol=1e-6)
    # The crystal scores itself perfectly through the mapping.
    x = np.zeros((table.n_live, 3))
    x[ref.prot_idx] = ref.prot_ref
    x[ref.lig_idx] = ref.lig_ref
    import torch  # noqa: PLC0415

    out = xtal_pose.XtalPoseEvaluator(ref, device="cpu").evaluate(torch.as_tensor(x).unsqueeze(0))
    assert float(out["ligand_rmsd_xtal"][0]) < 1e-5
    assert float(out["lddt_pli_xtal"][0]) == pytest.approx(1.0)


def test_explicit_residue_map_replaces_the_offset_match(tmp_path: Path) -> None:
    """A homolog crystal is paired residue by residue from an alignment map, not by a constant offset; a map
    onto residues of another name keeps their backbone atoms (all atoms here are backbone)."""
    n_res = len(RESIDUES)
    prot, lig = _coords(np.random.default_rng(2), n_res)
    cif = tmp_path / "homolog.cif"
    _write_cif(cif, prot, lig, n_res, 0)
    table = _live_table(n_res)
    identity = {("A", r): ("A", r) for r in range(1, n_res + 1)}
    ref, summary = xtal_pose.build_xtal_reference(table, cif, ligand_code="LIG", residue_map=identity)
    assert summary["residue_offset"] == {"A": "map"}
    assert summary["protein_heavy_resolved"] == n_res * len(BACKBONE)
    np.testing.assert_allclose(ref.prot_ref, prot[ref.prot_idx], atol=1e-6)
    # one residue unmapped (a gap in the alignment), every other paired one residue on
    shifted = {("A", r): ("A", r + 1) for r in range(1, n_res)}
    ref2, summary2 = xtal_pose.build_xtal_reference(table, cif, ligand_code="LIG", residue_map=shifted)
    assert summary2["protein_heavy_resolved"] == (n_res - 1) * len(BACKBONE)
    np.testing.assert_allclose(ref2.prot_ref[:4], prot[4:8], atol=1e-6)


def test_a_numbering_that_matches_nothing_is_refused(tmp_path: Path) -> None:
    n_res = len(RESIDUES)
    prot, lig = _coords(np.random.default_rng(2), n_res)
    cif = tmp_path / "complex.cif"
    _write_cif(cif, prot, lig, n_res, 0)
    table = _live_table(n_res)
    table = LiveAtomTable(
        chain=table.chain, resseq=table.resseq, atom_name=table.atom_name,
        res_name=np.where(table.res_name == "LIG", "LIG", "TRP"), element=table.element, real=table.real,
    )
    with pytest.raises(ValueError, match="residue names"):
        xtal_pose.build_xtal_reference(table, cif, ligand_code="LIG")
