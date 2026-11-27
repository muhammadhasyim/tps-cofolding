"""The structures at the marked points of a landscape: its states and the points read off its strings.

:mod:`~tps_cofolding.analysis.representatives` says which draw stands for a point of the plane (the medoid of
the draws near it). This module applies that choice to every mark of a document, with the structures of the
cells' terminal ensembles (:mod:`~tps_cofolding.analysis.ensembles`):

* the atoms compared (*focus*) and the atoms superposed (*core*) are selected from the template of an ensemble
  by a short specification (:func:`select_atoms`);
* for every state, transition state and robust intermediate the cell and the medoid draw are chosen
  (:func:`pick_mark_structures`); marks of the core scale are picked within ``r_pick`` of its finer bins;
* states whose representatives are the same conformation are marked as such, the later one naming the earlier.

Nothing is written here; :class:`PickedMark` names the cell and the row, and
:meth:`~tps_cofolding.analysis.ensembles.TerminalEnsemble.write_structure` writes it.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from tps_cofolding.analysis.documents import Consensus, Reading, plain
from tps_cofolding.analysis.ensembles import TerminalEnsemble
from tps_cofolding.analysis.representatives import (
    RepresentativeSettings,
    choose_representative,
    marks_of,
    medoid,
    same_conformations,
)

__all__ = ["STANDARD_RESIDUES", "EnsembleCell", "PickedMark", "atom_sets", "pick_mark_structures", "select_atoms"]

#: The twenty standard amino acids; every other residue counts as ligand.
STANDARD_RESIDUES = frozenset({
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE", "LEU", "LYS", "MET", "PHE", "PRO", "SER",
    "THR", "TRP", "TYR", "VAL",
})

#: A selection of atoms: a keyword (see :func:`select_atoms`), one residue range or several.
AtomSpec = str | tuple[int, int] | Sequence[tuple[int, int]]


def _ranges(spec: Any) -> list[tuple[int, int]]:
    if isinstance(spec, tuple) and len(spec) == 2 and all(isinstance(v, int) for v in spec):
        return [spec]
    return [tuple(r) for r in spec]


def select_atoms(
    spec: AtomSpec,
    keys: Sequence[tuple[str, int, str]],
    residue_names: Mapping[tuple[str, int], str],
    x0: np.ndarray,
    protein_chains: Sequence[str] | None = None,
) -> np.ndarray:
    """Mask of the atoms a specification selects.

    ``keys`` are ``(chain, residue number, atom name)`` of every atom, ``x0`` their coordinates in one
    structure (distances to the ligand are measured there). ``spec`` is one of

    ``"all"``            every atom;
    ``"protein"``        atoms of standard amino acids;
    ``"protein_ca"``     their C-alpha atoms;
    ``"ligand"``         atoms of every other residue;
    ``"near:R"``         protein residues with an atom within ``R`` angstrom of the ligand;
    ``"ligand+near:R"``  the ligand and those residues;
    ``"chains:X,Y"``     every atom of the chains named;
    a residue range ``(first, last)`` or a sequence of ranges: protein atoms of those residues.

    With ``protein_chains`` only the standard amino acids of those chains are protein, and everything else is
    ligand: a complex with an amino acid as a ligand of its own (an aminoacyl-tRNA) or with several numbered
    chains needs it, since residues are otherwise told apart by number alone.
    """
    lig = np.array([residue_names[(c, n)] not in STANDARD_RESIDUES for c, n, _a in keys])
    if protein_chains is not None:
        lig |= np.array([c not in set(protein_chains) for c, _n, _a in keys])
    prot = ~lig
    num = np.array([n for _c, n, _a in keys])

    def near(R: float) -> np.ndarray:
        d = np.min(np.linalg.norm(x0[:, None, :] - x0[lig][None, :, :], axis=2), axis=1)
        res = {(keys[i][0], keys[i][1]) for i in np.flatnonzero(prot & (d <= R))}
        return np.array([(c, n) in res for c, n, _a in keys]) & prot

    if isinstance(spec, str):
        if spec == "all":
            return np.ones(len(keys), dtype=bool)
        if spec == "protein":
            return prot.copy()
        if spec == "protein_ca":
            return np.array([a == "CA" for _c, _n, a in keys]) & prot
        if spec == "ligand":
            return lig.copy()
        if spec.startswith("ligand+near:"):
            return lig | near(float(spec.split(":")[1]))
        if spec.startswith("near:"):
            return near(float(spec.split(":")[1]))
        if spec.startswith("chains:"):
            wanted = set(spec.split(":", 1)[1].split(","))
            return np.array([c in wanted for c, _n, _a in keys])
        raise ValueError(f"unknown atom selection {spec!r}")
    m = np.zeros(len(keys), dtype=bool)
    for a, b in _ranges(spec):
        m |= prot & (num >= a) & (num <= b)
    return m


def atom_sets(ensemble: TerminalEnsemble, focus: AtomSpec, core: AtomSpec,
              protein_chains: Sequence[str] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Columns of the focus and the core atoms of an ensemble; distances are measured in its first structure."""
    idx = ensemble.atom_index()
    keys = list(idx)
    col = np.array([idx[k] for k in keys])
    x0 = ensemble.coords([0])[0][col]
    names = ensemble.residue_names()
    return (col[select_atoms(focus, keys, names, x0, protein_chains)],
            col[select_atoms(core, keys, names, x0, protein_chains)])


@dataclass
class EnsembleCell:
    """One cell whose structures may stand for a mark.

    Attributes
    ----------
    method :
        The method of the cell.
    ensemble :
        Its terminal ensemble.
    xy :
        The position of every row on the plane of the document, in the units of the analysis.
    last_round :
        Rows after this round are not used (the last round the landscape was analysed at).
    run :
        How the cell is named in what identifies a picked row (``None``: its run folder).
    """

    method: str
    ensemble: TerminalEnsemble
    xy: np.ndarray
    last_round: int
    run: str | None = None


@dataclass
class PickedMark:
    """The structure chosen for one mark.

    Attributes
    ----------
    mark :
        The mark as :func:`~tps_cofolding.analysis.representatives.marks_of` gives it.
    cell, row :
        Index of the cell and the row of its ensemble (``None`` when no draw lies within the radius).
    n :
        Number of draws the medoid was sought among.
    medoid_rmsd_median :
        Median RMSD of the medoid to those draws, over the focus atoms.
    same_as, same_max_displacement :
        For a state that is the conformation of an earlier one: the key of that state and the largest
        displacement between the two representatives.
    """

    mark: dict[str, Any]
    cell: int | None = None
    row: int | None = None
    n: int = 0
    medoid_rmsd_median: float | None = None
    same_as: str | None = None
    same_max_displacement: float | None = None

    def to_dict(self, cells: Sequence[EnsembleCell], structure: str | None = None) -> dict[str, Any]:
        """The entry of the mark in a document of structures; ``structure`` is the file it was written to."""
        if self.cell is None:
            return {**self.mark, "n": 0, "why": "no draw within the radius"}
        c = cells[self.cell]
        out = {**self.mark, "cif": structure, "method": c.method, "n": int(self.n),
               "medoid_rmsd_median_A": float(self.medoid_rmsd_median), "ident": c.ensemble.ident(self.row, c.run)}
        if self.same_as is not None:
            out["same_as"], out["same_maxdisp_A"] = self.same_as, float(self.same_max_displacement)
        return out


def pick_mark_structures(
    document: Reading | Consensus | Mapping[str, Any],
    cells: Sequence[EnsembleCell],
    focus: AtomSpec,
    core: AtomSpec,
    settings: RepresentativeSettings = RepresentativeSettings(),
    protein_chains: Sequence[str] | None = None,
) -> list[PickedMark]:
    """The representative structure of every mark of a document.

    For each mark the cell is chosen (independent generation when it holds ``min_iid`` draws within ``r_pick``
    bins, else the cell with the most), then the medoid among its at most ``n_cand`` nearest draws: least summed
    RMSD over the ``focus`` atoms after superposing the ``core`` atoms. The atom columns are taken from the
    ensemble of the first cell chosen (all cells of a target share the atom order). States whose medoids differ
    by less than ``same`` at every focus atom are one conformation. ``protein_chains`` is passed on to
    :func:`select_atoms`. A row whose position on the plane is not finite is never a draw near a mark, which is
    how a caller leaves rows out (:meth:`~tps_cofolding.analysis.ensembles.TerminalEnsemble.finite_rows`).
    """
    doc = plain(document) if isinstance(document, (Reading, Consensus)) else document
    size = ((doc["x"][1] - doc["x"][0]) / doc["nb"], (doc["y"][1] - doc["y"][0]) / doc["nb"])
    cv = doc.get("core_view")
    core_size = ((cv["x"][1] - cv["x"][0]) / cv["nb"], (cv["y"][1] - cv["y"][0]) / cv["nb"]) if cv else size
    allowed = [c.ensemble.round <= c.last_round for c in cells]
    triples = [(c.method, c.xy, ok) for c, ok in zip(cells, allowed)]
    sets: tuple[np.ndarray, np.ndarray] | None = None
    out: list[PickedMark] = []
    medoids: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for mk in marks_of(doc, settings):
        k, near = choose_representative(triples, mk["xy"], core_size if mk.get("scale") == "core" else size, settings)
        if len(near) == 0:
            out.append(PickedMark(mark=mk))
            continue
        ensemble = cells[k].ensemble
        if sets is None:
            sets = atom_sets(ensemble, focus, core, protein_chains)
        X = ensemble.coords(near)
        F, C = X[:, sets[0]], X[:, sets[1]]
        m, D = medoid(F, C)
        out.append(PickedMark(mark=mk, cell=k, row=int(near[m]), n=len(near), medoid_rmsd_median=float(np.median(D[m]))))
        if mk["kind"] == "state":
            medoids[mk["key"]] = (F[m], C[m])
    same = same_conformations(medoids, settings)
    for p in out:
        if p.mark["key"] in same:
            p.same_as, p.same_max_displacement = same[p.mark["key"]]
    return out
