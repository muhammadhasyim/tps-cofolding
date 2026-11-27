"""The targets of the paper's landscapes and their cells.

The cells of a target and their campaigns come from the index of all cells (``index.yaml`` of the reproduction
inputs). What the index does not say is in ``cells.tsv`` beside this module: which cells went into the landscapes,
under which names their products were stored, where each run sits below the root of the archived run outputs,
and the last round analysed. Three things are true of the paper only:

* **p38alpha with SB203580** (``p38a_sb203580``): its two OPES cells are the reruns without the occupancy freeze
  (the first runs froze the bias at round 35 and collapsed). They are the OPES cells of the index; the stored
  products carry them as ``opes_metad_nofreeze`` and ``opes_explore_nofreeze``.
* **The Runs N' Poses complexes** have one cell each (Composite MetaD with the exact similarity score) and are
  drawn on the plane (similarity to the training poses, ligand RMSD to the crystal) read from the dump by name,
  whatever plane their campaign biases; they are weighted by self-normalised importance sampling on the
  untempered replica, and samples off the plane are dropped.
* **Independent draws read alone** are given the support of a single draw: their rare regions hold few but
  unbiased samples (:data:`INDEPENDENT_ALONE`).

Collective variables stored in nanometres are analysed in angstrom (:func:`scale`).
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

import yaml

from tps_cofolding.analysis import INDEPENDENT

__all__ = [
    "INDEPENDENT_ALONE",
    "NM_CVS",
    "RNP_PLANE",
    "PaperCell",
    "PaperTarget",
    "paper_cells",
    "paper_targets",
    "scale",
]

#: Collective variables that the runs store in nanometres; every other one is used as stored.
NM_CVS = frozenset({
    "ligand_pocket_dist", "rmsd_to_dfg_in", "rmsd_to_dfg_out", "rmsd_to_apo", "rg", "rmsd_to_lipid_open",
    "rmsd_to_atp_holo", "rmsd_to_state1", "rmsd_to_state2",
})
#: The plane of the Runs N' Poses complexes: similarity to the training poses, ligand RMSD to the crystal.
RNP_PLANE = ("sucos_shape_pocket_qcov", "ligand_rmsd_xtal")
#: Thresholds of the reading of the independent draws alone: support and state at the level of single draws.
INDEPENDENT_ALONE = {"min_ess": 0.3, "min_state_ess": 3.0}

_TABLE = resources.files("tps_cofolding_paper.landscapes") / "cells.tsv"


def scale(cv: str) -> float:
    """Factor from the stored unit of a collective variable to the unit it is analysed in (nm to angstrom)."""
    return 10.0 if cv in NM_CVS else 1.0


@dataclass(frozen=True)
class PaperCell:
    """One cell of a landscape of the paper.

    Attributes
    ----------
    target, method :
        As in the index of all cells.
    campaign :
        The run definition, relative to the parent of the reproduction inputs.
    stored_target, stored_method :
        The names the stored products carry.
    archived_run :
        The run folder below the root of the archived run outputs.
    analysed_round :
        The last round the paper's landscapes use.
    n_samples :
        Samples in the stored cell file.
    """

    target: str
    method: str
    campaign: str
    stored_target: str
    stored_method: str
    archived_run: str
    analysed_round: int
    n_samples: int

    @property
    def independent(self) -> bool:
        """Whether the cell is independent generation."""
        return self.method == INDEPENDENT


@dataclass(frozen=True)
class PaperTarget:
    """A target with its cells and what is particular to it.

    Attributes
    ----------
    name, stored_name :
        The target in the index, and the name its stored products carry.
    cells :
        Its cells, in the order of the index.
    plane :
        The two collective variables of its plane when they are not the campaign's (``None``: the campaign's).
    single_method :
        Whether one method alone sampled it (then its reading is the reference of the consensus).
    """

    name: str
    stored_name: str
    cells: tuple[PaperCell, ...]
    plane: tuple[str, str] | None = None

    @property
    def single_method(self) -> bool:
        return len(self.cells) == 1

    def cell(self, method: str) -> PaperCell:
        """The cell of ``method`` (the label of the index or the stored one)."""
        for c in self.cells:
            if method in (c.method, c.stored_method):
                return c
        raise KeyError(f"{self.name} has no cell {method!r}")


def _rows() -> list[dict[str, str]]:
    with _TABLE.open(encoding="utf-8") as fh:
        return list(csv.DictReader((line for line in fh if not line.startswith("#")), delimiter="\t"))


def paper_cells(reproduce: Path | str) -> list[PaperCell]:
    """The cells of the paper's landscapes: the rows of ``cells.tsv`` joined with ``index.yaml`` in ``reproduce``.

    Every row of the table must be a cell of the index (its campaign is taken from there).
    """
    index = yaml.safe_load((Path(reproduce) / "index.yaml").read_text(encoding="utf-8"))["cells"]
    campaign = {(c["target"], c["method"]): c["campaign"] for c in index}
    out = []
    for r in _rows():
        key = (r["target"], r["method"])
        if key not in campaign:
            raise KeyError(f"cell {key} of the landscape table is not in the index")
        out.append(PaperCell(target=r["target"], method=r["method"], campaign=campaign[key],
                             stored_target=r["stored_target"], stored_method=r["stored_method"],
                             archived_run=r["archived_run"], analysed_round=int(r["analysed_round"]),
                             n_samples=int(r["n_samples"])))
    return out


def paper_targets(reproduce: Path | str) -> dict[str, PaperTarget]:
    """The targets of the paper's landscapes by name, in the order of the table."""
    by_target: dict[str, list[PaperCell]] = {}
    for c in paper_cells(reproduce):
        by_target.setdefault(c.target, []).append(c)
    return {t: PaperTarget(name=t, stored_name=cells[0].stored_target, cells=tuple(cells),
                           plane=RNP_PLANE if t.startswith("rnp_") else None)
            for t, cells in by_target.items()}
