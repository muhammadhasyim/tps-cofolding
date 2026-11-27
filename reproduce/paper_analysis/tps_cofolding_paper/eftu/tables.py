"""What is particular to the EF-Tu study: its Boltz inputs, cells, collective variables, planes and regions.

Five Boltz inputs follow the elongation cycle (:data:`INPUTS`): the protein alone, with GDP, with the GTP
analogue GppNHp, with GppNHp and Phe-tRNA (the ternary complex), and with GDP and the antibiotic aurodox. Each is
sampled by five methods; ``cells.tsv`` beside this module lists the twenty-five cells with the round the paper
analyses them at. All cells bias the same two variables, the C-alpha RMSDs of domain I to the open and to the
compact crystal after superposing domains II and III. The runs store further variables with every sample
(:data:`STORED_CVS`), and each input is analysed on several *planes*, pairs of those variables (:data:`PLANES`):
the biased plane and projections of the same reweighted ensembles. A plane is named ``<input>-<plane>``.

Residues are numbered as in the model's structures (chain A, 1 to 403); the numbering of *Thermus thermophilus*
EF-Tu used in the text of the paper is two higher (:data:`THERMUS_OFFSET`).
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any

import yaml

from tps_cofolding.analysis import INDEPENDENT

__all__ = [
    "AURODOX_BRANCHES",
    "AURODOX_PATH_1",
    "CRYSTAL",
    "DOMAINS",
    "DOMAIN_I",
    "DOMAINS_II_III",
    "ESTER_BOND",
    "INPUTS",
    "INPUT_TITLE",
    "LABEL",
    "METHODS",
    "NUCLEOTIDE",
    "PAPER_PLANES",
    "PLANES",
    "PROTEIN_CHAIN",
    "REGIONS",
    "STORED_CVS",
    "SWITCH_I",
    "THERMUS_OFFSET",
    "EftuCell",
    "EftuRegion",
    "atoms_of",
    "eftu_cells",
    "plane_names",
    "plane_of",
]

#: The Boltz inputs by the short name their products carry -> the target in the index of all cells.
INPUTS: dict[str, str] = {"apo": "eftu_apo", "gdp": "eftu_gdp", "gnp": "eftu_gnp", "ternary": "eftu_ternary",
                          "aurodox": "eftu_aurodox"}
INPUT_TITLE = {"apo": "EF-Tu, protein alone", "gdp": "EF-Tu, GDP, Mg2+", "gnp": "EF-Tu, GppNHp, Mg2+",
               "ternary": "EF-Tu, GppNHp, Mg2+, Phe-tRNA", "aurodox": "EF-Tu, GDP, Mg2+, aurodox"}
METHODS = (INDEPENDENT, "opes_metad", "opes_explore", "composite_metad", "composite_explore")

#: Stored collective variable -> (name in the analysis, factor to angstrom). The state RMSDs are stored in
#: nanometres, the crystal-pose and tRNA RMSDs in angstrom.
STORED_CVS: dict[str, tuple[str, float]] = {
    "rmsd_to_gtp_form": ("dom_1exm", 10.0),       # domain I (1-210) after superposing II-III (211-403), to 1EXM
    "rmsd_to_gdp_form": ("dom_1tui", 10.0),       # the same, to the open GDP form 1TUI
    "rmsd_to_gtp_switch1": ("sw1_1exm", 10.0),    # switch I (45-61) after superposing domain I, to 1EXM
    "rmsd_to_gdp_switch1": ("sw1_1tui", 10.0),    # the same, to 1TUI
    "rmsd_to_apo": ("pocket_1exm", 10.0),         # the 30 residues of the aurodox site after superposing 6-198, to 1EXM
    "rmsd_to_holo": ("pocket_holo", 10.0),        # the same residues, to the aurodox complex 1HA3
    "trna_rmsd_xtal": ("trna_1ttt", 1.0),         # tRNA phosphorus atoms after superposing the protein, to 1TTT
    "acceptor_rmsd_xtal": ("acceptor_1ttt", 1.0),  # acceptor end with the esterified Phe, to 1TTT
    "ligand_rmsd_gnp_xtal": ("lig_gnp", 1.0),     # pose of the nucleotide or the antibiotic against its crystal copy
    "ligand_rmsd_gdp_xtal": ("lig_gdp", 1.0),
    "ligand_rmsd_mau_xtal": ("lig_mau", 1.0),
}
LABEL = {
    "dom_1exm": "domain I, RMSD to compact 1EXM (A)", "dom_1tui": "domain I, RMSD to open 1TUI (A)",
    "sw1_1exm": "switch I, RMSD to 1EXM (A)", "sw1_1tui": "switch I, RMSD to 1TUI (A)",
    "pocket_1exm": "pocket RMSD to 1EXM (A)", "pocket_holo": "pocket RMSD to 1HA3 (A)",
    "trna_1ttt": "tRNA P RMSD to 1TTT (A)", "acceptor_1ttt": "acceptor end, RMSD to 1TTT (A)",
    "lig_gnp": "GppNHp RMSD to its 1EXM pose (A)", "lig_gdp": "GDP RMSD to its crystal pose (A)",
    "lig_mau": "aurodox RMSD to its 1HA3 pose (A)",
}

_COMMON = (("swing", "dom_1tui", "dom_1exm"), ("switch", "sw1_1tui", "sw1_1exm"), ("couple", "dom_1exm", "sw1_1exm"))
#: The planes of each input: (short name, x, y). ``swing`` is the biased plane of every cell.
PLANES: dict[str, tuple[tuple[str, str, str], ...]] = {
    "apo": (*_COMMON, ("pocket", "pocket_1exm", "pocket_holo")),
    "gdp": (*_COMMON, ("pocket", "pocket_1exm", "pocket_holo")),
    "gnp": (*_COMMON, ("pocket", "pocket_1exm", "pocket_holo")),
    "ternary": (*_COMMON, ("trna", "dom_1exm", "trna_1ttt"), ("acceptor", "trna_1ttt", "acceptor_1ttt")),
    "aurodox": (*_COMMON, ("antibiotic", "pocket_holo", "lig_mau")),
}
#: The planes drawn in the paper, one per input with a ligand.
PAPER_PLANES = ("gnp-switch", "ternary-trna", "gdp-couple", "aurodox-antibiotic")

#: Chain of the protein in every input; the tRNA is chain B, the nucleotide C, Mg2+ D, Phe or aurodox E.
PROTEIN_CHAIN = "A"
DOMAIN_I, DOMAINS_II_III, SWITCH_I = (1, 210), (211, 403), (40, 66)
DOMAINS = {"I": (1, 210), "II": (211, 300), "III": (301, 403)}
THERMUS_OFFSET = 2
#: The crystal of the state of each input (the protein alone has none and is set against the compact form).
CRYSTAL = {"apo": "1EXM", "gnp": "1EXM", "ternary": "1TTT", "gdp": "1TUI", "aurodox": "1HA3"}
#: The bond the ternary input constrains between two chains: A76 O3' of the tRNA and the carbonyl carbon of Phe.
ESTER_BOND = (("B", 76, "O3'"), ("E", 1, "C"))

#: The nucleotide of each input: its chemical component and the crystal-pose reference of the sampler below
#: ``xtal_refs/eftu_switch`` of the fetched data.
NUCLEOTIDE = {"gdp": ("GDP", "eftu_gdp_gdp_1TUI.npz"), "gnp": ("GNP", "eftu_gnp_gnp_1EXM.npz"),
              "ternary": ("GNP", "eftu_ternary_gnp_1EXM.npz"), "aurodox": ("GDP", "eftu_aurodox_gdp_1HA3.npz")}

#: Path 1 of the aurodox pose plane, the structures drawn in string order (keys of the landscape document).
AURODOX_PATH_1 = ("S2", "T2-3-0", "S3", "T3-4-0", "S4", "S10", "T4-8-0", "S8", "T7-8-0", "S7")
#: First and last state of paths 2 to 5 of that plane.
AURODOX_BRANCHES = (("S3", "S5"), ("S4", "S1"), ("S4", "S6"), ("S4", "S10"))

_TABLE = resources.files("tps_cofolding_paper.eftu") / "cells.tsv"


def plane_names(inputs: Any = None, only: Any = None) -> list[str]:
    """``<input>-<plane>`` of the inputs given (default: all), optionally of the short plane names ``only``."""
    return [f"{c}-{name}" for c in (inputs or INPUTS) for name, _x, _y in PLANES[c] if only is None or name in only]


def plane_of(name: str) -> tuple[str, str, str, str]:
    """``(input, short name, x, y)`` of the plane called ``<input>-<plane>``."""
    c, short = name.split("-", 1)
    for n, x, y in PLANES[c]:
        if n == short:
            return c, short, x, y
    raise KeyError(f"no plane {name!r}")


def atoms_of(name: str) -> tuple[Any, Any]:
    """The atoms compared (focus) and superposed (core) when a representative structure is chosen on a plane, in
    the grammar of :func:`tps_cofolding.analysis.mark_structures.select_atoms`."""
    short = name.split("-", 1)[1]
    if short == "switch":
        return (SWITCH_I,), (DOMAIN_I,)                 # switch I and its flanks, in the frame of domain I
    if short == "antibiotic":
        return "ligand+near:6", (DOMAIN_I,)
    if short in ("trna", "acceptor"):
        return "chains:B,E", (DOMAINS_II_III,)          # the tRNA and the esterified Phe, in the frame of II-III
    return "protein_ca", (DOMAINS_II_III,)              # the domain arrangement, in the frame of II-III


@dataclass(frozen=True)
class EftuCell:
    """One cell of the study.

    Attributes
    ----------
    target, method :
        As in the index of all cells.
    input :
        The short name of the Boltz input.
    campaign :
        The run definition, relative to the parent of the reproduction inputs.
    analysed_round :
        The last round the paper analyses.
    n_samples :
        Samples in the stored cell file.
    finished_on :
        ``cluster`` or ``cloud``.
    """

    target: str
    method: str
    input: str
    campaign: str
    analysed_round: int
    n_samples: int
    finished_on: str

    @property
    def independent(self) -> bool:
        return self.method == INDEPENDENT


def eftu_cells(reproduce: Path | str) -> list[EftuCell]:
    """The cells of the study: the rows of ``cells.tsv`` joined with ``index.yaml`` in ``reproduce``."""
    index = yaml.safe_load((Path(reproduce) / "index.yaml").read_text(encoding="utf-8"))["cells"]
    campaign = {(c["target"], c["method"]): c["campaign"] for c in index}
    with _TABLE.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader((line for line in fh if not line.startswith("#")), delimiter="\t"))
    return [EftuCell(target=r["target"], method=r["method"], input=r["input"], campaign=campaign[(r["target"], r["method"])],
                     analysed_round=int(r["analysed_round"]), n_samples=int(r["n_samples"]), finished_on=r["finished_on"])
            for r in rows]


@dataclass(frozen=True)
class EftuRegion:
    """A chance the paper quotes for an explicit cut on one variable of an input's independent draws.

    ``low <= value < high`` in angstrom on the variable ``cv`` (a name of the analysis); ``printed`` is the
    chance as the paper prints it, in percent.
    """

    input: str
    name: str
    cv: str
    low: float = float("-inf")
    high: float = float("inf")
    printed: str = ""


#: The explicit cuts behind chances quoted for the EF-Tu inputs.
REGIONS: tuple[EftuRegion, ...] = (
    EftuRegion("gnp", "switch I within 3 A of 1EXM", "sw1_1exm", high=3.0, printed="99.95"),
    EftuRegion("apo", "switch I within 3 A of 1EXM", "sw1_1exm", high=3.0, printed="0.15"),
    EftuRegion("gdp", "switch I within 4 A of 1EXM", "sw1_1exm", high=4.0, printed="0.099"),
    EftuRegion("gdp", "domain I within 10 A of 1TUI", "dom_1tui", high=10.0, printed="0.0009"),
)
