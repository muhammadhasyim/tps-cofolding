"""What is particular to the paper in the comparison of the model with experiment and with its training set.

Residue numbers are those of the model (the input sequence, from 1) unless a name says otherwise; each target
gives the offset to the numbering the paper prints. PDB entries are named by their four-letter code; the files
they are read from are under the ``data`` root of :class:`~tps_cofolding_paper.settings.PaperPaths`.
"""
from __future__ import annotations

import csv
import io
import json
from dataclasses import dataclass, field
from importlib import resources
from typing import Any

__all__ = [
    "CLAMP",
    "CUTOFF",
    "DEPOSITED",
    "DIRECTION",
    "ENSEMBLES",
    "EQUILIBRIA",
    "MEK1",
    "METHODS",
    "P38_POCKETS",
    "P38_SERIES",
    "ROTAMERS",
    "SEED",
    "TYR35",
    "DepositedTarget",
    "EnsembleTarget",
    "basin_map",
    "package_table",
]

#: Structures released before this day count as training data of Boltz-2.
CUTOFF = "2023-06-01"
#: Seed of the bootstrap of the flexibility and of the structures drawn per state for the nearest deposited chain.
SEED = 20261020
#: The methods, in the order the flexibility is evaluated (the order fixes the random numbers each cell sees).
METHODS = ("iid", "opes_metad", "opes_explore", "composite_metad", "composite_explore")


@dataclass(frozen=True)
class EnsembleTarget:
    """A target whose ensemble is set against two crystal structures.

    Attributes
    ----------
    states :
        The two references ``(PDB entry, kind, file)``: kind ``"bm_target"`` is an array file with the crystal in
        the atom order of the model (``x1``, ``atom_mask``) under ``bm_targets``; kind ``"xtal_ref"`` is the
        mmCIF of the entry under ``xtal_refs``, read as C-alpha by residue number of ``chain``.
    core, measured :
        Spans of the rigid core that is superposed, and of the part whose RMSD to the references is recorded.
    offset :
        Printed residue number minus the residue number of the model.
    excluded :
        Per reference, residues that are left out of every readout.
    regions :
        Named cuts on the plane of the campaign, in stored units: ``name -> {"x": [low, high], "y": [low, high]}``
        with ``None`` for an open end.
    pair :
        The two labels whose mean structures are compared with the crystal pair.
    """

    states: tuple[tuple[str, str, str], ...]
    core: tuple[tuple[int, int], ...]
    measured: tuple[tuple[int, int], ...]
    offset: int
    chain: str = "A"
    excluded: dict[str, tuple[int, ...]] = field(default_factory=dict)
    regions: dict[str, dict[str, list[float | None]]] = field(default_factory=dict)
    pair: tuple[str, str] | None = None


#: p38alpha (UniProt = model + 3; the model sequence is residues 4-354 of 1A9U chain A): the C-lobe without the
#: lipid-pocket elements as the core (UniProt 113-188, 203-229, 263-288, 299-323), and the lipid-pocket elements
#: as the measured part (UniProt 189-202 alphaEF/alphaF loop, 230-262 MAPK insert, 289-298 L15).
_P38 = dict(states=(("1A9U", "xtal_ref", "1A9U.cif"), ("3HVC", "xtal_ref", "3HVC.cif")),
            core=((110, 185), (200, 226), (260, 285), (296, 320)), measured=((186, 199), (227, 259), (286, 295)), offset=3)

#: Targets by their name in the index of all cells.
ENSEMBLES: dict[str, EnsembleTarget] = {
    # nucleotide-free EF-Tu (Thermus numbering = model + 2): domains II and III are the core, domain I is measured
    "eftu_cryptic": EnsembleTarget(
        states=(("1EXM", "bm_target", "pilot/cryptic_apo_native_x1.npz"), ("1TUI", "bm_target", "pilot/cryptic_gdp_form_native_x1.npz")),
        core=((211, 403),), measured=((1, 210),), offset=2,
        regions={"compact": {"x": [None, 0.6]}, "half_open": {"x": [0.6, 1.0]}, "open": {"x": [1.3, 1.6], "y": [2.31, 2.39]}},
        pair=("region_compact", "region_open")),
    # Src (chicken c-Src numbering = model + 81): the kinase domain without alphaC and the activation segment is
    # the core. The reference of 2SRC holds phosphotyrosine 527 (model 446) far from its place in the entry.
    "src": EnsembleTarget(
        states=(("2SRC", "bm_target", "pilot/kinase_dfg_in_native_x1.npz"), ("1Y57", "bm_target", "pilot/kinase_dfg_out_native_x1.npz")),
        core=((186, 220), (241, 320), (354, 440)), measured=((221, 240), (321, 353)), offset=81,
        excluded={"2SRC": (446,)}),
    "p38a_4fpp": EnsembleTarget(**_P38, pair=("basin1", "basin2")),
    "p38a_sb203580_4fpp": EnsembleTarget(**_P38, regions={"swap": {"x": [None, 3.0]}}),
    "p38a_apo": EnsembleTarget(**_P38),
    "p38a_sb203580": EnsembleTarget(**_P38),
}

#: Src, release of the SH3-SH2 clamp: the parts whose C-alpha RMSD to 2SRC is taken after superposing the kinase
#: core (c-Src SH3 84-145, SH2 146-247, SH2-kinase linker 248-259), the thresholds in angstrom, the parts that make
#: the clamp, and the threshold the paper quotes.
CLAMP = {"target": "src", "reference": "2SRC", "elements": {"SH3": ((3, 64),), "SH2": ((65, 166),), "linker": ((167, 178),)},
         "thresholds": (3.0, 5.0, 10.0), "clamp": ("SH3", "SH2"), "quoted": 5.0}

#: Src, direction of the fluctuations: the parts compared with the change from 2SRC to 1Y57, and the seed of the
#: directions drawn at random.
DIRECTION = {"target": "src", "seed": 0,
             "parts": {"alphaC and activation segment": ((221, 240), (321, 353)), "alphaC (model 221-240)": ((221, 240),),
                       "activation segment (model 321-353)": ((321, 353),)}}


@dataclass(frozen=True)
class DepositedTarget:
    """A target whose states are looked for among deposited structures.

    Attributes
    ----------
    core, elements :
        The core that is superposed and the named parts that are compared.
    states :
        ``name -> label`` of the moments of the cell of independent generation.
    min_identity :
        Sequence identity to the model asked of the search.
    max_chains :
        Copies of one entity that are read from an entry.
    n_per_state :
        Structures per state that are compared one by one (all when a state has fewer).
    """

    core: tuple[tuple[int, int], ...]
    elements: dict[str, tuple[tuple[int, int], ...]]
    states: dict[str, str]
    n_per_state: int
    min_identity: float = 0.5
    max_chains: int = 3


DEPOSITED: dict[str, DepositedTarget] = {
    "eftu_cryptic": DepositedTarget(core=((211, 403),), elements={"domain_I": ((1, 210),)}, n_per_state=400,
                                    states={"compact": "region_compact", "half_open": "region_half_open", "open": "region_open"}),
    # for Src the paper read one chain of every entity
    "src": DepositedTarget(core=((186, 220), (241, 320), (354, 440)), n_per_state=200, max_chains=1,
                           elements={"alphaC_Aloop": ((221, 240), (321, 353)), "SH3": ((3, 64),), "SH2": ((65, 166),),
                                     "linker": ((167, 178),), "C_tail": ((440, 452),)},
                           states={"basin1": "basin1"}),
}

#: p38alpha with one or two ligands: the crystal poses of 4-FPP (chemical component GG5) at the ATP site (copy B)
#: and in the lipid pocket (copy C) of 2P5A, and SB203580 (SB2) with the protein of 1A9U, all under ``xtal_refs``;
#: the radius around a crystal ligand whose residues give the superposition, and the RMSD below which a pose
#: counts as the crystal pose.
P38_POCKETS = {
    "targets": ("p38a_4fpp", "p38a_sb203580_4fpp"),
    "copy_B": ("twosite_p38_gg5", "reference_copy_B.npz"), "copy_C": ("twosite_p38_gg5", "reference_copy_C.npz"),
    "sb203580_complex": ("mdd_1a9u_sb2", "native_live.cif"), "sb203580_reference": ("mdd_1a9u_sb2", "reference.npz"),
    "ligands": ("GG5", "SB2"), "radius": 8.0, "pose_within": 2.0,
}
#: SB203580 and the pyridinylimidazoles of its series at the ATP site (SB203580, SB216995, SB239063, SB220025).
P38_SERIES = ("SB2", "SB6", "SB0", "SB4")

#: Side-chain rotamers read off generated structures: the residue of the model, the wells of chi1 in degrees
#: (0 to 360) and, for a two-valued reading, the magnitude of chi1 (-180 to 180) above which the side chain counts
#: as flipped. Trp197 is the lid of the lipid pocket of p38alpha, Tyr35 the gate of its ATP site.
ROTAMERS = {
    "Trp197": {"residue": 194, "flipped_above": 130.0, "targets": ("p38a_4fpp", "p38a_sb203580_4fpp")},
    "Tyr35": {"residue": 32, "wells": {"g+ (closed)": (30.0, 120.0), "trans": (120.0, 240.0), "g- (open)": (240.0, 330.0)},
              "targets": ("p38a_apo",)},
}

#: Census of the Tyr35 gate over deposited chains of human p38alpha (UniProt Q16539): closed when the hydroxyl lies
#: within this distance of its position in 1A9U; the experimental methods counted; and the classes of chains that
#: hold no small molecule in the ATP site or in the lipid pocket.
TYR35 = {"closed_within": 5.0, "methods": ("X-RAY DIFFRACTION", "ELECTRON MICROSCOPY"),
         "both_pockets_empty": ("strict_apo", "apo_ATP_with_protein_peptide_partner")}

#: MAP2K1 with FZC: is the second pose held by a training structure? The representative structures of the two
#: states, the ligand and the atoms of its 3-aminocyclohexyl ring with the amine, the list of training systems
#: similar to 7XLP (Runs N' Poses) under ``sucos_refs``, the radius that defines the pocket, the distance within
#: which a polar atom fills the site of an amine, the sequence identity (percent) above which a protein is MEK1,
#: and the nucleotides.
MEK1 = {
    "landscape": "mek1", "states": ("S1", "S2"), "ligand": "FZC", "ring": ("C19", "C20", "C21", "C22", "C23", "C25", "N24"),
    "amine": "N24", "neighbours": "7xlp__1__1.A__1.B.rnp_neighbours.csv", "pocket_radius": 10.0, "site_within": 1.5,
    "mek1_identity": 90.0, "nucleotides": ("ATP", "ADP", "ANP", "ACP", "AGS", "AMP"), "min_tm": 0.3, "min_heavy": 4,
    "crystal": "7XLP", "sibling": "7XNC", "ribose_atom": "O3'",
}

#: Measured equilibria set against the model (the table of measured equilibria of the paper). Per row: the
#: measurements with what they report, the region of the model that contains the state, and the model's own rare
#: state. ``printed`` are the values the paper prints.
EQUILIBRIA: tuple[dict[str, Any], ...] = (
    {"system": "chignolin", "state": "unfolded",
     "measurements": [{"kind": "two_state", "enthalpy_kcal_per_mol": 4.92, "entropy_cal_per_mol_K": 16.0, "temperature_K": 300.0,
                       "source": "circular-dichroism melt, two-state fit (Kuhrova et al. 2012)", "printed": 0.21}],
     "region": {"kind": "outside_basin", "landscape": "chignolin_iid", "state": 1, "printed_chance": "0.0025%", "printed": 10.6},
     "own": {"kind": "state_F", "landscape": "chignolin_iid", "state": 2, "name": "frayed hairpin", "printed": 12.1}},
    {"system": "Src", "state": "clamp released",
     "measurements": [{"kind": "population", "p_ground": 0.82, "source": "Hck SAXS, 10 C (Yang et al. 2010)", "printed": 1.5},
                      {"kind": "population", "p_ground": 0.75, "source": "Hck SAXS (Huang et al. 2020)", "printed": 1.1},
                      {"kind": "cycle", "k_d_uM": 3.42, "k_act_uM": 22.4, "bound": "upper",
                       "source": "VSL12 activation cycle, 25 C (Moroco et al. 2014)", "printed": 1.7}],
     "region": {"kind": "clamp", "printed_chance": "0.081%", "printed": 7.1},
     "own": {"kind": "none", "name": "none (one funnel)"}},
    {"system": "EF-Tu.GDP", "state": "open form",
     "measurements": [{"kind": "ground", "source": "smFRET, E. coli (Johansen et al. 2018): the observed state", "printed": 0.0}],
     "region": {"kind": "region", "target": "eftu_gdp", "name": "open form", "printed_chance": "0.0009%", "printed": 11.6},
     "own": {"kind": "region_ratio", "target": "eftu_gdp", "name": "closed switch", "against": "hairpin state 1",
             "label": "closed switch", "printed": 6.4}},
)


def package_table(name: str) -> list[dict[str, str]]:
    """Rows of a tab-separated table shipped with this package (lines starting with ``#`` are comments)."""
    text = resources.files(__package__).joinpath(name).read_text(encoding="utf-8")
    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.startswith("#")]
    return list(csv.DictReader(io.StringIO("\n".join(lines)), delimiter="\t"))


def basin_map(stored_target: str) -> dict[str, Any] | None:
    """The grid of basin labels of a target on the plane of its campaign, as it stood when the ensembles were
    set against the crystals: ``cv_x``, ``cv_y``, the ranges ``x`` and ``y`` in stored units, ``nb`` bins a side
    and ``labels[i][j]`` (0 outside every basin). ``None`` for a target without one."""
    maps = json.loads(resources.files(__package__).joinpath("basin_maps.json").read_text(encoding="utf-8"))
    return maps.get(stored_target)
