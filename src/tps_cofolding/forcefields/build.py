"""From a model structure to an OpenMM system with every atom the force field needs.

A model structure holds heavy atoms only, and it holds them as the model's input names them: the C-terminal
carboxylate lacks one oxygen, a 5'-terminal nucleotide has a phosphate with two oxygens, an aminoacyl-tRNA is
written as an RNA chain and a separate phenylalanine. :func:`build_system` repairs these, adds hydrogens, adds the
small molecules with their GAFF parameters, checks that every bond and angle of the topology has parameters, and
relaxes the hydrogens with every heavy atom held where the model put it. It also returns the map from the model's
heavy atoms to the atoms of the system, which is what lets a collective variable of the model be evaluated on the
coordinates of the force field.

OpenMM is imported inside the functions.
"""
from __future__ import annotations

import copy
import hashlib
import json
import random
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from tps_cofolding.forcefields._optional import MissingForceFieldDependency, require
from tps_cofolding.forcefields.amber import (
    IONS,
    PROTEIN,
    AmberInputs,
    AmberParameterError,
    ChemistryValidationError,
    force_field,
    is_polypeptide_chain,
    is_rna_chain,
    ligand_molecules,
    platform as openmm_platform,
    polypeptide_chain_ids,
    read_ligand_template,
    small_molecule_residues,
    system_generator,
)

#: "protein": polypeptide chains only. "assembly": everything in the structure (RNA, ions, small molecules); a
#: component that cannot be parameterized is an error. "protein_fallback": the assembly if it can be built, else
#: the polypeptide alone, with the reason recorded.
SCOPES = ("protein", "assembly", "protein_fallback")
RNA_5P_MODES = ("monophosphate", "hydroxyl_5p", "unrepaired_fail")
PHE_ESTER_MODES = ("nh3", "nh2", "unrepaired_fail", "require_ab_initio_resp")
ESTER_RESIDUES = ("A3_PHE_NH3", "A3_PHE_NH2")

#: force group of each kind of force (5: anything else)
FORCE_GROUPS = {
    "HarmonicBondForce": 1,
    "HarmonicAngleForce": 2,
    "PeriodicTorsionForce": 3,
    "NonbondedForce": 4,
    "GBSAOBCForce": 6,
    "CustomGBForce": 6,
    "CMMotionRemover": 0,
}


@dataclass
class AmberSystem:
    """A model structure as the force field sees it.

    Attributes
    ----------
    model
        OpenMM ``Modeller`` (topology and starting positions) with hydrogens and repairs.
    system, context, integrator
        The OpenMM system (heavy atoms massless), and a context that holds the positions after the hydrogens were
        relaxed. The integrator is kept because the context needs it alive.
    heavy
        Indices of the heavy atoms of the system.
    source_map
        Model atom index -> system atom index, for every model heavy atom that the system has.
    protein_rows, ligand_rows
        Rows of the model structure that belong to the polypeptide, and heavy-atom rows of everything else (of the
        scored ligand alone when one was named).
    n_before_last_ligand
        Number of system atoms that precede the last small molecule added (its environment).
    ligand_in_force_field
        Whether anything beyond the polypeptide is in the force field.
    ligand_error
        With ``scope="protein_fallback"``: why the assembly could not be built, else None.
    preparation
        What was repaired: ``repairs``, ``removed_source_atoms``, ``added_repair_heavy_atoms``,
        ``added_cross_bonds``, ``has_rna``, ``has_ions``, ``has_phe_ester``.
    completeness
        Result of :func:`validate_system_completeness`.
    """

    model: Any
    system: Any
    context: Any
    integrator: Any
    nonbonded: Any
    has_implicit_solvent: bool
    heavy: np.ndarray
    source_map: dict[int, int]
    xyz: np.ndarray
    protein_rows: np.ndarray
    ligand_rows: np.ndarray
    n_before_last_ligand: int
    ligand_in_force_field: bool
    ligand_error: str | None
    scope: str
    solvent: str
    nucleotide_state: str
    rna_5p_mode: str
    phe_ester_mode: str
    preparation: dict
    ligand_records: list = field(default_factory=list)
    completeness: dict = field(default_factory=dict)
    max_heavy_drift: float = 0.0


def add_c_terminal_oxt(topology, pos: np.ndarray):
    """Add the terminal OXT that model structures omit, on every polypeptide chain.

    The oxygen is the mirror image of O through the CA-C axis, so it lies in the plane of CA, C and O.
    ``pos`` (n, 3) in any length unit; returns the new topology and positions.
    """
    app = require("openmm.app")
    new = app.Topology()
    out: list[np.ndarray] = []
    amap = {}
    for chain in topology.chains():
        residues = list(chain.residues())
        nc = new.addChain(chain.id)
        is_poly = is_polypeptide_chain(chain) or (len(residues) == 1 and residues[0].name in PROTEIN and chain.id == "A")
        for r in residues:
            nr = new.addResidue(r.name, nc, r.id)
            names = {a.name: a for a in r.atoms()}
            for a in r.atoms():
                amap[a] = new.addAtom(a.name, a.element, nr)
                out.append(pos[a.index])
            if is_poly and r is residues[-1] and "OXT" not in names and {"CA", "C", "O"} <= set(names):
                ca, c, o = (pos[names[k].index] for k in ("CA", "C", "O"))
                axis = (c - ca) / np.linalg.norm(c - ca)
                v = o - c
                oxt = c + 2 * np.dot(v, axis) * axis - v
                new.addBond(amap[names["C"]], new.addAtom("OXT", app.element.oxygen, nr))
                out.append(oxt)
    for b in topology.bonds():
        if b[0] in amap and b[1] in amap:
            new.addBond(amap[b[0]], amap[b[1]])
    return new, np.array(out)


@lru_cache(maxsize=8)
def read_template(structure: str):
    """Topology of a model mmCIF, the rows of its polypeptide atoms, the heavy-atom rows of everything else, and
    the residue name of every atom."""
    app = require("openmm.app")
    pdbx = app.PDBxFile(str(structure))
    poly_chains = polypeptide_chain_ids(pdbx.topology)
    atoms = list(pdbx.topology.atoms())
    prot = np.array([a.index for a in atoms if a.residue.chain.id in poly_chains and a.residue.name in PROTEIN], dtype=int)
    lig = np.array(
        [a.index for a in atoms if not (a.residue.chain.id in poly_chains and a.residue.name in PROTEIN)
         and a.element is not None and a.element.symbol != "H"],
        dtype=int,
    )
    names = np.array([a.residue.name for a in atoms])
    return pdbx.topology, prot, lig, names


def validate_system_completeness(topology, system, *, inputs: AmberInputs = AmberInputs()) -> dict:
    """Check that the system has parameters for all of the topology, and fingerprint the parameters.

    Raises :class:`AmberParameterError` if a bond or an angle of the topology has no harmonic term with a positive
    force constant, if the net charge of the system or of a chain is not an integer (within 0.001 e), or if the
    aminoacyl ester bond carries no torsion term. Returns the net charge, the charge of each chain, the numbers of
    particles, bonds, angles and torsions, and ``parameter_sha256``, a digest of these numbers, of every charge
    rounded to 0.0001 e, of the RNA residue files in use, of the angle parameters around the ester, and of the
    implicit-solvent forces present.
    """
    mm = require("openmm")
    unit = mm.unit
    KJ = unit.kilojoule_per_mole
    bf = next((f for f in system.getForces() if isinstance(f, mm.HarmonicBondForce)), None)
    af = next((f for f in system.getForces() if isinstance(f, mm.HarmonicAngleForce)), None)
    tf = next((f for f in system.getForces() if isinstance(f, mm.PeriodicTorsionForce)), None)
    nb = next((f for f in system.getForces() if isinstance(f, mm.NonbondedForce)), None)
    if bf is None or af is None or nb is None:
        raise AmberParameterError("System lacks HarmonicBondForce, HarmonicAngleForce, or NonbondedForce")

    atoms = list(topology.atoms())
    bond_map = {}
    for k in range(bf.getNumBonds()):
        a, b, r0, kk = bf.getBondParameters(k)
        k_val = kk.value_in_unit(KJ / unit.nanometer**2)
        if k_val > 0:
            bond_map[(min(a, b), max(a, b))] = (
                round(r0.value_in_unit(unit.nanometer), 6),
                round(k_val, 3),
            )
    missing_bonds = []
    adj: dict[int, list[int]] = {a.index: [] for a in atoms}
    for a, b in topology.bonds():
        pair = (min(a.index, b.index), max(a.index, b.index))
        adj[a.index].append(b.index)
        adj[b.index].append(a.index)
        if pair not in bond_map:
            missing_bonds.append(
                f"{a.residue.chain.id}:{a.residue.name}{a.residue.id}.{a.name}--"
                f"{b.residue.chain.id}:{b.residue.name}{b.residue.id}.{b.name}"
            )
    if missing_bonds:
        raise AmberParameterError(f"Unparameterized topological bonds ({len(missing_bonds)}): {missing_bonds[:5]}")

    angle_set = set()
    for k in range(af.getNumAngles()):
        a, b, c, _t0, kk = af.getAngleParameters(k)
        if kk.value_in_unit(KJ / unit.radian**2) > 0:
            angle_set.add((min(a, c), b, max(a, c)))
    missing_angles = []
    for b_idx, nbrs in adj.items():
        for i in range(len(nbrs)):
            for j in range(i + 1, len(nbrs)):
                tri = (min(nbrs[i], nbrs[j]), b_idx, max(nbrs[i], nbrs[j]))
                if tri not in angle_set:
                    a1, a2, a3 = atoms[tri[0]], atoms[tri[1]], atoms[tri[2]]
                    missing_angles.append(
                        f"{a1.residue.name}{a1.residue.id}.{a1.name}-"
                        f"{a2.residue.name}{a2.residue.id}.{a2.name}-"
                        f"{a3.residue.name}{a3.residue.id}.{a3.name}"
                    )
    if missing_angles:
        raise AmberParameterError(f"Unparameterized topological angles ({len(missing_angles)}): {missing_angles[:5]}")

    charges = [nb.getParticleParameters(i)[0].value_in_unit(unit.elementary_charge) for i in range(nb.getNumParticles())]
    net_q = float(sum(charges))
    if abs(net_q - round(net_q)) > 1e-3:
        raise AmberParameterError(f"Non-integral system net charge: {net_q:.6f} e")

    chain_charges: dict[str, float] = {}
    for ch in topology.chains():
        cq = sum(charges[a.index] for r in ch.residues() for a in r.atoms())
        chain_charges[ch.id] = round(chain_charges.get(ch.id, 0.0) + float(cq), 4)
    for ch_id, cq in chain_charges.items():
        if abs(cq - round(cq)) > 1e-3:
            raise AmberParameterError(f"Non-integral net charge on chain {ch_id}: {cq:.6f} e")

    # the aminoacyl ester bond must carry torsion terms
    ester_residues = [r for r in topology.residues() if r.name in ESTER_RESIDUES]
    if ester_residues and tf is not None:
        r_est = ester_residues[0]
        by_nm = {a.name: a.index for a in r_est.atoms()}
        o3_i, c_i = by_nm["O3'"], by_nm["PHE_C"]
        ester_torsions = 0
        for k in range(tf.getNumTorsions()):
            _p1, p2, p3, _p4, _per, _ph, kk = tf.getTorsionParameters(k)
            if {p2, p3} == {o3_i, c_i} and kk.value_in_unit(KJ) > 0:
                ester_torsions += 1
        if ester_torsions == 0:
            raise AmberParameterError("Missing PeriodicTorsionForce terms across O3'--PHE_C aminoacyl ester bond")

    def digest(path: Path | None) -> str:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest() if path is not None and Path(path).is_file() else ""

    fp_payload: dict = {
        "n_particles": system.getNumParticles(),
        "n_bonds": bf.getNumBonds(),
        "n_angles": af.getNumAngles(),
        "n_torsions": tf.getNumTorsions() if tf is not None else 0,
        "net_charge": int(round(net_q)),
        "chain_charges": chain_charges,
        "charges_round4": [round(q, 4) for q in charges],
    }
    if [r for r in topology.residues() if r.name in ("G5P", "A5P", "C5P", "U5P")]:
        fp_payload["rna_5p_monophosphate_xml_sha256"] = digest(inputs.rna_5p_monophosphate)
    if ester_residues:
        fp_payload["phe_trna_ester_xml_sha256"] = digest(inputs.phe_trna_ester)
        est_atom_indices = {a.index for r in ester_residues for a in r.atoms()}
        est_angles = []
        for k in range(af.getNumAngles()):
            _a_i, b_i, _c_i, t0, kk = af.getAngleParameters(k)
            if b_i in est_atom_indices:
                est_angles.append((
                    round(t0.value_in_unit(unit.radian), 6),
                    round(kk.value_in_unit(KJ / unit.radian**2), 3),
                ))
        fp_payload["ester_angle_params"] = sorted(est_angles)
    gb_forces = sorted(
        type(f).__name__ for f in system.getForces() if type(f).__name__ in ("GBSAOBCForce", "CustomGBForce")
    )
    if gb_forces:
        fp_payload["implicit_solvent_forces"] = gb_forces
    param_sha256 = hashlib.sha256(json.dumps(fp_payload, sort_keys=True).encode()).hexdigest()
    return {
        "net_charge": int(round(net_q)),
        "chain_charges": chain_charges,
        "n_particles": system.getNumParticles(),
        "n_bonds": bf.getNumBonds(),
        "n_angles": af.getNumAngles(),
        "n_torsions": tf.getNumTorsions() if tf is not None else 0,
        "parameter_sha256": param_sha256,
    }


def _add_hydrogens(modeller, *args, **kwargs) -> None:
    """``Modeller.addHydrogens`` with Python's random generator seeded to 0 for the call (and restored after), so
    that the same structure always gets the same hydrogens."""
    state = random.getstate()
    random.seed(0)
    try:
        modeller.addHydrogens(*args, **kwargs)
    finally:
        random.setstate(state)


def build_biopolymer_modeller(topology, xyz: np.ndarray, *, scope: str, platform: str,
                              inputs: AmberInputs = AmberInputs(), rna_5p_mode: str = "monophosphate",
                              phe_ester_mode: str = "nh3", max_ester_bond: float = 2.0,
                              allow_strained_ester: bool = False):
    """Polypeptide (and, with ``scope="assembly"``, RNA, esterified phenylalanine and ions) with hydrogens.

    ``topology`` and ``xyz`` (n, 3) Å are those of the model structure. Returns the ``Modeller`` and a dictionary
    with the list of repairs and ``source_to_openmm_heavy``, the map from model atom index to modeller atom index.

    Repairs
    -------
    * every polypeptide chain gets its terminal OXT (:func:`add_c_terminal_oxt`) and hydrogens; histidines follow
      ``inputs.histidine_variants`` when given;
    * the first nucleotide of the first RNA chain: with ``rna_5p_mode="monophosphate"`` its phosphate gets the
      third oxygen OP3 (1.60 Å from P, opposite the mean of the three other P-O directions) and its hydrogen (the
      residue becomes ``<base>5P``); with ``"hydroxyl_5p"`` the phosphate is removed and O5' keeps a hydrogen;
    * a single phenylalanine beside the RNA is joined to the last nucleotide through O3'-C (one residue,
      ``A3_PHE_NH3`` with ``phe_ester_mode="nh3"``, ``A3_PHE_NH2`` with ``"nh2"``), losing its OXT. The two atoms
      must be within ``max_ester_bond`` Å in the model structure unless ``allow_strained_ester`` is set;
    * monatomic ions are copied.
    """
    app = require("openmm.app")
    unit = require("openmm").unit
    if scope not in ("protein", "assembly"):
        raise ValueError(f"Unsupported scope={scope!r}; choose 'protein' or 'assembly'")
    plat, _props = openmm_platform(platform)
    if platform == "CPU":
        plat.setPropertyDefaultValue("Threads", "1")
    xyz_nm = xyz * 0.1
    poly_chains = polypeptide_chain_ids(topology)

    # 1. polypeptide chains: terminal OXT, hydrogens, histidine variants
    prot_mod = app.Modeller(topology, xyz_nm * unit.nanometer)
    prot_mod.delete([a for a in prot_mod.topology.atoms() if a.residue.chain.id not in poly_chains])
    ptop, ppos = add_c_terminal_oxt(prot_mod.topology, np.array(prot_mod.positions.value_in_unit(unit.nanometer)))
    prot_mod = app.Modeller(ptop, ppos * unit.nanometer)

    p_residues = list(prot_mod.topology.residues())
    variants = None
    if inputs.histidine_variants is not None:
        his = {r.id for r in p_residues if r.name == "HIS"}
        if his != set(inputs.histidine_variants):
            raise ChemistryValidationError(
                f"histidine variants are given for residues {sorted(inputs.histidine_variants)} but the polypeptide "
                f"has histidines at {sorted(his)}"
            )
        variants = [inputs.histidine_variants.get(r.id) if r.name == "HIS" else None for r in p_residues]
    _add_hydrogens(prot_mod, force_field(), platform=plat, variants=variants)

    repairs = ["add_protein_c_terminal_oxt"]
    removed_source_atoms: list[str] = []
    added_repair_heavy_atoms = [
        f"{ch.id}:{r.name}{r.id}.OXT"
        for ch in prot_mod.topology.chains()
        for r in list(ch.residues())[-1:]
        if any(a.name == "OXT" for a in r.atoms())
    ]
    added_cross_bonds: list[str] = []

    if scope == "protein":
        source_map = {}
        prep_lookup = {
            (a.residue.chain.id, a.residue.id, a.name): a.index
            for a in prot_mod.topology.atoms()
            if a.element.symbol != "H"
        }
        for a in topology.atoms():
            if a.residue.chain.id in poly_chains and a.element.symbol != "H":
                source_map[a.index] = prep_lookup[(a.residue.chain.id, a.residue.id, a.name)]
        return prot_mod, {
            "repairs": repairs,
            "removed_source_atoms": removed_source_atoms,
            "added_repair_heavy_atoms": added_repair_heavy_atoms,
            "added_cross_bonds": added_cross_bonds,
            "source_to_openmm_heavy": source_map,
            "has_rna": False,
            "has_ions": False,
            "has_phe_ester": False,
        }

    # 2. RNA chains, an esterified phenylalanine, ions
    rna_chains = [ch for ch in topology.chains() if is_rna_chain(ch)]
    phe_chains = [
        ch for ch in topology.chains()
        if ch.id not in poly_chains and len(list(ch.residues())) == 1 and list(ch.residues())[0].name == "PHE"
    ]
    ion_residues = [r for r in topology.residues() if r.name in IONS]

    has_rna = len(rna_chains) > 0
    has_phe_ester = has_rna and len(phe_chains) > 0
    phe_res_id = list(phe_chains[0].residues())[0].id if has_phe_ester else None

    if has_rna:
        first_rna_res = list(rna_chains[0].residues())[0]
        g1_chain_id, g1_res_id, g1_res_name = rna_chains[0].id, first_rna_res.id, first_rna_res.name
        if rna_5p_mode == "unrepaired_fail":
            raise AmberParameterError(
                f"5'-terminal RNA residue {g1_chain_id}:{g1_res_name}{g1_res_id} has P, OP1, OP2 without OP3; "
                "unrepaired topology fails closed"
            )
        if has_phe_ester:
            last_rna_res = list(rna_chains[0].residues())[-1]
            phe_res_src = list(phe_chains[0].residues())[0]
            link = (f"{rna_chains[0].id}:{last_rna_res.name}{last_rna_res.id}.O3'",
                    f"{phe_chains[0].id}:PHE{phe_res_src.id}.C")
            if phe_ester_mode == "unrepaired_fail":
                raise AmberParameterError(
                    f"3'-aminoacyl-tRNA residue {phe_chains[0].id}:PHE{phe_res_src.id} retains free-acid OXT and lacks "
                    f"an explicit {link[0]}--{link[1]} cross-residue bond in the model structure; unrepaired topology "
                    "fails closed"
                )
            if phe_ester_mode == "require_ab_initio_resp":
                raise AmberParameterError(
                    "Strict ab-initio HF/6-31G* multi-conformer RESP charges were requested for the 3'-O-Phe "
                    "ester, and no such parameters are provided; use phe_ester_mode='nh3' or 'nh2' "
                    "(capped-fragment AM1-BCC + parm10.dat ester parameters)"
                )
            if phe_ester_mode not in ("nh3", "nh2"):
                raise AmberParameterError(f"Unsupported phe_ester_mode={phe_ester_mode!r}")
            a76_src_pos = {a.name: xyz[a.index] for a in last_rna_res.atoms()}
            phe_src_pos = {a.name: xyz[a.index] for a in phe_res_src.atoms()}
            if "O3'" not in a76_src_pos or "C" not in phe_src_pos:
                raise AmberParameterError(f"Missing {link[0]} or {link[1]} atom in source topology for 3' ester")
            d_o3_c = float(np.linalg.norm(a76_src_pos["O3'"] - phe_src_pos["C"]))
            d_o2_c = (
                float(np.linalg.norm(a76_src_pos["O2'"] - phe_src_pos["C"]))
                if "O2'" in a76_src_pos else float("nan")
            )
            if d_o3_c > max_ester_bond and not allow_strained_ester:
                raise AmberParameterError(
                    f"3'-aminoacyl-tRNA covalent link absent or detached: d({link[0]}, {link[1]}) = {d_o3_c:.3f} A > "
                    f"max_ester_bond={max_ester_bond:.3f} A (d_O2'={d_o2_c:.3f} A); refusing to bridge "
                    f"non-covalent gap without allow_strained_ester=True"
                )

        # hydrogens of the RNA (and Phe) placed geometrically, then the 5' cap and the 3' ester assembled
        rna_keep_chains = {ch.id for ch in rna_chains} | ({ch.id for ch in phe_chains} if has_phe_ester else set())
        rna_mod = app.Modeller(topology, xyz_nm * unit.nanometer)
        rna_mod.delete([a for a in rna_mod.topology.atoms() if a.residue.chain.id not in rna_keep_chains])

        g1_pos = {a.name: xyz_nm[a.index] for a in first_rna_res.atoms()}

        # without the 5' P, OP1, OP2 the Modeller adds the hydrogens of a standard nucleoside
        rna_mod.delete([
            a for a in rna_mod.topology.atoms()
            if a.residue.chain.id == g1_chain_id and a.residue.id == g1_res_id and a.name in ("P", "OP1", "OP2")
        ])
        _add_hydrogens(rna_mod, platform=plat)

        old_rtop = rna_mod.topology
        old_rpos = np.array(rna_mod.positions.value_in_unit(unit.nanometer))
        new_rtop = app.Topology()
        new_rpos: list[np.ndarray] = []
        ramap = {}

        nch_b = new_rtop.addChain(g1_chain_id)
        last_rna_id = list(rna_chains[0].residues())[-1].id
        a76_nr = None

        for ch in old_rtop.chains():
            for r in ch.residues():
                if ch.id == g1_chain_id and r.id == g1_res_id:
                    if rna_5p_mode == "monophosphate" and {"P", "OP1", "OP2", "O5'"} <= set(g1_pos):
                        nr = new_rtop.addResidue(f"{g1_res_name}5P", nch_b, r.id)
                        p_pos, o5_pos = g1_pos["P"], g1_pos["O5'"]
                        op1_pos, op2_pos = g1_pos["OP1"], g1_pos["OP2"]
                        u1 = (o5_pos - p_pos) / np.linalg.norm(o5_pos - p_pos)
                        u2 = (op1_pos - p_pos) / np.linalg.norm(op1_pos - p_pos)
                        u3 = (op2_pos - p_pos) / np.linalg.norm(op2_pos - p_pos)
                        d_op3 = -(u1 + u2 + u3)
                        d_op3 /= np.linalg.norm(d_op3)
                        op3_pos = p_pos + 0.160 * d_op3
                        perp = np.cross(d_op3, u1)
                        perp /= np.linalg.norm(perp)
                        hop3_pos = op3_pos + 0.096 * (
                            d_op3 * np.cos(np.radians(70.5)) + perp * np.sin(np.radians(70.5))
                        )
                        p_at = new_rtop.addAtom("P", app.element.phosphorus, nr)
                        new_rpos.append(p_pos)
                        op1_at = new_rtop.addAtom("OP1", app.element.oxygen, nr)
                        new_rpos.append(op1_pos)
                        op2_at = new_rtop.addAtom("OP2", app.element.oxygen, nr)
                        new_rpos.append(op2_pos)
                        op3_at = new_rtop.addAtom("OP3", app.element.oxygen, nr)
                        new_rpos.append(op3_pos)
                        hop3_at = new_rtop.addAtom("HOP3", app.element.hydrogen, nr)
                        new_rpos.append(hop3_pos)
                        for a in r.atoms():
                            if a.name == "HO5'":
                                continue
                            ramap[a] = new_rtop.addAtom(a.name, a.element, nr)
                            new_rpos.append(old_rpos[a.index])
                        o5_at = [ramap[a] for a in r.atoms() if a.name == "O5'"][0]
                        new_rtop.addBond(p_at, op1_at)
                        new_rtop.addBond(p_at, op2_at)
                        new_rtop.addBond(p_at, op3_at)
                        new_rtop.addBond(op3_at, hop3_at)
                        new_rtop.addBond(p_at, o5_at)
                        repairs.append(f"reconstruct_5p_op3_on_{g1_chain_id}:{g1_res_name}{g1_res_id}")
                        added_repair_heavy_atoms.append(f"{g1_chain_id}:{g1_res_name}{g1_res_id}.OP3")
                    elif rna_5p_mode == "hydroxyl_5p":
                        nr = new_rtop.addResidue(r.name, nch_b, r.id)
                        for a in r.atoms():
                            ramap[a] = new_rtop.addAtom(a.name, a.element, nr)
                            new_rpos.append(old_rpos[a.index])
                        repairs.append(f"strip_5p_phosphate_to_oh_on_{g1_chain_id}:{g1_res_name}{g1_res_id}")
                        removed_source_atoms.extend([
                            f"{g1_chain_id}:{g1_res_name}{g1_res_id}.{nm}" for nm in ("P", "OP1", "OP2")
                        ])
                    else:
                        raise AmberParameterError(f"Unsupported rna_5p_mode={rna_5p_mode!r}")
                elif has_phe_ester and ch.id == g1_chain_id and r.id == last_rna_id:
                    tname = "A3_PHE_NH3" if phe_ester_mode == "nh3" else "A3_PHE_NH2"
                    a76_nr = new_rtop.addResidue(tname, nch_b, r.id)
                    for a in r.atoms():
                        if a.name == "HO3'":
                            continue
                        ramap[a] = new_rtop.addAtom(a.name, a.element, a76_nr)
                        new_rpos.append(old_rpos[a.index])
                elif has_phe_ester and ch.id == phe_chains[0].id:
                    for a in r.atoms():
                        if a.name in ("OXT", "HXT"):
                            if a.name == "OXT":
                                removed_source_atoms.append(f"{ch.id}:{r.name}{r.id}.OXT")
                            continue
                        if phe_ester_mode == "nh2" and a.name == "H3":
                            continue
                        aname = "H1" if a.name == "H" else a.name
                        ramap[a] = new_rtop.addAtom(f"PHE_{aname}", a.element, a76_nr)
                        new_rpos.append(old_rpos[a.index])
                    repairs.append(f"esterify_{g1_chain_id}:A{last_rna_id}.O3'--{ch.id}:PHE{r.id}.C_remove_OXT_{phe_ester_mode}")
                    added_cross_bonds.append(f"{g1_chain_id}:A{last_rna_id}.O3'--{ch.id}:PHE{r.id}.C")
                else:
                    nr = new_rtop.addResidue(r.name, nch_b, r.id)
                    for a in r.atoms():
                        ramap[a] = new_rtop.addAtom(a.name, a.element, nr)
                        new_rpos.append(old_rpos[a.index])

        for a, b in old_rtop.bonds():
            if a in ramap and b in ramap:
                new_rtop.addBond(ramap[a], ramap[b])
        if has_phe_ester and a76_nr is not None:
            o3_atom = [a for a in a76_nr.atoms() if a.name == "O3'"][0]
            phe_c_atom = [a for a in a76_nr.atoms() if a.name == "PHE_C"][0]
            new_rtop.addBond(o3_atom, phe_c_atom)
        prot_mod.add(new_rtop, np.array(new_rpos) * unit.nanometer)

    # 3. monatomic ions
    if ion_residues:
        ion_top = app.Topology()
        ion_pos = []
        for r in ion_residues:
            ich = ion_top.addChain(r.chain.id)
            ir = ion_top.addResidue(r.name, ich, r.id)
            for a in r.atoms():
                ion_top.addAtom(a.name, a.element, ir)
                ion_pos.append(xyz_nm[a.index])
        prot_mod.add(ion_top, np.array(ion_pos) * unit.nanometer)

    # model heavy atom -> modeller atom, for the biopolymers and the ions
    source_map = {}
    prep_lookup = {}
    for a in prot_mod.topology.atoms():
        if a.element.symbol == "H":
            continue
        if a.residue.name in ESTER_RESIDUES and a.name.startswith("PHE_"):
            prep_lookup[(phe_chains[0].id, phe_res_id, a.name[4:])] = a.index
        else:
            prep_lookup[(a.residue.chain.id, a.residue.id, a.name)] = a.index

    for a in topology.atoms():
        if a.element.symbol == "H":
            continue
        key = (a.residue.chain.id, a.residue.id, a.name)
        if key in prep_lookup:
            source_map[a.index] = prep_lookup[key]

    return prot_mod, {
        "repairs": repairs,
        "removed_source_atoms": removed_source_atoms,
        "added_repair_heavy_atoms": added_repair_heavy_atoms,
        "added_cross_bonds": added_cross_bonds,
        "source_to_openmm_heavy": source_map,
        "has_rna": has_rna,
        "has_ions": len(ion_residues) > 0,
        "has_phe_ester": has_phe_ester,
    }


def _relax_hydrogens(mm, context, start: np.ndarray, is_h: np.ndarray, rng, max_iter: int) -> np.ndarray:
    """Minimize from ``start`` (nm) in ``context`` (heavy atoms are massless and do not move); positions in nm.

    A hydrogen placed on top of another atom makes the first gradient infinite: on failure the hydrogens are
    displaced by Gaussian noise of 0.01 nm times the attempt number, up to three times.
    """
    unit = mm.unit
    for attempt in range(4):
        pos0 = start + (rng.normal(0.0, 0.01 * attempt, start.shape) * is_h[:, None] if attempt else 0.0)
        context.setPositions(pos0 * unit.nanometer)
        try:
            mm.LocalEnergyMinimizer.minimize(context, 10.0, int(max_iter))
            if np.isfinite(context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)):
                break
        except mm.OpenMMException:
            if attempt == 3:
                raise
    return np.array(context.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(unit.nanometer))


def build_system(structure: str | Path, coords: np.ndarray, *, with_ligand: bool = True,
                 scored_ligand: str | None = None, platform: str = "CPU", scope: str | None = None,
                 allow_protein_fallback: bool = False, allow_provisional: bool = True,
                 nucleotide_state: str = "physiological", rna_5p_mode: str = "monophosphate",
                 phe_ester_mode: str = "nh3", solvent: str = "vacuum", max_ester_bond: float = 2.0,
                 allow_strained_ester: bool = False, max_minimize_iter: int = 300,
                 inputs: AmberInputs = AmberInputs()) -> AmberSystem:
    """The force-field system of one model structure, hydrogens added and relaxed with every heavy atom fixed.

    Parameters
    ----------
    structure
        mmCIF file of the model (any structure of the same system: it gives the topology).
    coords
        (n, 3) Å, heavy atoms in the order of ``structure``.
    with_ligand, scope, allow_protein_fallback
        What goes into the force field, see :data:`SCOPES`. With ``scope=None`` it is ``"protein"`` when
        ``with_ligand`` is false, ``"protein_fallback"`` when ``allow_protein_fallback`` is set, else
        ``"assembly"``.
    scored_ligand
        Residue name of the ligand of interest: it is added last, after its environment.
    platform
        ``"CPU"`` (one thread) or ``"CUDA"`` (mixed precision).
    allow_provisional
        False refuses any system with a small molecule, an ion or RNA: only the ff14SB polypeptide parameters are
        validated parameters, the rest are generated or patched.
    nucleotide_state
        Protonation state of GDP and GNP, see :data:`tps_cofolding.forcefields.amber.NUCLEOTIDE_DEPROTONATION`.
    rna_5p_mode, phe_ester_mode, max_ester_bond, allow_strained_ester
        See :func:`build_biopolymer_modeller`.
    solvent
        ``"vacuum"`` or ``"obc2"``. With OBC2 the hydrogens are relaxed in vacuum (the same system with the
        implicit-solvent force removed) and the context returned holds the full system at those positions.
    max_minimize_iter
        Iteration limit of the hydrogen relaxation (OpenMM ``LocalEnergyMinimizer``, tolerance 10 kJ/mol/nm).

    Heavy atoms are given zero mass, so that OpenMM's minimizer moves hydrogens only; a heavy atom found more
    than 1e-4 Å from where the model put it raises :class:`ChemistryValidationError`.
    """
    mm = require("openmm")
    app = require("openmm.app")
    unit = mm.unit

    if scope is None:
        if not with_ligand:
            scope = "protein"
        elif allow_protein_fallback:
            scope = "protein_fallback"
        else:
            scope = "assembly"
    if scope not in SCOPES:
        raise ValueError(f"Unsupported scope={scope!r}; choose from {SCOPES}")
    if scope == "protein":
        with_ligand = False
    elif scope == "protein_fallback":
        allow_protein_fallback = True

    top, prot, lig, resnames = read_template(str(structure))
    if scored_ligand is not None:
        lig = lig[resnames[lig] == scored_ligand]
    n = top.getNumAtoms()
    xyz = np.asarray(coords, dtype=np.float64)[:n]
    if not np.isfinite(xyz).all():
        raise ChemistryValidationError("Non-finite source heavy-atom coordinates")

    plat, props = openmm_platform(platform)
    model, prep_meta = build_biopolymer_modeller(
        top,
        xyz,
        scope="protein" if scope == "protein" else "assembly",
        platform=platform,
        inputs=inputs,
        rna_5p_mode=rna_5p_mode,
        phe_ester_mode=phe_ester_mode,
        max_ester_bond=max_ester_bond,
        allow_strained_ester=allow_strained_ester,
    )
    has_ions = prep_meta["has_ions"]
    has_rna = prep_meta["has_rna"]
    source_map = dict(prep_meta["source_to_openmm_heavy"])

    lig_in_ff = False
    lig_error = None
    n_prot_atoms = model.topology.getNumAtoms()
    ligand_records = []

    def protein_only_system():
        ff = force_field(solvent=solvent, inputs=inputs)
        return ff.createSystem(model.topology, nonbondedMethod=app.NoCutoff, constraints=None, rigidWater=False)

    if scope != "protein" and with_ligand:
        try:
            sm_residues = small_molecule_residues(top, scored_ligand)
            mols = ligand_molecules(top, xyz, scored_ligand, inputs=inputs, nucleotide_state=nucleotide_state)
            if len(mols) != len(sm_residues):
                raise AmberParameterError(
                    f"Small-molecule ligand count mismatch: source has {len(sm_residues)} "
                    f"({[r.name for r in sm_residues]}), prepared {len(mols)}"
                )
            for off, lpos in mols:
                n_prot_atoms = model.topology.getNumAtoms()
                offset = n_prot_atoms
                lig_top = off.to_topology().to_openmm()
                src_ch_id = str(off.properties.get("source_chain_id", "X"))
                src_res_id = str(off.properties.get("source_residue_id", "1"))
                for lch in lig_top.chains():
                    lch.id = src_ch_id
                    for lres in lch.residues():
                        lres.name = off.name
                        lres.id = src_res_id
                model.add(lig_top, lpos * unit.nanometer)
                ligand_records.append((off.name, off, offset, model.topology.getNumAtoms()))
            # model heavy atoms of the small molecules: the molecule keeps the atom order of its template
            for r_src, (_lname, _off, offset, _end) in zip(sm_residues, ligand_records):
                ccd_mol = read_ligand_template(inputs, r_src.name)
                src_by_name = {a.name: a.index for a in r_src.atoms() if a.element.symbol != "H"}
                for i_ccd, ccd_atom in enumerate(ccd_mol.GetAtoms()):
                    source_map[src_by_name[ccd_atom.GetProp("name")]] = offset + i_ccd

            if not allow_provisional and (mols or has_ions or has_rna):
                raise AmberParameterError(
                    "Provisional cofactor/RNA/ester force-field model blocked (allow_provisional=False); only the "
                    "ff14SB polypeptide parameters are not provisional"
                )
            if mols:
                gen = system_generator(
                    [m[0] for m in mols],
                    include_ions=has_ions,
                    include_rna_ester=has_rna,
                    solvent=solvent,
                    inputs=inputs,
                )
                system = gen.create_system(model.topology, molecules=[m[0] for m in mols])
                nb_check = next((f for f in system.getForces() if isinstance(f, mm.NonbondedForce)), None)
                if nb_check is None:
                    raise AmberParameterError("System lacks NonbondedForce after small-molecule parameterization")
                for lname, off, offset, end in ligand_records:
                    expected_q = int(off.properties.get("parameter_identity", {}).get("formal_charge", 0))
                    actual_q = sum(
                        nb_check.getParticleParameters(i)[0].value_in_unit(unit.elementary_charge)
                        for i in range(offset, end)
                    )
                    if abs(actual_q - expected_q) > 1e-3:
                        raise AmberParameterError(
                            f"Assigned OpenMM charge mismatch on {lname} ({nucleotide_state}): "
                            f"actual={actual_q:.6f} e vs expected formal_charge={expected_q} e"
                        )
                lig_in_ff = True
            else:
                ff = force_field(include_ions=has_ions, include_rna_ester=has_rna, solvent=solvent, inputs=inputs)
                system = ff.createSystem(
                    model.topology, nonbondedMethod=app.NoCutoff, constraints=None, rigidWater=False
                )
                lig_in_ff = bool(has_ions or has_rna)
        except Exception as exc:  # noqa: BLE001
            if not allow_protein_fallback:
                if isinstance(exc, (AmberParameterError, ChemistryValidationError, MissingForceFieldDependency)):
                    raise
                raise AmberParameterError(f"Full-assembly parameterization failed ({type(exc).__name__}): {exc}") from exc
            lig_error = f"{type(exc).__name__}: {exc}"[:200]
            model, prep_meta = build_biopolymer_modeller(top, xyz, scope="protein", platform=platform, inputs=inputs)
            source_map = dict(prep_meta["source_to_openmm_heavy"])
            system = protein_only_system()
    else:
        system = protein_only_system()

    completeness = validate_system_completeness(model.topology, system, inputs=inputs)

    nb = None
    has_gb = False
    for f in system.getForces():
        g = FORCE_GROUPS.get(type(f).__name__, 5)
        f.setForceGroup(g)
        if isinstance(f, mm.NonbondedForce):
            nb = f
        if g == 6:
            has_gb = True
    heavy = [a.index for a in model.topology.atoms() if a.element.symbol != "H"]
    for i in heavy:  # massless particles stay where the model put them
        system.setParticleMass(i, 0.0)
    start = np.array(model.positions.value_in_unit(unit.nanometer))
    is_h = np.array([a.element.symbol == "H" for a in model.topology.atoms()])
    rng = np.random.default_rng(0)
    if has_gb:
        sys_min = copy.deepcopy(system)
        for idx_f in reversed([
            i_f for i_f, f_obj in enumerate(sys_min.getForces())
            if type(f_obj).__name__ in ("GBSAOBCForce", "CustomGBForce")
        ]):
            sys_min.removeForce(idx_f)
        integ_min = mm.VerletIntegrator(0.001)
        ctx_min = mm.Context(sys_min, integ_min, plat, props)
        try:
            pos_after = _relax_hydrogens(mm, ctx_min, start, is_h, rng, max_minimize_iter)
        finally:
            del ctx_min, integ_min, sys_min
        integ = mm.VerletIntegrator(0.001)
        ctx = mm.Context(system, integ, plat, props)
        ctx.setPositions(pos_after * unit.nanometer)
    else:
        integ = mm.VerletIntegrator(0.001)
        ctx = mm.Context(system, integ, plat, props)
        pos_after = _relax_hydrogens(mm, ctx, start, is_h, rng, max_minimize_iter)
    max_heavy_drift = float(np.max(np.linalg.norm(pos_after[heavy] - start[heavy], axis=1)) * 10.0)
    if max_heavy_drift > 1e-4:
        raise ChemistryValidationError(f"Heavy atoms moved during hydrogen relaxation: max drift {max_heavy_drift:.6f} A")

    return AmberSystem(
        model=model, system=system, context=ctx, integrator=integ, nonbonded=nb, has_implicit_solvent=has_gb,
        heavy=np.array(heavy), source_map=source_map, xyz=xyz, protein_rows=prot, ligand_rows=lig,
        n_before_last_ligand=n_prot_atoms, ligand_in_force_field=lig_in_ff, ligand_error=lig_error, scope=scope,
        solvent=solvent, nucleotide_state=nucleotide_state, rna_5p_mode=rna_5p_mode, phe_ester_mode=phe_ester_mode,
        preparation=prep_meta, ligand_records=ligand_records, completeness=completeness,
        max_heavy_drift=max_heavy_drift,
    )


def fix_methine_hydrogens(topology, pos: np.ndarray) -> list[str]:
    """Put the hydrogen of a carbon with three heavy neighbours back on the side away from them, in place.

    Hydrogens are added to a model structure with its heavy atoms fixed; where the model's centre is distorted the
    hydrogen can end on the wrong side, and the first free minimization then inverts the heavy atoms to match it.
    For each carbon with exactly one hydrogen and three heavy neighbours, let u be the sum of the unit vectors to
    the heavy neighbours; the ideal C-H direction is -u/|u|. A hydrogen whose direction has a cosine below 0.5
    with it is placed 1.09 length units along it (``pos`` is in Å). A nearly planar centre (|u| < 0.2) is left
    alone. Returns the labels of the carbons whose hydrogen was moved.
    """
    nb: dict[int, list[int]] = {a.index: [] for a in topology.atoms()}
    info = {a.index: (a.element.symbol if a.element is not None else "", f"{a.residue.name}{a.residue.id}:{a.name}")
            for a in topology.atoms()}
    for bond in topology.bonds():
        i, j = bond[0].index, bond[1].index
        nb[i].append(j)
        nb[j].append(i)
    fixed = []
    for i, (el, label) in info.items():
        if el != "C":
            continue
        hs = [j for j in nb[i] if info[j][0] == "H"]
        hv = [j for j in nb[i] if info[j][0] != "H"]
        if len(hs) != 1 or len(hv) != 3:
            continue
        u = sum((pos[j] - pos[i]) / np.linalg.norm(pos[j] - pos[i]) for j in hv)
        if np.linalg.norm(u) < 0.2:  # a planar centre: the side is not defined by the heavy atoms
            continue
        ideal = -u / np.linalg.norm(u)
        h = pos[hs[0]] - pos[i]
        if float(h @ ideal) / float(np.linalg.norm(h)) < 0.5:
            pos[hs[0]] = pos[i] + 1.09 * ideal
            fixed.append(label)
    return fixed
