"""AMBER force fields through OpenMM: files, ligand templates and the parameter cache.

The physical energy used to check a model structure is

* ff14SB for polypeptides and OL3 for RNA (``amber14-all.xml`` of OpenMM),
* the TIP3P ion parameters of ``amber14/tip3p.xml`` for monatomic ions,
* GAFF 2.11 with AM1-BCC charges for small molecules (openmmforcefields; the chemistry of a ligand is read from
  the Boltz chemical-component molecule of its residue name),
* the OBC2 generalized-Born implicit solvent (``implicit/obc2.xml``), or vacuum.

Two things about a ligand are settled here, before a system is built. Its molecule: heavy atoms at the model's
coordinates, hydrogens added, the protonation state of a nucleotide chosen by name, the stereochemistry taken from
the reference molecule and audited against the model's coordinates. Its charges: read from a parameter cache when
the cache holds the same molecule with the same formal charge, otherwise computed with one AM1-BCC calculation at
the model's geometry (``antechamber`` and ``sqm`` of AmberTools, found on ``PATH`` when needed).

Nothing in this module is imported with the package; OpenMM, the OpenFF toolkit and RDKit are loaded inside the
functions that use them.
"""
from __future__ import annotations

import hashlib
import json
import os
import pickle
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from tps_cofolding.forcefields._optional import require, require_program

PROTEIN = frozenset("ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL".split())
RNA = frozenset({"A", "C", "G", "U"})
DNA = frozenset({"DA", "DC", "DG", "DT"})
IONS = frozenset({"MG", "NA", "CL", "K", "CA", "ZN"})

#: small-molecule force field handed to openmmforcefields
LIGAND_FORCE_FIELD = "gaff-2.11"
SOLVENTS = ("vacuum", "obc2")

#: Oxygens of a guanine nucleotide that carry no hydrogen (formal charge -1), by protonation state. With
#: "physiological" GDP is 3- and GppNHp (GNP) 4-; "cached_neutral" is the fully protonated molecule.
NUCLEOTIDE_DEPROTONATION: dict[str, dict[str, tuple[str, ...]]] = {
    "GDP": {
        "physiological": ("O2B", "O3B", "O2A"),
        "monoprotonated": ("O2B", "O2A"),
        "cached_neutral": (),
    },
    "GNP": {
        "physiological": ("O2G", "O3G", "O2B", "O2A"),
        "monoprotonated": ("O2G", "O2B", "O2A"),
        "cached_neutral": (),
    },
}

_FF_CACHE: dict[tuple[str, ...], Any] = {}
_GENERATORS: dict[str, Any] = {}
_PID_CACHE_FILES: dict[tuple[int, str], str] = {}


class AmberParameterError(RuntimeError):
    """A required component, atom, bond, angle, torsion or force-field parameter is missing."""


class ChemistryValidationError(ValueError):
    """The chemical topology could not be prepared, or a structure failed a chemical check."""


@dataclass(frozen=True)
class AmberInputs:
    """Files and choices the AMBER energy needs beyond what OpenMM ships.

    Attributes
    ----------
    ligand_templates
        Folder with one pickled RDKit molecule per chemical component, ``<CODE>.pkl``, as distributed with Boltz
        (its ``mols`` folder). Needed for a structure with a small molecule. The files are read with ``pickle``:
        point this at a folder you trust.
    parameter_cache
        JSON file of GAFF residue templates in the format of openmmforcefields. A ligand found there (same SMILES,
        same formal charge) takes its charges from the file; any other ligand gets AM1-BCC charges computed at the
        geometry of the structure. ``None``: nothing is cached on disk.
    rna_5p_monophosphate, phe_trna_ester
        Residue files (OpenMM ffxml) for an RNA chain that starts with a 5' monophosphate and for a 3'-terminal
        adenosine esterified with phenylalanine. Both are needed for a structure with RNA.
    histidine_variants
        Residue id -> ``"HID"``, ``"HIE"`` or ``"HIP"`` for every histidine of the polypeptide, so that all
        structures of one protein share one protonation pattern. ``None``: OpenMM chooses per structure from the
        hydrogen-bond geometry.
    """

    ligand_templates: Path | None = None
    parameter_cache: Path | None = None
    rna_5p_monophosphate: Path | None = None
    phe_trna_ester: Path | None = None
    histidine_variants: Mapping[str, str] | None = None

    def ligand_template(self, name: str) -> Path:
        if self.ligand_templates is None:
            raise AmberParameterError(
                f"residue {name} is a small molecule and no folder of ligand templates was given "
                f"(AmberInputs.ligand_templates: the Boltz `mols` folder with {name}.pkl)"
            )
        f = Path(self.ligand_templates) / f"{name}.pkl"
        if not f.is_file():
            raise AmberParameterError(f"no ligand template for residue {name}: {f} is missing")
        return f


def is_polypeptide_chain(chain) -> bool:
    residues = list(chain.residues())
    return len(residues) > 1 and all(r.name in PROTEIN for r in residues)


def is_rna_chain(chain) -> bool:
    residues = list(chain.residues())
    return len(residues) >= 1 and all(r.name in RNA for r in residues)


def polypeptide_chain_ids(topology) -> set[str]:
    """Ids of the chains made of amino acids only; if there is none, of every chain that holds an amino acid."""
    poly = {ch.id for ch in topology.chains() if is_polypeptide_chain(ch)}
    if not poly:
        poly = {ch.id for ch in topology.chains() if any(r.name in PROTEIN for r in ch.residues())}
    return poly


# ---- force-field files ------------------------------------------------------------------------------------------


def force_field_files(*, include_ions: bool = False, include_rna_ester: bool = False, solvent: str = "vacuum",
                      inputs: AmberInputs = AmberInputs()) -> tuple[str, ...]:
    """The ffxml files of one system, in loading order.

    ``amber14-all.xml`` (ff14SB, OL3 and the other AMBER14 biopolymer files); ``amber14/tip3p.xml`` when there are
    ions; the two RNA residue files of ``inputs`` when there is RNA; ``implicit/obc2.xml`` for OBC2.
    """
    files = ["amber14-all.xml"]
    if include_ions:
        files.append("amber14/tip3p.xml")
    if include_rna_ester:
        p5, pe = inputs.rna_5p_monophosphate, inputs.phe_trna_ester
        if p5 is None or pe is None or not Path(p5).is_file() or not Path(pe).is_file():
            raise AmberParameterError(
                "a structure with RNA needs the residue files for the 5' monophosphate and the 3' aminoacyl ester "
                f"(AmberInputs.rna_5p_monophosphate = {p5}, AmberInputs.phe_trna_ester = {pe})"
            )
        files.extend([str(p5), str(pe)])
    if solvent == "obc2":
        files.append("implicit/obc2.xml")
    elif solvent != "vacuum":
        raise ValueError(f"Unsupported solvent={solvent!r}; choose 'vacuum' or 'obc2'")
    return tuple(files)


def _file_tags(files: tuple[str, ...]) -> tuple[str, ...]:
    """Each file name, with modification time and size where it is a file on disk (a changed file is a new key)."""
    tagged = []
    for f in files:
        p = Path(f)
        if p.is_file():
            st = p.stat()
            tagged.append(f"{f}:{st.st_mtime_ns}:{st.st_size}")
        else:
            tagged.append(f)
    return tuple(tagged)


def force_field(*, include_ions: bool = False, include_rna_ester: bool = False, solvent: str = "vacuum",
                inputs: AmberInputs = AmberInputs()):
    """The OpenMM ``ForceField`` of :func:`force_field_files`, built once per set of files."""
    app = require("openmm.app")
    files = force_field_files(include_ions=include_ions, include_rna_ester=include_rna_ester, solvent=solvent, inputs=inputs)
    key = _file_tags(files)
    if key not in _FF_CACHE:
        _FF_CACHE[key] = app.ForceField(*files)
    return _FF_CACHE[key]


def platform(name: str):
    """OpenMM platform and its properties: one CPU thread (deterministic), or CUDA in mixed precision."""
    mm = require("openmm")
    if name == "CUDA":
        return mm.Platform.getPlatformByName("CUDA"), {"Precision": "mixed"}
    return mm.Platform.getPlatformByName("CPU"), {"Threads": "1"}


# ---- ligands ----------------------------------------------------------------------------------------------------


def _process_local_cache(cache: Path) -> str:
    """A copy of the parameter cache that belongs to this process, so that workers never write the same file.

    A cache that does not exist yet is used in place (its folder is created).
    """
    if not cache.is_file():
        cache.parent.mkdir(parents=True, exist_ok=True)
        return str(cache)
    pid = os.getpid()
    tag = f"{cache}:{cache.stat().st_mtime_ns}:{cache.stat().st_size}"
    key = (pid, tag)
    if key not in _PID_CACHE_FILES:
        copy = Path(tempfile.gettempdir()) / f"amber_ligand_ff_cache_{pid}.json"
        shutil.copy2(cache, copy)
        _PID_CACHE_FILES[key] = str(copy)
    return _PID_CACHE_FILES[key]


def _cached_charges(cache: Path, smiles: str, net_charge: int, n_atoms: int) -> tuple[np.ndarray | None, str | None]:
    """Charges (e) of the first cache record with this SMILES, formal charge and atom count, and the digest of its
    ffxml; (None, None) when there is none or the file cannot be read."""
    try:
        doc = json.loads(cache.read_text())
        for table in doc.values():
            if not isinstance(table, dict):
                continue
            for rec in table.values():
                if not isinstance(rec, dict) or rec.get("smiles") != smiles:
                    continue
                rec_q = rec.get("formal_charge")
                if rec_q is not None and int(rec_q) != int(net_charge):
                    continue
                ffxml = rec.get("ffxml", "")
                if not ffxml:
                    continue
                res_el = ET.fromstring(ffxml).find("./Residues/Residue")
                if res_el is None:
                    continue
                cand = np.array([float(a.attrib["charge"]) for a in res_el.findall("Atom")], dtype=float)
                if len(cand) == n_atoms and abs(float(cand.sum()) - float(net_charge)) <= 1e-3:
                    return cand, hashlib.sha256(ffxml.encode()).hexdigest()
    except Exception:  # noqa: BLE001 - an unreadable cache is no cache
        return None, None
    return None, None


def am1bcc_charges(rd_mol_h, net_charge: int) -> np.ndarray:
    """AM1-BCC charges (e) of an RDKit molecule with explicit hydrogens, at the geometry it has.

    One AM1 calculation without geometry optimization (``maxcyc=0``) through ``antechamber``/``sqm``; the charges
    are shifted uniformly so that they sum to ``net_charge`` exactly.
    """
    Chem = require("rdkit.Chem", "writing a ligand for antechamber")
    antechamber = require_program("antechamber", "AM1-BCC charges of a ligand that is not in the parameter cache")
    require_program("sqm", "AM1-BCC charges of a ligand that is not in the parameter cache")
    with tempfile.TemporaryDirectory() as tmp:
        sdf = Path(tmp) / "in.sdf"
        mol2 = Path(tmp) / "out.mol2"
        w = Chem.SDWriter(str(sdf))
        w.write(rd_mol_h)
        w.close()
        subprocess.run(
            [
                antechamber,
                "-i", str(sdf), "-fi", "sdf",
                "-o", str(mol2), "-fo", "mol2",
                "-c", "bcc", "-nc", str(net_charge), "-pf", "yes", "-dr", "n",
                "-ek", "qm_theory='AM1', maxcyc=0, scfconv=1.d-6, ndiis_attempts=700,",
            ],
            cwd=tmp,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        lines = mol2.read_text().splitlines()
        i0 = lines.index("@<TRIPOS>ATOM") + 1
        i1 = lines.index("@<TRIPOS>BOND")
        qs = np.array([float(line.split()[-1]) for line in lines[i0:i1] if line.strip()], dtype=float)
    qs -= (qs.sum() - net_charge) / len(qs)
    return qs


def assign_charges(off_mol, rd_mol_h, net_charge: int, *, parameter_cache: Path | None = None,
                   nucleotide_state: str = "physiological") -> None:
    """Set ``off_mol.partial_charges``: from the parameter cache when it holds this molecule, else AM1-BCC.

    The identity of the parameters (residue, protonation state, formal charge, SMILES and digests of the charges
    and of the cached ffxml) is stored in ``off_mol.properties["parameter_identity"]``.
    """
    off_unit = require("openff.units").unit

    smiles = off_mol.to_smiles()
    formal_q = int(round(off_mol.total_charge.m_as(off_unit.elementary_charge)))
    if formal_q != int(net_charge):
        raise AmberParameterError(
            f"Formal charge mismatch on {off_mol.name} ({nucleotide_state}): "
            f"OpenFF formal_charge={formal_q} vs RDKit net_q={net_charge}"
        )

    qs: np.ndarray | None = None
    ffxml_sha256: str | None = None
    if parameter_cache is not None and Path(parameter_cache).is_file():
        qs, ffxml_sha256 = _cached_charges(Path(parameter_cache), smiles, net_charge, off_mol.n_atoms)
    if qs is None:
        ffxml_sha256 = None
        qs = am1bcc_charges(rd_mol_h, net_charge)

    off_mol.partial_charges = qs * off_unit.elementary_charge
    charge_sha256 = hashlib.sha256(json.dumps([round(float(x), 6) for x in qs]).encode()).hexdigest()
    off_mol.properties["parameter_identity"] = {
        "residue": off_mol.name,
        "nucleotide_state": nucleotide_state if off_mol.name in NUCLEOTIDE_DEPROTONATION else "default",
        "formal_charge": int(net_charge),
        "n_atoms": int(off_mol.n_atoms),
        "smiles": smiles,
        "charge_sha256": charge_sha256,
        "ffxml_sha256": ffxml_sha256,
    }


def read_ligand_template(inputs: AmberInputs, name: str):
    """The reference molecule of chemical component ``name`` without hydrogens (RDKit), atoms named by ``name``."""
    Chem = require("rdkit.Chem", "ligand chemistry")
    with open(inputs.ligand_template(name), "rb") as fh:
        return Chem.RemoveHs(pickle.load(fh))  # noqa: S301 - the folder is chosen by the caller


def _clear_phosphorus_stereo(mol, Chem) -> None:
    for a in mol.GetAtoms():
        if a.GetSymbol() == "P":
            a.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)


def ligand_molecule(residue, xyz: np.ndarray, *, inputs: AmberInputs = AmberInputs(),
                    nucleotide_state: str = "physiological"):
    """OpenFF molecule of one small-molecule residue at the model's heavy-atom coordinates, with hydrogens.

    ``residue`` is a residue of the OpenMM topology of the model structure and ``xyz`` (n, 3) Å the coordinates
    of all its atoms. The chemical graph and its stereochemistry come from the reference molecule of the residue
    name; the model's coordinates are audited against it (inverted centres and double bonds are listed in
    ``properties["stereo_audit"]``; the force field is built on the reference graph either way). Phosphorus is
    never treated as a stereocentre. Returns the molecule with its charges assigned and the positions of all its
    atoms in nm.
    """
    Molecule = require("openff.toolkit", "ligand parameters").Molecule
    Chem = require("rdkit.Chem", "ligand chemistry")

    atoms = [a for a in residue.atoms() if a.element.symbol != "H"]
    raw_mol = read_ligand_template(inputs, residue.name)

    deprot: tuple[str, ...] = ()
    if residue.name in NUCLEOTIDE_DEPROTONATION:
        if nucleotide_state not in NUCLEOTIDE_DEPROTONATION[residue.name]:
            raise AmberParameterError(
                f"Unsupported nucleotide_state={nucleotide_state!r} for {residue.name}; "
                f"choose from {sorted(NUCLEOTIDE_DEPROTONATION[residue.name])}"
            )
        deprot = NUCLEOTIDE_DEPROTONATION[residue.name][nucleotide_state]

    rw = Chem.RWMol(raw_mol)
    for a in rw.GetAtoms():
        if a.GetSymbol() == "P":
            a.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
        if a.GetProp("name") in deprot:
            a.SetFormalCharge(-1)
            a.SetNoImplicit(True)
            a.SetNumExplicitHs(0)
    mol = rw.GetMol()
    Chem.SanitizeMol(mol)
    # reference stereochemistry: from the ideal conformer of the reference molecule
    Chem.AssignStereochemistryFrom3D(mol)
    _clear_phosphorus_stereo(mol, Chem)
    ref_chiral = dict(Chem.FindMolChiralCenters(mol, includeUnassigned=True))
    ref_db = {
        b.GetIdx(): str(b.GetStereo())
        for b in mol.GetBonds()
        if b.GetBondType() == Chem.BondType.DOUBLE and str(b.GetStereo()) != "STEREONONE"
    }

    by_name = {a.name: a.index for a in atoms}
    names = [a.GetProp("name") for a in mol.GetAtoms()]
    if set(names) != set(by_name):
        raise ChemistryValidationError(
            f"{residue.name}: atoms {sorted(set(by_name) ^ set(names))} are in the structure or in the ligand template, not in both"
        )
    conf = Chem.Conformer(mol.GetNumAtoms())
    for i, nm in enumerate(names):
        conf.SetAtomPosition(i, [float(v) for v in xyz[by_name[nm]]])

    # audit: the stereochemistry of the model's coordinates against the reference
    mol_3d = Chem.Mol(mol)
    mol_3d.RemoveAllConformers()
    mol_3d.AddConformer(Chem.Conformer(conf))
    Chem.AssignStereochemistryFrom3D(mol_3d)
    _clear_phosphorus_stereo(mol_3d, Chem)
    obs_chiral = dict(Chem.FindMolChiralCenters(mol_3d, includeUnassigned=True))
    obs_db = {
        b.GetIdx(): str(b.GetStereo())
        for b in mol_3d.GetBonds()
        if b.GetBondType() == Chem.BondType.DOUBLE and str(b.GetStereo()) != "STEREONONE"
    }
    inv_chiral = [names[i] for i in ref_chiral if i in obs_chiral and ref_chiral[i] != obs_chiral[i]]
    inv_db = [
        f"{mol.GetBondWithIdx(bi).GetBeginAtom().GetProp('name')}={mol.GetBondWithIdx(bi).GetEndAtom().GetProp('name')}"
        for bi in ref_db
        if bi in obs_db and ref_db[bi] != obs_db[bi]
    ]

    # hydrogens: the graph from the reference conformer, the positions from the model's heavy atoms
    molh_ref = Chem.AddHs(mol, addCoords=True)
    Chem.AssignStereochemistryFrom3D(molh_ref)
    _clear_phosphorus_stereo(molh_ref, Chem)
    mol.RemoveAllConformers()
    mol.AddConformer(conf)
    molh_coords = Chem.AddHs(mol, addCoords=True)
    pos_nm = np.array(molh_coords.GetConformer().GetPositions()) * 0.1

    off = Molecule.from_rdkit(molh_ref, allow_undefined_stereo=True, hydrogens_are_explicit=True)
    off.name = residue.name
    off.properties["source_chain_id"] = str(residue.chain.id)
    off.properties["source_residue_id"] = str(residue.id)
    off.properties["source_residue_name"] = str(residue.name)
    off.properties["stereo_audit"] = {
        "residue": residue.name,
        "n_inverted_chiral_centers": len(inv_chiral),
        "inverted_chiral_atoms": inv_chiral,
        "n_inverted_double_bonds": len(inv_db),
        "inverted_double_bonds": inv_db,
    }
    net_q = sum(a.GetFormalCharge() for a in molh_ref.GetAtoms())
    assign_charges(off, molh_ref, net_q, parameter_cache=inputs.parameter_cache, nucleotide_state=nucleotide_state)
    return off, pos_nm


def small_molecule_residues(topology, scored: str | None = None) -> list:
    """Residues that are parameterized as small molecules, the one named ``scored`` last.

    Left out: amino acids of polypeptide chains, nucleotides of RNA and DNA, monatomic ions, and a single
    phenylalanine beside an RNA chain (the amino acid of an aminoacyl-tRNA, part of the biopolymer).
    """
    poly_chains = polypeptide_chain_ids(topology)
    has_rna = any(is_rna_chain(ch) for ch in topology.chains())
    res = []
    for r in topology.residues():
        if r.chain.id in poly_chains and r.name in PROTEIN:
            continue
        if r.name in RNA | DNA | IONS:
            continue
        if has_rna and r.name == "PHE" and len(list(r.chain.residues())) == 1:
            continue
        res.append(r)
    if scored is not None:
        res = [r for r in res if r.name != scored] + [r for r in res if r.name == scored]
    return res


def ligand_molecules(topology, xyz: np.ndarray, scored: str | None = None, *, inputs: AmberInputs = AmberInputs(),
                     nucleotide_state: str = "physiological") -> list:
    """(OpenFF molecule, positions in nm) of every small-molecule residue, in the order of
    :func:`small_molecule_residues`."""
    return [ligand_molecule(r, xyz, inputs=inputs, nucleotide_state=nucleotide_state)
            for r in small_molecule_residues(topology, scored)]


def system_generator(molecules, *, include_ions: bool = False, include_rna_ester: bool = False,
                     solvent: str = "vacuum", inputs: AmberInputs = AmberInputs()):
    """openmmforcefields ``SystemGenerator`` for the biopolymer files plus GAFF 2.11 templates of ``molecules``.

    No cutoff, no constraints, flexible water. One generator is kept per set of files, molecules (with the
    identity of their charges) and state of the parameter cache. The generator reads and writes a copy of the
    parameter cache that belongs to this process.
    """
    app = require("openmm.app")
    SystemGenerator = require("openmmforcefields.generators", "GAFF parameters of a ligand").SystemGenerator

    ff_tuple = force_field_files(include_ions=include_ions, include_rna_ester=include_rna_ester, solvent=solvent, inputs=inputs)
    mol_keys = []
    for o in molecules:
        ident = o.properties.get("parameter_identity", {})
        mol_keys.append(
            f"{o.name}:{ident.get('nucleotide_state', '')}:q={ident.get('formal_charge', '')}:"
            f"{o.to_smiles()}:{ident.get('charge_sha256', '')}:{ident.get('ffxml_sha256', '')}"
        )
    cache_p = Path(inputs.parameter_cache) if inputs.parameter_cache is not None else None
    if cache_p is None:
        cache_tag = "no-cache"
    else:
        cache_tag = f"{cache_p}:{cache_p.stat().st_mtime_ns}:{cache_p.stat().st_size}" if cache_p.is_file() else str(cache_p)
    key = "|".join(_file_tags(ff_tuple)) + "||" + "|".join(mol_keys) + f"||{cache_tag}"
    if any(o.properties.get("parameter_identity", {}).get("ffxml_sha256") is None for o in molecules):
        # a molecule that is not in the cache: openmmforcefields types it with AmberTools when the system is made
        for program in ("antechamber", "parmchk2"):
            require_program(program, "GAFF parameters of a ligand that is not in the parameter cache")
    if key not in _GENERATORS:
        _GENERATORS[key] = SystemGenerator(
            forcefields=list(ff_tuple),
            small_molecule_forcefield=LIGAND_FORCE_FIELD,
            molecules=list(molecules),
            cache=_process_local_cache(cache_p) if cache_p is not None else None,
            forcefield_kwargs={"constraints": None, "rigidWater": False},
            nonperiodic_forcefield_kwargs={"nonbondedMethod": app.NoCutoff},
        )
    return _GENERATORS[key]
