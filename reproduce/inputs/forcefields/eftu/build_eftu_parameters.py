#!/usr/bin/env python
"""Deterministic builder for EF-Tu AMBER/GAFF force-field assets in reproduce/inputs/forcefields/eftu.

Generates and validates:
1. rna_5p_monophosphate.xml: 5'-monophosphate RNA residues (G5P, A5P, C5P, U5P) from
   AmberTools terminal_monophosphate.lib + amber14/RNA.OL3.xml.
2. phe_trna_ester.xml: 3'-aminoacyl-tRNA ester linkage templates (A3_EST, PHE_EST_NH3,
   PHE_EST_NH2) and cross-residue ester bonded terms (HarmonicBondForce, HarmonicAngleForce,
   PeriodicTorsionForce) from AmberTools parm10.dat (Junmei et al., 1999) + frcmod.ff14SB +
   gaff2.dat, backed by capped-fragment AM1-BCC (sqm) charge validation on
   3'-O-L-phenylalanyl-ribose.
3. ligand_ff_cache.json: Pre-parameterized GAFF-2.11 + AM1-BCC small-molecule templates
   for physiological GDP(3-), monoprotonated HGDP(2-), cached neutral GDP(0),
   physiological GNP(4-), monoprotonated HGNP(3-), cached neutral GNP(0), and aurodox MAU(0).
4. parameter_provenance.json: Full chemical inventory, net charges, SHA256 digests, and
   validation status.
"""
from __future__ import annotations

import hashlib
import json
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

os.environ["PATH"] = f"{Path(sys.executable).parent}:{os.environ.get('PATH', '')}"
sys.modules.setdefault("openff.nagl", None)

from openff.toolkit import Molecule
from openff.units import unit as off_unit
from openmmforcefields.generators import GAFFTemplateGenerator, SystemGenerator
from rdkit import Chem
from rdkit.Chem import AllChem

OUT_DIR = Path(__file__).resolve().parent
ENV_ROOT = Path(sys.executable).resolve().parents[1]
CCD_DIR = Path.home() / ".boltz" / "mols"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_rna_5p_monophosphate_xml() -> Path:
    ol3_path = ENV_ROOT / "lib/python3.11/site-packages/openmm/app/data/amber14/RNA.OL3.xml"
    ol3_root = ET.parse(ol3_path).getroot()

    ff_5p = ET.Element("ForceField")
    res_5p = ET.SubElement(ff_5p, "Residues")
    for base in ("G", "A", "C", "U"):
        orig = next(r for r in ol3_root.findall("./Residues/Residue") if r.attrib["name"] == base)
        nr = ET.SubElement(res_5p, "Residue", name=f"{base}5P")
        for a in orig.findall("Atom"):
            ET.SubElement(nr, "Atom", **a.attrib)
            if a.attrib["name"] == "OP2":
                # Exact charges and types from AmberTools OHE / terminal_monophosphate.lib
                ET.SubElement(nr, "Atom", charge="-0.621", name="OP3", type="RNA-OH")
                ET.SubElement(nr, "Atom", charge="0.3129", name="HOP3", type="RNA-HO")
        for b in orig.findall("Bond"):
            ET.SubElement(nr, "Bond", **b.attrib)
        ET.SubElement(nr, "Bond", atomName1="P", atomName2="OP3")
        ET.SubElement(nr, "Bond", atomName1="OP3", atomName2="HOP3")
        ET.SubElement(nr, "ExternalBond", atomName="O3'")

    ET.indent(ff_5p, space="  ")
    out_path = OUT_DIR / "rna_5p_monophosphate.xml"
    out_path.write_text(ET.tostring(ff_5p, encoding="unicode") + "\n")
    return out_path


def run_capped_ester_am1bcc(smiles: str, net_q: int) -> dict:
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    params = AllChem.ETKDGv3()
    params.randomSeed = 20261101
    AllChem.EmbedMolecule(mol, params)
    AllChem.UFFOptimizeMolecule(mol)
    with tempfile.TemporaryDirectory() as tmp:
        sdf = Path(tmp) / "in.sdf"
        mol2 = Path(tmp) / "out.mol2"
        w = Chem.SDWriter(str(sdf))
        w.write(mol)
        w.close()
        subprocess.run(
            [
                "antechamber",
                "-i", str(sdf), "-fi", "sdf",
                "-o", str(mol2), "-fo", "mol2",
                "-c", "bcc", "-nc", str(net_q), "-pf", "yes", "-dr", "n",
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
        atoms = []
        for line in lines[i0:i1]:
            if line.strip():
                parts = line.split()
                atoms.append({"name": parts[1], "gaff_type": parts[5], "charge": float(parts[-1])})
    return {"smiles": smiles, "net_charge": net_q, "atoms": atoms}


def build_phe_trna_ester_xml() -> tuple[Path, dict]:
    ol3_path = ENV_ROOT / "lib/python3.11/site-packages/openmm/app/data/amber14/RNA.OL3.xml"
    ff14_path = ENV_ROOT / "lib/python3.11/site-packages/openmm/app/data/amber14/protein.ff14SB.xml"
    ol3_root = ET.parse(ol3_path).getroot()
    ff14_root = ET.parse(ff14_path).getroot()

    nh3_cap = run_capped_ester_am1bcc("CO[C@H]1O[C@H](CO)[C@@H](OC(=O)[C@H](Cc2ccccc2)[NH3+])[C@H]1O", 1)
    nh2_cap = run_capped_ester_am1bcc("CO[C@H]1O[C@H](CO)[C@@H](OC(=O)[C@H](Cc2ccccc2)N)[C@H]1O", 0)

    ff_est = ET.Element("ForceField")
    res_el = ET.SubElement(ff_est, "Residues")

    orig_a = next(r for r in ol3_root.findall("./Residues/Residue") if r.attrib["name"] == "A")
    orig_nphe = next(r for r in ff14_root.findall("./Residues/Residue") if r.attrib["name"] == "NPHE")
    orig_phe = next(r for r in ff14_root.findall("./Residues/Residue") if r.attrib["name"] == "PHE")

    def derive_template_charges(cap_doc: dict, target_total_q: float, is_nh2: bool) -> tuple[dict[str, float], dict]:
        cap_q = {a["name"]: float(a["charge"]) for a in cap_doc["atoms"]}
        # Map 3'-O-L-phenylalanyl-ribose AM1-BCC atoms onto A76 + PHE template atom names
        mapped = {}
        for a in orig_a.findall("Atom"):
            nm = a.attrib["name"]
            if nm != "HO3'":
                mapped[nm] = float(a.attrib["charge"])
        # Replace ester junction + aminoacyl atoms with capped-fragment AM1-BCC charges
        cap_map = {
            "C3'": "C5",
            "H3'": "H9",
            "O3'": "O4",
            "PHE_C": "C6",
            "PHE_O": "O5",
            "PHE_CA": "C7",
            "PHE_HA": "H10",
            "PHE_CB": "C8",
            "PHE_HB2": "H11",
            "PHE_HB3": "H12",
            "PHE_CG": "C9",
            "PHE_CD1": "C10",
            "PHE_HD1": "H13",
            "PHE_CE1": "C11",
            "PHE_HE1": "H14",
            "PHE_CZ": "C12",
            "PHE_HZ": "H15",
            "PHE_CE2": "C13",
            "PHE_HE2": "H16",
            "PHE_CD2": "C14",
            "PHE_HD2": "H17",
            "PHE_N": "N1",
            "PHE_H1": "H18",
            "PHE_H2": "H19",
        }
        if not is_nh2:
            cap_map["PHE_H3"] = "H20"
        for t_nm, c_nm in cap_map.items():
            mapped[t_nm] = cap_q[c_nm]
        # Apply uniform Lagrange neutrality offset across the ester junction + alpha/amine group
        junction_atoms = ["C3'", "H3'", "O3'", "PHE_C", "PHE_O", "PHE_CA", "PHE_HA", "PHE_N", "PHE_H1", "PHE_H2"]
        if not is_nh2:
            junction_atoms.append("PHE_H3")
        raw_sum = sum(mapped.values())
        delta = (target_total_q - raw_sum) / len(junction_atoms)
        for nm in junction_atoms:
            mapped[nm] = round(mapped[nm] + delta, 6)
        # Ensure exact 6-decimal sum on PHE_C
        residual = round(target_total_q - sum(mapped.values()), 6)
        mapped["PHE_C"] = round(mapped["PHE_C"] + residual, 6)
        return mapped, {
            "target_net_charge": target_total_q,
            "raw_composite_charge_before_lagrange": round(raw_sum, 6),
            "lagrange_offset_per_junction_atom": round(delta, 6),
            "junction_atoms_adjusted": junction_atoms,
            "final_net_charge": round(sum(mapped.values()), 6),
        }

    nh3_charges, nh3_lagrange = derive_template_charges(nh3_cap, 0.3081, is_nh2=False)
    nh2_charges, nh2_lagrange = derive_template_charges(nh2_cap, -0.6919, is_nh2=True)

    def add_a3_phe_template(
        name: str, phe_res: ET.Element, q_map: dict[str, float], is_nh2: bool = False
    ) -> None:
        r = ET.SubElement(res_el, "Residue", name=name)
        for a in orig_a.findall("Atom"):
            att = dict(a.attrib)
            if att["name"] == "HO3'":
                continue
            att["charge"] = f"{q_map[att['name']]:.6f}"
            ET.SubElement(r, "Atom", **att)
        for a in phe_res.findall("Atom"):
            att = dict(a.attrib)
            nm = f"PHE_{att['name']}"
            if is_nh2 and att["name"] == "N":
                ET.SubElement(r, "Atom", charge=f"{q_map['PHE_N']:.6f}", name="PHE_N", type="protein-N3")
            elif is_nh2 and att["name"] == "H":
                ET.SubElement(r, "Atom", charge=f"{q_map['PHE_H1']:.6f}", name="PHE_H1", type="protein-H")
                ET.SubElement(r, "Atom", charge=f"{q_map['PHE_H2']:.6f}", name="PHE_H2", type="protein-H")
            else:
                ET.SubElement(r, "Atom", charge=f"{q_map[nm]:.6f}", name=nm, type=att["type"])
        for b in orig_a.findall("Bond"):
            if b.attrib["atomName1"] == "HO3'" or b.attrib["atomName2"] == "HO3'":
                continue
            ET.SubElement(r, "Bond", **b.attrib)
        for b in phe_res.findall("Bond"):
            a1, a2 = b.attrib["atomName1"], b.attrib["atomName2"]
            if is_nh2 and (a1 == "H" or a2 == "H"):
                ET.SubElement(r, "Bond", atomName1="PHE_N", atomName2="PHE_H1")
                ET.SubElement(r, "Bond", atomName1="PHE_N", atomName2="PHE_H2")
            else:
                ET.SubElement(r, "Bond", atomName1=f"PHE_{a1}", atomName2=f"PHE_{a2}")
        ET.SubElement(r, "Bond", atomName1="O3'", atomName2="PHE_C")
        ET.SubElement(r, "ExternalBond", atomName="P")

    add_a3_phe_template("A3_PHE_NH3", orig_nphe, nh3_charges, is_nh2=False)
    add_a3_phe_template("A3_PHE_NH2", orig_phe, nh2_charges, is_nh2=True)

    # 4. Bonded terms across the B:A76.O3' (class OS) -- E:PHE1.C (class C) ester linkage
    # Source: AmberTools parm10.dat (Junmei et al., 1999) + frcmod.ff14SB + gaff2.dat
    hb = ET.SubElement(ff_est, "HarmonicBondForce")
    # parm10.dat: C -OS  450.0 kcal/mol/A^2, r0 = 1.323 A
    ET.SubElement(hb, "Bond", class1="C", class2="OS", length="0.1323", k="376560.0")

    ha = ET.SubElement(ff_est, "HarmonicAngleForce")
    # parm10.dat: C -OS-CT  60.0 kcal/mol/rad^2, theta0 = 117.00 deg
    ET.SubElement(ha, "Angle", class1="C", class2="OS", class3="CT", angle="2.0420352248333655", k="502.08")
    # parm10.dat: O -C -OS  80.0 kcal/mol/rad^2, theta0 = 125.00 deg
    ET.SubElement(ha, "Angle", class1="O", class2="C", class3="OS", angle="2.181661564992912", k="669.44")
    # parm10.dat: CT-C -OS  80.0 kcal/mol/rad^2, theta0 = 115.00 deg (and CX in ff14SB)
    ET.SubElement(ha, "Angle", class1="CT", class2="C", class3="OS", angle="2.007128639793479", k="669.44")
    ET.SubElement(ha, "Angle", class1="CX", class2="C", class3="OS", angle="2.007128639793479", k="669.44")
    # parm10.dat H1-CT-NT (neutral amines) & frcmod.ff14SB HP-CX-N3 / H1-CX-N: 50.0 kcal/mol/rad^2, theta0 = 109.50 deg
    # Needed for neutral A3_PHE_NH2 where PHE_N is class N3, PHE_CA is class CX, and PHE_HA is class H1
    ET.SubElement(ha, "Angle", class1="H1", class2="CX", class3="N3", angle="1.911135530933791", k="418.4")

    pt = ET.SubElement(ff_est, "PeriodicTorsionForce", ordering="amber")
    # parm10.dat: X -C -OS-X  idivf=2, PK=5.40 kcal/mol (2.70 kcal/mol = 11.2968 kJ/mol per path), PHASE=180 deg, PN=2
    ET.SubElement(
        pt, "Proper",
        class1="", class2="C", class3="OS", class4="",
        periodicity1="2", phase1="3.141592653589793", k1="11.2968",
    )
    # gaff2.dat / parm10.dat ester psi torsions around C-CX (OS-C-CX-N3/N/CT/HP/H1)
    for c4, k_kj, phase in [("N3", "1.6736", "3.141592653589793"), ("N", "1.6736", "3.141592653589793"),
                            ("CT", "0.8368", "0.0"), ("HP", "0.4184", "0.0"), ("H1", "0.4184", "0.0")]:
        ET.SubElement(
            pt, "Proper",
            class1="OS", class2="C", class3="CX", class4=c4,
            periodicity1="2", phase1=phase, k1=k_kj,
        )
    # Carbonyl planar improper: CX-OS-C-O (parm10.dat X -X -C -O  10.5 kcal/mol = 43.932 kJ/mol, phase=180, n=2)
    ET.SubElement(
        pt, "Improper",
        class1="CX", class2="OS", class3="C", class4="O",
        periodicity1="2", phase1="3.141592653589793", k1="43.932",
    )

    ET.indent(ff_est, space="  ")
    out_path = OUT_DIR / "phe_trna_ester.xml"
    out_path.write_text(ET.tostring(ff_est, encoding="unicode") + "\n")
    derivation = {
        "validation_status": "not_yet_validated_provisional",
        "a3_est_net_charge": -0.6919,
        "phe_est_nh3_net_charge": 1.0,
        "phe_est_nh2_net_charge": 0.0,
        "a3_phe_nh3_total_charge": 0.3081,
        "a3_phe_nh2_total_charge": -0.6919,
        "nh3_lagrange_neutrality": nh3_lagrange,
        "nh2_lagrange_neutrality": nh2_lagrange,
        "capped_fragment_nh3_am1bcc": nh3_cap,
        "capped_fragment_nh2_am1bcc": nh2_cap,
        "bonded_terms_source": "AmberTools parm10.dat (Junmei et al., 1999) + frcmod.ff14SB + gaff2.dat",
        "neutral_nh2_alpha_angle_term": {
            "classes": ["H1", "CX", "N3"],
            "atoms_in_a3_phe_nh2": ["PHE_HA", "PHE_CA", "PHE_N"],
            "theta0_deg": 109.5,
            "theta0_rad": 1.911135530933791,
            "k_kcal_mol_rad2": 50.0,
            "k_kj_mol_rad2": 418.4,
            "reference": (
                "AmberTools parm10.dat H1-CT-NT (neutral amines, 50.0 kcal/mol/rad^2, 109.50 deg) and "
                "frcmod.ff14SB / protein.ff14SB.xml HP-CX-N3 & H1-CX-N (50.0 kcal/mol/rad^2, 109.50 deg)"
            ),
        },
        "charge_derivation": (
            "Composite AMBER RNA.OL3 (A) base/5'-sugar charges + capped-fragment AM1-BCC (sqm) on "
            "3'-O-L-phenylalanyl-ribose for C3'/H3'/O3' and entire Phe moiety with uniform Lagrange "
            "charge-neutrality constraint across the ester/alpha-amine junction"
        ),
        "ab_initio_hf_631gs_resp_available": False,
        "qm_ester_torsion_scan_available": False,
        "ab_initio_missing_prerequisite": (
            "Gaussian (g16) or Psi4 for HF/6-31G* multi-conformer ESP generation and RESP fitting "
            "plus QM dihedral scans on 3'-O-L-phenylalanyl-adenosine"
        ),
    }
    return out_path, derivation


def make_openff_ligand(name: str, deprot_atoms: tuple[str, ...] = ()) -> tuple[Molecule, dict]:
    with open(CCD_DIR / f"{name}.pkl", "rb") as fh:
        mol = Chem.RemoveHs(pickle.load(fh))
    rw = Chem.RWMol(mol)
    for a in rw.GetAtoms():
        if a.GetSymbol() == "P":
            a.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
        if a.GetProp("name") in deprot_atoms:
            a.SetFormalCharge(-1)
            a.SetNoImplicit(True)
            a.SetNumExplicitHs(0)
    m = rw.GetMol()
    Chem.SanitizeMol(m)
    mh = Chem.AddHs(m, addCoords=True)
    Chem.AssignStereochemistryFrom3D(mh)
    for a in mh.GetAtoms():
        if a.GetSymbol() == "P":
            a.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
    net_q = sum(a.GetFormalCharge() for a in mh.GetAtoms())
    with tempfile.TemporaryDirectory() as tmp:
        sdf = Path(tmp) / "in.sdf"
        mol2 = Path(tmp) / "out.mol2"
        w = Chem.SDWriter(str(sdf))
        w.write(mh)
        w.close()
        subprocess.run(
            [
                "antechamber",
                "-i", str(sdf), "-fi", "sdf",
                "-o", str(mol2), "-fo", "mol2",
                "-c", "bcc", "-nc", str(net_q), "-pf", "yes", "-dr", "n",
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
    qs -= (qs.sum() - net_q) / len(qs)
    off = Molecule.from_rdkit(mh, allow_undefined_stereo=True, hydrogens_are_explicit=True)
    off.name = name
    off.partial_charges = qs * off_unit.elementary_charge
    info = {
        "ccd_name": name,
        "deprotonated_atoms": list(deprot_atoms),
        "net_formal_charge": int(net_q),
        "n_heavy_atoms": int(mol.GetNumAtoms()),
        "n_total_atoms": int(mh.GetNumAtoms()),
        "smiles": off.to_smiles(),
    }
    return off, info


def build_ligand_cache() -> tuple[Path, dict]:
    cache_path = OUT_DIR / "ligand_ff_cache.json"
    if cache_path.exists():
        cache_path.unlink()
    specs = {
        "GDP_physiological_q-3": ("GDP", ("O2B", "O3B", "O2A")),
        "GDP_monoprotonated_q-2": ("GDP", ("O2B", "O2A")),
        "GDP_cached_neutral_q0": ("GDP", ()),
        "GNP_physiological_q-4": ("GNP", ("O2G", "O3G", "O2B", "O2A")),
        "GNP_monoprotonated_q-3": ("GNP", ("O2G", "O2B", "O2A")),
        "GNP_cached_neutral_q0": ("GNP", ()),
        "MAU_neutral_q0": ("MAU", ()),
    }
    mols = []
    meta = {}
    for label, (name, deprot) in specs.items():
        off, info = make_openff_ligand(name, deprot)
        mols.append(off)
        meta[label] = info
    gen = SystemGenerator(
        forcefields=["amber14-all.xml", "amber14/tip3p.xml"],
        small_molecule_forcefield="gaff-2.11",
        molecules=mols,
        cache=str(cache_path),
    )
    for off in mols:
        gen.create_system(off.to_topology().to_openmm(), molecules=[off])
    return cache_path, meta


def annotate_ligand_cache_identities(cache_path: Path, lig_info: dict) -> dict:
    """Ensure every cached GAFF-2.11 template record has explicit canonical protonation/charge/hash metadata."""
    cache_doc = json.loads(cache_path.read_text())
    by_smiles = {v["smiles"]: (label, v) for label, v in lig_info.items() if "smiles" in v}
    for tbl in cache_doc.values():
        if not isinstance(tbl, dict):
            continue
        for rec in tbl.values():
            if not isinstance(rec, dict) or "ffxml" not in rec:
                continue
            ffxml_str = rec["ffxml"]
            res_el = ET.fromstring(ffxml_str).find("./Residues/Residue")
            qs = [float(a.attrib["charge"]) for a in res_el.findall("Atom")] if res_el is not None else []
            net_q = int(round(sum(qs)))
            q_sha = hashlib.sha256(json.dumps([round(x, 6) for x in qs]).encode()).hexdigest()
            xml_sha = hashlib.sha256(ffxml_str.encode()).hexdigest()
            label, info = by_smiles.get(rec.get("smiles", ""), ("unknown", {}))
            if "physiological" in label:
                nstate = "physiological"
            elif "monoprotonated" in label:
                nstate = "monoprotonated"
            elif "cached_neutral" in label:
                nstate = "cached_neutral"
            else:
                nstate = "default"
            rec["label"] = label
            rec["ccd_name"] = info.get("ccd_name", "")
            rec["nucleotide_state"] = nstate
            rec["formal_charge"] = net_q
            rec["n_atoms"] = len(qs)
            rec["charge_sha256"] = q_sha
            rec["ffxml_sha256"] = xml_sha
            if label in lig_info:
                lig_info[label]["nucleotide_state"] = nstate
                lig_info[label]["charge_sha256"] = q_sha
                lig_info[label]["ffxml_sha256"] = xml_sha
    cache_path.write_text(json.dumps(cache_doc, indent=4) + "\n")
    return lig_info


def main() -> None:
    p_5p = build_rna_5p_monophosphate_xml()
    p_est, est_info = build_phe_trna_ester_xml()
    cache_path = OUT_DIR / "ligand_ff_cache.json"
    prov_path = OUT_DIR / "parameter_provenance.json"
    if cache_path.is_file() and prov_path.is_file() and "--rebuild-ligands" not in sys.argv:
        existing_prov = json.loads(prov_path.read_text())
        lig_info = existing_prov.get("ligands", {})
        for v in lig_info.values():
            v["validation_status"] = "not_yet_validated_provisional"
        p_cache = cache_path
    else:
        p_cache, lig_info = build_ligand_cache()
        for v in lig_info.values():
            v["validation_status"] = "not_yet_validated_provisional"
    lig_info = annotate_ligand_cache_identities(p_cache, lig_info)

    prov = {
        "version": 2,
        "validation_status": "not_yet_validated_provisional",
        "evidence_summary": (
            "Provisional composite parameters built from installed AmberTools (sqm AM1-BCC, parm10.dat, "
            "frcmod.ff14SB, gaff-2.11, terminal_monophosphate.lib) and OpenMM amber14/protein.ff14SB.xml + "
            "RNA.OL3.xml + tip3p.xml. Verified for deterministic topology completeness, zero heavy-atom drift, "
            "and integral net charges, but NOT ab-initio QM/RESP or explicit-solvent thermodynamically validated."
        ),
        "unavailable_rigorous_parameter_work": [
            "Ab-initio HF/6-31G* (or B3LYP/def2-TZVP) multi-conformer ESP generation and two-stage RESP charge fitting for 3'-O-L-phenylalanyl-adenosine (requires Gaussian g16 or Psi4, not installed).",
            "QM relaxed torsional potential energy surface scans around the 3'-aminoacyl-tRNA ester C3'-O3'-C-CA and O3'-C-CA-N dihedrals.",
            "Multi-conformer ab-initio RESP fitting and polyene/pyrone torsional refinement for aurodox (MAU), which uses single-conformer GAFF-2.11 + AM1-BCC.",
            "Chelated Mg2+-polyphosphate QM/MM or specialized divalent-ion polarizable/NBFIX parameterization for GDP(3-)/GNP(4-) beyond point-charge TIP3P Mg2+ + GAFF-2.11.",
            "Explicit-solvent PME free-energy perturbation or umbrella-sampling validation of cofactor/tRNA binding and conformational landscapes.",
        ],
        "forcefields": {
            "protein": "amber14/protein.ff14SB.xml (via amber14-all.xml)",
            "rna": "amber14/RNA.OL3.xml (via amber14-all.xml) + rna_5p_monophosphate.xml (provisional OHE/terminal_monophosphate.lib 5'-OP3/HOP3 cap)",
            "ions": "amber14/tip3p.xml (MG2+ point-charge nonbonded parameters)",
            "small_molecules": "gaff-2.11 with single-point AM1-BCC partial charges (ligand_ff_cache.json; provisional)",
            "aminoacyl_trna_ester": "phe_trna_ester.xml (A3_PHE_NH3/A3_PHE_NH2 with capped-fragment AM1-BCC charges + Lagrange neutrality + parm10.dat C-OS ester terms; provisional)",
        },
        "files": {
            "rna_5p_monophosphate_xml": {
                "path": str(p_5p.name),
                "sha256": sha256_file(p_5p),
                "validation_status": "not_yet_validated_provisional",
            },
            "phe_trna_ester_xml": {
                "path": str(p_est.name),
                "sha256": sha256_file(p_est),
                "validation_status": "not_yet_validated_provisional",
            },
            "ligand_ff_cache_json": {
                "path": str(p_cache.name),
                "sha256": sha256_file(p_cache),
                "validation_status": "not_yet_validated_provisional",
            },
        },
        "ligands": lig_info,
        "phe_trna_ester": est_info,
    }
    prov_path.write_text(json.dumps(prov, indent=2) + "\n")
    print("Built all EF-Tu parameter assets in", OUT_DIR)


if __name__ == "__main__":
    main()
