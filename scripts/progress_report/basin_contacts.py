#!/usr/bin/env python
"""Molecular mechanism of each basin: hydrogen bonds, contacts, salt bridges and named geometry, reweighted.

For every target of the basin map (``basin_structures.py``'s ``selection.json``) and every cell (method) of it,
the dumped structures that fall in each basin are read with that cell's importance weights and turned into
features:

* protein-ligand hydrogen bonds: donor-acceptor heavy atoms within 3.5 A. The dumps carry no hydrogens, so the
  default criterion is distance only; ``--hbond-angle 90`` adds a heavy-atom antecedent angle (every X-D...A and
  Y-A...D angle at least that many degrees, X and Y the heavy atoms bonded to the donor D and acceptor A);
* ligand contacts per residue (any heavy-atom pair within 4 A) and each pocket residue's closest approach;
* salt bridges (a cationic and an anionic group within 4 A: Lys NZ, Arg NE/NH*, the chain N terminus; Asp, Glu,
  the C terminus; ligand groups from the ligand's chemistry) and metal coordination (within 2.8 A);
* intra-protein hydrogen bonds and salt bridges, kept only where their occupancy changes between basins by at
  least ``--switch-min`` (the switching ones);
* the named distances, angles, dihedrals, contacts and helix fractions of ``data/paper/basin_features.yaml``.

Ligand donors, acceptors and charged groups come from the Boltz CCD molecule of the ligand (``~/.boltz/mols``,
RDKit feature definitions, phosphate and carboxylate oxygens added); without it every ligand N and O counts as
both donor and acceptor and the ligand has no charged group (the output says which).

Each feature gets, per basin, the weighted mean over the basin's members (self-normalised importance weights of
one cell, the weights ``basin_structures`` gives a dumped structure: the reweighted weight of its CV sample),
the Kish effective sample size, a bootstrap standard error (members resampled with replacement), weighted
quantiles for continuous features, and its value in the basin's representative (the structure the page and the
paper show, ``selection.json`` ``rep``). Each basin lists the features that separate it from the dominant basin
(basin 1 of the map; basin 1 itself is compared with basin 2), and the output lists the interactions held in
every basin.

Members (``--members``): ``all`` (default) re-reads the cell's CV samples (``fes2d.load``, the page's weights)
and takes every dumped structure whose sample lies in the basin on the map's grid, matched as
``basin_structures.select_target`` matches them (dump round, rung, walker; torn chains dropped), up to
``--max-per-basin`` drawn uniformly at random. ``selection`` uses only the members ``basin_structures`` saved
(at most 48 per basin, all cells pooled) and needs no CV dump. A target missing from the map is built with
``basin_structures.select_target`` when ``--build-missing`` is given (its map is written beside the output).

    python scripts/progress_report/basin_contacts.py --targets mek1 --methods iid
    python scripts/progress_report/basin_contacts.py --build-missing        # every target (Slurm: run_basin_contacts.slurm)

Writes ``outputs/analysis/basin_contacts/<target>/<method>.json`` and ``<target>/summary.md``. Read-only on the
run data and on the outputs of ``basin_structures``.
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import math
import os
import pickle
import re
import sys
import time
import zlib
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

DEFAULT_SELECTION = _REPO / "outputs/analysis/basin_structures/selection.json"
DEFAULT_OUT = _REPO / "outputs/analysis/basin_contacts"
DEFAULT_FEATURES = _REPO / "data/paper/basin_features.yaml"
BASIN_FES = _REPO / "outputs/analysis/basin_fes"
MOLS_DIR = Path(os.environ.get("BOLTZ_CACHE", "~/.boltz")).expanduser() / "mols"

HBOND_A = 3.5
CONTACT_A = 4.0
SALT_A = 4.0
COORD_A = 2.8
POCKET_A = 6.0  # a residue this close to a ligand in any member gets a closest-approach feature
BOND_A = 1.9  # heavy atoms closer than this in the template are bonded (antecedents of the angle test)
BB_SEP = 3  # backbone-backbone hydrogen bonds need residues at least this far apart in sequence
SWITCH_MIN = 0.25  # an intra-protein interaction is kept when its occupancy differs by this much between basins
LIGAND_MIN = 0.05  # a ligand interaction is kept when some basin holds it this often (or a representative has it)
DELTA_MIN = 0.2  # a binary feature separates two basins when its occupancy differs by this much
EFFECT_MIN = 1.0  # a continuous one when the difference is this many pooled standard deviations ...
ABS_MIN = {"A": 0.5, "deg": 15.0, "frac": 0.2}  # ... and at least this large in its unit
Z_MIN = 2.0  # and the difference is at least this many standard errors
N_BOOT = 400
MAX_PER_BASIN = 1000
MIN_MEMBERS = 3
N_TOP = 25
SEED = 20261019

METALS = frozenset("MG MN ZN CA NA K FE CO NI CU CD SR BA LI".split())
BB = ("N", "CA", "C", "O")
SC_DONORS = {"ARG": ("NE", "NH1", "NH2"), "ASN": ("ND2",), "GLN": ("NE2",), "HIS": ("ND1", "NE2"), "LYS": ("NZ",),
             "SER": ("OG",), "THR": ("OG1",), "TYR": ("OH",), "TRP": ("NE1",)}
SC_ACCEPTORS = {"ASP": ("OD1", "OD2"), "GLU": ("OE1", "OE2"), "ASN": ("OD1",), "GLN": ("OE1",), "HIS": ("ND1", "NE2"),
                "SER": ("OG",), "THR": ("OG1",), "TYR": ("OH",)}
CATIONIC = {"LYS": ("NZ",), "ARG": ("NE", "NH1", "NH2")}
ANIONIC = {"ASP": ("OD1", "OD2"), "GLU": ("OE1", "OE2")}
#: Chemically equivalent atoms share one label, so an interaction does not split between them.
SYMMETRIC = {("ASP", "OD1"): "OD*", ("ASP", "OD2"): "OD*", ("GLU", "OE1"): "OE*", ("GLU", "OE2"): "OE*",
             ("ARG", "NH1"): "NH*", ("ARG", "NH2"): "NH*"}
RING = {"PHE": ("CG", "CD1", "CD2", "CE1", "CE2", "CZ"), "TYR": ("CG", "CD1", "CD2", "CE1", "CE2", "CZ"),
        "TRP": ("CG", "CD1", "CD2", "NE1", "CE2", "CE3", "CZ2", "CZ3", "CH2"), "HIS": ("CG", "ND1", "CD2", "CE1", "NE2")}
NAMED_KINDS = ("distance", "mindist", "angle", "dihedral", "hbond", "contact", "saltbridge", "helix")
#: Feature kind -> (value type, unit). ``binary`` is an occupancy in [0, 1].
VALUE_TYPE = {"distance": ("linear", "A"), "mindist": ("linear", "A"), "angle": ("linear", "deg"),
              "dihedral": ("circular", "deg"), "hbond": ("binary", ""), "contact": ("binary", ""),
              "saltbridge": ("binary", ""), "coord": ("binary", ""), "helix": ("linear", "frac")}


def log(*a: Any) -> None:
    print(*a, flush=True)


# ----------------------------------------------------------------------------- topology
@dataclass
class Topology:
    """Atoms of a dump in file order (the order of ``all_walkers.npz`` ``coords``) and their residues."""

    chain: np.ndarray
    resseq: np.ndarray
    resname: np.ndarray
    name: np.ndarray
    element: np.ndarray
    kind: np.ndarray  # protein | nucleic | ligand | ion | water, per atom
    res: np.ndarray  # residue index per atom
    residues: list[dict[str, Any]]

    @property
    def n(self) -> int:
        return len(self.name)


def _residue_kind(r: Any) -> str:
    import gemmi

    if r.is_water():
        return "water"
    info = gemmi.find_tabulated_residue(r.name)
    et = r.entity_type
    if et == gemmi.EntityType.Polymer or (et == gemmi.EntityType.Unknown and info is not None and (info.is_amino_acid() or info.is_nucleic_acid())):
        return "nucleic" if info is not None and info.is_nucleic_acid() else "protein"
    if len(r) == 1 and r[0].element.name.upper() in METALS:
        return "ion"
    return "ligand"


def read_topology(path: str | Path) -> Topology:
    """Topology of one mmCIF dump; chain types from its entities (Boltz chain types since 188b9cd)."""
    import gemmi

    st = gemmi.read_structure(str(path))
    st.setup_entities()
    rows: list[tuple] = []
    residues: list[dict[str, Any]] = []
    for ch in st[0]:
        for r in ch:
            kind = _residue_kind(r)
            i0 = len(rows)
            for a in r:
                rows.append((ch.name, r.seqid.num, r.name, a.name, a.element.name.upper(), kind, len(residues)))
            residues.append({"chain": ch.name, "resseq": int(r.seqid.num), "resname": r.name, "kind": kind,
                             "atoms": np.arange(i0, len(rows))})
    cols = list(zip(*rows))
    return Topology(chain=np.array(cols[0]), resseq=np.array(cols[1], dtype=int), resname=np.array(cols[2]),
                    name=np.array(cols[3]), element=np.array(cols[4]), kind=np.array(cols[5]),
                    res=np.array(cols[6], dtype=int), residues=residues)


def read_coords(path: str | Path) -> tuple[np.ndarray, list[str]]:
    """Coordinates of an mmCIF in file order, with the atom names (to check against a topology)."""
    import gemmi

    st = gemmi.read_structure(str(path))
    xyz, names = [], []
    for ch in st[0]:
        for r in ch:
            for a in r:
                xyz.append(a.pos.tolist())
                names.append(a.name)
    return np.asarray(xyz, dtype=np.float32), names


# ----------------------------------------------------------------------------- ligand chemistry
@lru_cache(maxsize=None)
def _feature_factory():
    from rdkit import RDConfig
    from rdkit.Chem import ChemicalFeatures

    return ChemicalFeatures.BuildFeatureFactory(os.path.join(RDConfig.RDDataDir, "BaseFeatures.fdef"))


def ligand_chemistry(resname: str, names: list[str], elements: list[str], mols_dir: Path = MOLS_DIR) -> dict[str, Any]:
    """Donor and acceptor atom names and charged groups (label -> atom names) of one ligand residue.

    From the Boltz CCD molecule (``<mols_dir>/<resname>.pkl``, atoms named as in the dumps): RDKit donors and
    acceptors restricted to N and O; cations from RDKit's basic groups (amines, amidines, guanidines; not
    imidazoles); anions from its acidic groups plus the terminal oxygens of each phosphorus (by phosphorus) and of
    each carboxylate. Without the molecule every N and O is donor and acceptor, and there is no charged group.
    """
    out: dict[str, Any] = {"donors": set(), "acceptors": set(), "cations": {}, "anions": {}, "source": "elements"}
    path = mols_dir / f"{resname}.pkl"
    mol = None
    if path.is_file():
        try:
            with open(path, "rb") as fh:
                mol = pickle.load(fh)
        except Exception as exc:  # noqa: BLE001
            log(f"  {resname}: cannot read {path}: {type(exc).__name__}: {exc}")
    have = set(names)
    if mol is not None:
        mnames = [a.GetProp("name") if a.HasProp("name") else "" for a in mol.GetAtoms()]
        if not have <= set(mnames) | {""}:
            log(f"  {resname}: CCD molecule atom names differ from the dump's; element rules used")
            mol = None
    if mol is None:
        for nm, el in zip(names, elements):
            if el in ("N", "O"):
                out["donors"].add(nm)
                out["acceptors"].add(nm)
        return out
    out["source"] = f"CCD molecule {path}"
    sym = [a.GetSymbol().upper() for a in mol.GetAtoms()]
    try:
        feats = _feature_factory().GetFeaturesForMol(mol)
    except Exception as exc:  # noqa: BLE001
        log(f"  {resname}: RDKit features failed ({type(exc).__name__}: {exc}); element rules used")
        return ligand_chemistry(resname, names, elements, mols_dir=Path("/nonexistent"))
    for f in feats:
        ids = [i for i in f.GetAtomIds() if mnames[i] in have]
        fam = f.GetFamily()
        if fam in ("Donor", "Acceptor"):
            for i in ids:
                if sym[i] in ("N", "O"):
                    out["donors" if fam == "Donor" else "acceptors"].add(mnames[i])
        elif fam == "PosIonizable" and f.GetType() != "Imidazole":
            ns = [mnames[i] for i in ids if sym[i] == "N"]
            if ns:
                out["cations"][",".join(ns)] = ns
        elif fam == "NegIonizable":
            os_ = [mnames[i] for i in ids if sym[i] == "O"]
            if os_:
                out["anions"][",".join(os_)] = os_
    for a in mol.GetAtoms():
        if a.GetSymbol() in ("P", "S") or (a.GetSymbol() == "C" and sum(n.GetSymbol() == "O" for n in a.GetNeighbors()) == 2):
            term = [n for n in a.GetNeighbors() if n.GetSymbol() == "O" and n.GetDegree() == 1]
            if a.GetSymbol() == "C" and len(term) != 2:
                continue  # an ester or a lone carbonyl, not a carboxylate
            if a.GetSymbol() == "S" and not any(n.GetTotalNumHs() or n.GetFormalCharge() < 0 for n in term):
                continue  # a sulfone or sulfoxide, not an acid
            names_o = [mnames[n.GetIdx()] for n in term if mnames[n.GetIdx()] in have]
            if names_o and not any(set(names_o) <= set(v) for v in out["anions"].values()):
                out["anions"][mnames[a.GetIdx()]] = names_o
    return out


# ----------------------------------------------------------------------------- selections and named features
def _numbers(head: str) -> set[int] | None:
    if not re.fullmatch(r"-?\d+(--?\d+)?(\+-?\d+(--?\d+)?)*", head):
        return None
    out: set[int] = set()
    for part in head.split("+"):
        m = re.fullmatch(r"(-?\d+)(?:-(-?\d+))?", part)
        a, b = int(m.group(1)), int(m.group(2) or m.group(1))
        out |= set(range(a, b + 1))
    return out


def _atom_match(nm: str, resname: str, pats: list[str]) -> bool:
    for p in pats:
        p = p.strip()
        if p == "*" or (p == "sc" and nm not in BB + ("OXT",)) or (p == "bb" and nm in BB) or (p == "ring" and nm in RING.get(resname, ())):
            return True
        if fnmatch.fnmatchcase(nm, p):
            return True
    return False


def select_atoms(spec: str, topo: Topology, offset: int = 0) -> np.ndarray:
    """Heavy-atom indices of a selection string (grammar in ``data/paper/basin_features.yaml``).

    ``"159:O"``, ``"31-36:CA"``, ``"31-36+40:sc"``: protein residues by number in the target's numbering
    (model number + ``offset``); ``"FZC:N24"``: residues of that name; ``"LIGAND:*"``: every ligand residue;
    optional chain prefix ``"A/"``; atoms a comma list of shell patterns or ``*``, ``sc``, ``bb``, ``ring``.
    """
    s = spec.strip()
    chain = None
    if "/" in s:
        chain, s = s.split("/", 1)
    head, _, atoms = s.partition(":")
    pats = (atoms or "*").split(",")
    nums = _numbers(head)
    picked = []
    for r in topo.residues:
        if chain is not None and r["chain"] != chain:
            continue
        if nums is not None:
            ok = r["kind"] == "protein" and (r["resseq"] + offset) in nums
        elif head == "LIGAND":
            ok = r["kind"] == "ligand"
        else:
            ok = r["resname"] == head
        if ok:
            picked += [int(i) for i in r["atoms"] if topo.element[i] != "H" and _atom_match(str(topo.name[i]), r["resname"], pats)]
    return np.array(sorted(picked), dtype=int)


def min_pair_distance(X: np.ndarray, ia: np.ndarray, ib: np.ndarray, budget: int = 4_000_000) -> np.ndarray:
    """Closest distance between atom sets ``ia`` and ``ib`` in every frame of ``X`` ``(F, N, 3)``, in frame chunks."""
    out = np.empty(len(X))
    step = max(1, budget // max(1, len(ia) * len(ib)))
    for s in range(0, len(X), step):
        a, b = X[s:s + step, ia], X[s:s + step, ib]
        d = np.sqrt(((a[:, :, None, :] - b[:, None, :, :]) ** 2).sum(-1))
        out[s:s + step] = d.reshape(len(a), -1).min(1)
    return out


def dihedral(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> np.ndarray:
    """Dihedral angle (degrees, -180..180) of four points, each ``(F, 3)``."""
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    b1n = b1 / np.linalg.norm(b1, axis=-1, keepdims=True)
    v = b0 - (b0 * b1n).sum(-1, keepdims=True) * b1n
    w = b2 - (b2 * b1n).sum(-1, keepdims=True) * b1n
    x = (v * w).sum(-1)
    y = (np.cross(b1n, v) * w).sum(-1)
    return np.degrees(np.arctan2(y, x))


def angle(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
    u, v = p0 - p1, p2 - p1
    c = (u * v).sum(-1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1))
    return np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))


def resolve_config(cfg: dict[str, Any], target: str) -> dict[str, Any] | None:
    """A target's entry with ``extends`` (a template or another target) merged in; features of the target win."""
    targets, templates = cfg.get("targets") or {}, cfg.get("templates") or {}
    entry = targets.get(target)
    if entry is None:
        return None
    seen = {target}
    merged = {k: v for k, v in entry.items() if k != "features"}
    feats = dict(entry.get("features") or {})
    parent = entry.get("extends")
    while parent:
        if parent in seen:
            raise ValueError(f"basin_features: 'extends' loops at {parent}")
        seen.add(parent)
        base = templates.get(parent) or targets.get(parent)
        if base is None:
            raise ValueError(f"basin_features: {target} extends unknown {parent!r}")
        for k, v in base.items():
            if k not in ("features", "extends"):
                merged.setdefault(k, v)
        feats = {**(base.get("features") or {}), **feats}
        parent = base.get("extends")
    merged["features"] = feats
    merged.setdefault("offset", 0)
    return merged


def named_features(spec: dict[str, Any], topo: Topology, X: np.ndarray, offset: int) -> tuple[dict[str, np.ndarray], dict[str, dict], dict[str, str]]:
    """Values of the configured features in every frame of ``X``; ``(values, info, skipped)``."""
    vals: dict[str, np.ndarray] = {}
    info: dict[str, dict] = {}
    skipped: dict[str, str] = {}
    for name, f in (spec or {}).items():
        kind = f.get("kind")
        if kind not in NAMED_KINDS:
            skipped[name] = f"unknown kind {kind!r}"
            continue
        vtype, unit = VALUE_TYPE[kind]
        meta = {"kind": kind, "scope": "named", "type": vtype, "unit": unit, "note": f.get("note", "")}
        if kind == "helix":
            lo, hi = (int(v) for v in f["range"])
            pairs = []
            for i in range(lo, hi - 3):
                o, n4 = select_atoms(f"{i}:O", topo, offset), select_atoms(f"{i + 4}:N", topo, offset)
                if len(o) == 1 and len(n4) == 1:
                    pairs.append((o[0], n4[0]))
            if not pairs:
                skipped[name] = f"no backbone O/N in {lo}-{hi}"
                continue
            o, n4 = np.array(pairs).T
            d = np.linalg.norm(X[:, o] - X[:, n4], axis=-1)
            vals[name] = (d <= HBOND_A).mean(1)
            meta["atoms"] = f"i->i+4 O-N over {lo}-{hi} ({len(pairs)} pairs)"
            info[name] = meta
            continue
        sels = [str(s) for s in f.get("sel") or []]
        need = {"angle": 3, "dihedral": 4}.get(kind, 2)
        if len(sels) != need:
            skipped[name] = f"{kind} needs {need} selections, got {len(sels)}"
            continue
        idx = [select_atoms(s, topo, offset) for s in sels]
        empty = [s for s, ix in zip(sels, idx) if len(ix) == 0]
        if empty:
            skipped[name] = f"empty selection {empty}"
            continue
        meta["atoms"] = " | ".join(sels)
        cent = [X[:, ix].mean(1) for ix in idx]
        if kind == "distance":
            v = np.linalg.norm(cent[0] - cent[1], axis=-1)
        elif kind == "angle":
            v = angle(*cent)
        elif kind == "dihedral":
            v = dihedral(*cent)
        else:
            d = min_pair_distance(X, idx[0], idx[1])
            cut = float(f.get("cutoff", HBOND_A if kind == "hbond" else CONTACT_A))
            if kind == "mindist":
                v = d
            else:
                v = (d <= cut).astype(float)
                meta["cutoff_A"] = cut
        vals[name] = np.asarray(v, dtype=float)
        info[name] = meta
    return vals, info, skipped


# ----------------------------------------------------------------------------- discovered interactions
class Extractor:
    """Hydrogen bonds, salt bridges, ligand contacts and metal coordination of every frame of one topology."""

    def __init__(self, topo: Topology, offset: int = 0, mols_dir: Path = MOLS_DIR, hbond_angle: float | None = None):
        self.topo, self.offset, self.hbond_angle = topo, offset, hbond_angle
        heavy = topo.element != "H"
        n_prot_chains = len({r["chain"] for r in topo.residues if r["kind"] == "protein"})
        resnames = [r["resname"] for r in topo.residues if r["kind"] in ("ligand", "ion")]
        self.res_label = []
        for r in topo.residues:
            if r["kind"] == "protein":
                lab = f"{r['resname'].title()}{r['resseq'] + offset}"
                self.res_label.append(f"{r['chain']}/{lab}" if n_prot_chains > 1 else lab)
            elif r["kind"] == "nucleic":
                self.res_label.append(f"{r['chain']}/{r['resname']}{r['resseq']}")
            else:
                dup = resnames.count(r["resname"]) > 1
                self.res_label.append(f"{r['resname']}/{r['chain']}" if dup else r["resname"])
        # one label per atom; equivalent atoms share it
        self.labels: list[str] = []
        lab_res: list[int] = []
        lab_index: dict[str, int] = {}
        self.lab_id = np.full(topo.n, -1, dtype=np.int64)
        for i in np.flatnonzero(heavy):
            r = topo.residues[topo.res[i]]
            nm = SYMMETRIC.get((r["resname"], str(topo.name[i])), str(topo.name[i])) if r["kind"] == "protein" else str(topo.name[i])
            lab = f"{self.res_label[topo.res[i]]}:{nm}"
            if lab not in lab_index:
                lab_index[lab] = len(self.labels)
                self.labels.append(lab)
                lab_res.append(int(topo.res[i]))
            self.lab_id[i] = lab_index[lab]
        self.lab_res = np.array(lab_res, dtype=np.int64)
        # protein donors, acceptors and charged groups
        don, acc, groups = [], [], []  # groups: (label, atoms, sign)
        prot_res = [k for k, r in enumerate(topo.residues) if r["kind"] == "protein"]
        firsts = {}
        lasts = {}
        for k in prot_res:
            c = topo.residues[k]["chain"]
            firsts.setdefault(c, k)
            lasts[c] = k
        for k in prot_res:
            r = topo.residues[k]
            names = {str(topo.name[i]): int(i) for i in r["atoms"] if heavy[i]}
            for nm, i in names.items():
                if (nm == "N" and (r["resname"] != "PRO" or firsts[r["chain"]] == k)) or nm in SC_DONORS.get(r["resname"], ()):
                    don.append(i)
                if nm in ("O", "OXT") or nm in SC_ACCEPTORS.get(r["resname"], ()):
                    acc.append(i)
            for table, sign in ((CATIONIC, +1), (ANIONIC, -1)):
                at = [names[a] for a in table.get(r["resname"], ()) if a in names]
                if at:
                    groups.append((self.res_label[k], at, sign))
            if firsts[r["chain"]] == k and "N" in names:
                groups.append((f"{self.res_label[k]}:Nterm", [names["N"]], +1))
            if lasts[r["chain"]] == k and "OXT" in names:
                groups.append((f"{self.res_label[k]}:Cterm", [names[a] for a in ("O", "OXT") if a in names], -1))
        # ligands: their own donors, acceptors and groups
        self.ligands = []  # (res index, label, heavy atom indices)
        self.chemistry: dict[str, str] = {}
        lig_don, lig_acc = [], []
        for k, r in enumerate(topo.residues):
            if r["kind"] != "ligand":
                continue
            atoms = [int(i) for i in r["atoms"] if heavy[i]]
            names = [str(topo.name[i]) for i in atoms]
            chem = ligand_chemistry(r["resname"], names, [str(topo.element[i]) for i in atoms], mols_dir)
            self.chemistry[self.res_label[k]] = chem["source"]
            by = dict(zip(names, atoms))
            lig_don += [by[n] for n in chem["donors"] if n in by]
            lig_acc += [by[n] for n in chem["acceptors"] if n in by]
            for table, sign in ((chem["cations"], +1), (chem["anions"], -1)):
                for glab, at in table.items():
                    idx = [by[a] for a in at if a in by]
                    if idx:
                        groups.append((f"{self.res_label[k]}:{glab}", idx, sign))
            self.ligands.append((k, self.res_label[k], np.array(atoms, dtype=int)))
        self.ions = [(k, self.res_label[k], int(r["atoms"][0])) for k, r in enumerate(topo.residues) if r["kind"] == "ion"]
        self.don = np.array(sorted(set(don)), dtype=int)
        self.acc = np.array(sorted(set(acc)), dtype=int)
        self.lig_don = np.array(sorted(set(lig_don)), dtype=int)
        self.lig_acc = np.array(sorted(set(lig_acc)), dtype=int)
        self.group_label = [g[0] for g in groups]
        self.group_sign = np.array([g[2] for g in groups], dtype=int)
        self.group_res = np.array([topo.res[g[1][0]] for g in groups], dtype=int)
        gat, gid = [], []
        for gi, (_lab, at, _s) in enumerate(groups):
            gat += at
            gid += [gi] * len(at)
        gat_a, gid_a = np.array(gat, dtype=int), np.array(gid, dtype=int)
        cat = self.group_sign[gid_a] > 0 if len(gid_a) else np.zeros(0, bool)
        self.cat_atoms, self.an_atoms = np.unique(gat_a[cat]), np.unique(gat_a[~cat])
        self.cat_lut = dict(zip(gat_a[cat].tolist(), gid_a[cat].tolist()))  # an atom in two groups counts for the last
        self.an_lut = dict(zip(gat_a[~cat].tolist(), gid_a[~cat].tolist()))
        self.prot_heavy = np.flatnonzero(heavy & (topo.kind == "protein"))
        self.polar = np.flatnonzero(heavy & np.isin(topo.element, ["N", "O"]) & np.isin(topo.kind, ["protein", "ligand", "nucleic"]))
        self.is_bb = np.isin(topo.name, ["N", "O", "OXT"]) & (topo.kind == "protein")
        self.res_chain = np.array([r["chain"] for r in topo.residues])
        self.res_seq = np.array([r["resseq"] for r in topo.residues], dtype=int)
        self.res_kind = np.array([r["kind"] for r in topo.residues])
        self.ante: np.ndarray | None = None

    # keys are (kind, a, b) of ints: label ids for hydrogen bonds and coordination, group ids for salt bridges,
    # residue indices for contacts
    def set_template(self, x: np.ndarray) -> None:
        """Bonded heavy neighbours of every atom (up to 4), for the optional antecedent-angle test."""
        from scipy.spatial import cKDTree

        heavy = np.flatnonzero(self.topo.element != "H")
        pairs = cKDTree(x[heavy]).query_pairs(BOND_A, output_type="ndarray")
        ante = np.full((self.topo.n, 4), -1, dtype=int)
        fill = np.zeros(self.topo.n, dtype=int)
        for a, b in heavy[pairs]:
            for p, q in ((a, b), (b, a)):
                if fill[p] < 4:
                    ante[p, fill[p]] = q
                    fill[p] += 1
        self.ante = ante

    def _angle_ok(self, x: np.ndarray, d: np.ndarray, a: np.ndarray) -> np.ndarray:
        if self.hbond_angle is None or self.ante is None or not len(d):
            return np.ones(len(d), dtype=bool)
        ok = np.ones(len(d), dtype=bool)
        for p, q in ((d, a), (a, d)):
            for k in range(self.ante.shape[1]):
                xa = self.ante[p, k]
                has = xa >= 0
                if not has.any():
                    continue
                ang = angle(x[xa[has]], x[p[has]], x[q[has]])
                ok[np.flatnonzero(has)[ang < self.hbond_angle]] = False
        return ok

    def _pairs(self, x: np.ndarray, ia: np.ndarray, ib: np.ndarray, r: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        from scipy.spatial import cKDTree

        if not len(ia) or not len(ib):
            z = np.zeros(0, dtype=int)
            return z, z, np.zeros(0)
        m = cKDTree(x[ia]).sparse_distance_matrix(cKDTree(x[ib]), r, output_type="ndarray")
        return ia[m["i"]], ib[m["j"]], m["v"]

    def frame(self, x: np.ndarray) -> tuple[set[tuple[int, int, int]], dict[tuple[int, int], float]]:
        """Interaction keys present in one frame, and the ligand-residue distances under POCKET_A."""
        T = self.topo
        keys: set[tuple[int, int, int]] = set()
        # intra-protein hydrogen bonds
        d, a, _v = self._pairs(x, self.don, self.acc, HBOND_A)
        rd, ra = T.res[d], T.res[a]
        same_chain = self.res_chain[rd] == self.res_chain[ra]
        sep = np.abs(self.res_seq[rd] - self.res_seq[ra])
        keep = (rd != ra) & ~(self.is_bb[d] & self.is_bb[a] & same_chain & (sep < BB_SEP))
        d, a = d[keep], a[keep]
        keep = self._angle_ok(x, d, a)
        for p, q in zip(self.lab_id[d[keep]], self.lab_id[a[keep]]):
            keys.add((0, min(p, q), max(p, q)))
        # salt bridges (protein-protein, protein-ligand, ligand-ligand)
        c, an, _v = self._pairs(x, self.cat_atoms, self.an_atoms, SALT_A)
        for p, q in {(self.cat_lut[i], self.an_lut[j]) for i, j in zip(c.tolist(), an.tolist())}:
            if self.group_res[p] != self.group_res[q]:
                keys.add((1, p, q))
        # ligands: contacts, hydrogen bonds, closest approach per residue
        near: dict[tuple[int, int], float] = {}
        for li, (_k, _lab, atoms) in enumerate(self.ligands):
            la, pa, v = self._pairs(x, atoms, self.prot_heavy, POCKET_A)
            if not len(la):
                continue
            pres = T.res[pa]
            for rr in np.unique(pres):
                dm = float(v[pres == rr].min())
                near[(li, int(rr))] = dm
                if dm <= CONTACT_A:
                    keys.add((2, li, int(rr)))
            hb = v <= HBOND_A
            la, pa = la[hb], pa[hb]
            lig_d, lig_a = np.isin(la, self.lig_don), np.isin(la, self.lig_acc)
            prot_d, prot_a = np.isin(pa, self.don), np.isin(pa, self.acc)
            for dd, aa, sel in ((la, pa, lig_d & prot_a), (pa, la, prot_d & lig_a)):
                ok = self._angle_ok(x, dd[sel], aa[sel])
                for p, q in zip(self.lab_id[dd[sel][ok]], self.lab_id[aa[sel][ok]]):
                    lig_lab, prot_lab = (p, q) if dd is la else (q, p)
                    keys.add((3, int(lig_lab), int(prot_lab)))
        # metal coordination
        for _k, _lab, ia in self.ions:
            dist = np.linalg.norm(x[self.polar] - x[ia], axis=1)
            for j in self.polar[dist <= COORD_A]:
                keys.add((4, int(self.lab_id[ia]), int(self.lab_id[j])))
        return keys, near

    def key_name(self, key: tuple[int, int, int]) -> tuple[str, dict[str, Any]]:
        kind, a, b = key
        if kind == 0:
            scope = "protein" if self.res_kind[self.lab_res[a]] == "protein" and self.res_kind[self.lab_res[b]] == "protein" else "other"
            return f"hbond {self.labels[a]} – {self.labels[b]}", {"kind": "hbond", "scope": scope}
        if kind == 1:
            ka, kb = self.res_kind[self.group_res[a]], self.res_kind[self.group_res[b]]
            scope = "protein" if ka == kb == "protein" else "ligand"
            first, second = (a, b) if ka != "protein" or kb == "protein" else (b, a)
            return f"saltbridge {self.group_label[first]} – {self.group_label[second]}", {"kind": "saltbridge", "scope": scope}
        if kind == 2:
            return f"contact {self.ligands[a][1]} – {self.res_label[b]}", {"kind": "contact", "scope": "ligand"}
        if kind == 3:
            return f"hbond {self.labels[a]} – {self.labels[b]}", {"kind": "hbond", "scope": "ligand"}
        return f"coord {self.labels[a]} – {self.labels[b]}", {"kind": "coord", "scope": "ligand"}


def extract(topo: Topology, X: np.ndarray, offset: int = 0, named: dict[str, Any] | None = None,
            mols_dir: Path = MOLS_DIR, hbond_angle: float | None = None) -> tuple[dict[str, np.ndarray], dict[str, dict], dict[str, str], Extractor]:
    """Every feature of every frame of ``X`` ``(F, N, 3)``: ``(values, info, skipped, extractor)``.

    Binary features are 0/1 per frame; a ligand's closest approach to a residue is computed exactly for every
    residue that comes within POCKET_A of it in any frame.
    """
    ex = Extractor(topo, offset, mols_dir=mols_dir, hbond_angle=hbond_angle)
    if hbond_angle is not None and len(X):
        ex.set_template(X[0])
    present: dict[tuple[int, int, int], list[int]] = {}
    pocket: set[tuple[int, int]] = set()
    for f in range(len(X)):
        keys, near = ex.frame(X[f])
        for k in keys:
            present.setdefault(k, []).append(f)
        pocket |= set(near)
    vals: dict[str, np.ndarray] = {}
    info: dict[str, dict] = {}
    for k in sorted(present):
        name, meta = ex.key_name(k)
        v = np.zeros(len(X))
        v[present[k]] = 1.0
        if name in vals:  # two keys with one name (e.g. both directions of a symmetric pair): either counts
            vals[name] = np.maximum(vals[name], v)
            continue
        vals[name] = v
        meta.update({"type": "binary", "unit": ""})
        info[name] = meta
    for li, rr in sorted(pocket):
        k, lab, atoms = ex.ligands[li]
        ratoms = np.array([i for i in topo.residues[rr]["atoms"] if topo.element[i] != "H"], dtype=int)
        name = f"mindist {lab} – {ex.res_label[rr]}"
        vals[name] = min_pair_distance(X, atoms, ratoms)
        info[name] = {"kind": "mindist", "scope": "ligand", "type": "linear", "unit": "A"}
    nv, ni, skipped = named_features(named or {}, topo, X, offset)
    vals.update(nv)
    info.update(ni)
    return vals, info, skipped, ex


# ----------------------------------------------------------------------------- weighted statistics
def weighted_quantile(x: np.ndarray, w: np.ndarray, q: list[float]) -> list[float]:
    o = np.argsort(x)
    x, w = x[o], w[o]
    c = np.cumsum(w) - 0.5 * w
    c /= w.sum()
    return [float(np.interp(qq, c, x)) for qq in q]


def _wrap(a: np.ndarray) -> np.ndarray:
    return (a + 180.0) % 360.0 - 180.0


def basin_stats(V: np.ndarray, w: np.ndarray, types: list[str], rng: np.random.Generator, n_boot: int = N_BOOT) -> list[dict[str, Any] | None]:
    """Per column of ``V`` ``(n, F)``: weighted mean, bootstrap standard error, Kish ESS, n, and for continuous
    columns the weighted standard deviation and quartiles. Non-finite entries are left out of their column.

    Circular columns (degrees) get the circular mean, circular standard deviation, and the bootstrap spread of
    the circular mean; their quartiles are taken on the angles unwrapped about the mean.
    """
    n, F = V.shape
    M = np.isfinite(V)
    V0 = np.where(M, V, 0.0)
    W = w[:, None] * M
    sw = W.sum(0)
    ess = np.where(sw > 0, sw ** 2 / np.maximum((W ** 2).sum(0), 1e-300), 0.0)
    circ = np.array([t == "circular" for t in types])
    rad = np.radians(V0)
    with np.errstate(invalid="ignore", divide="ignore"):
        lin_mean = (W * V0).sum(0) / sw
        C, S = (W * np.cos(rad)).sum(0) / sw, (W * np.sin(rad)).sum(0) / sw
    circ_mean = np.degrees(np.arctan2(S, C))
    mean = np.where(circ, circ_mean, lin_mean)
    counts = rng.multinomial(n, np.full(n, 1.0 / n), size=n_boot) if n > 1 else np.ones((1, n))
    Wb = counts * w[None, :]
    Mf = M.astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        den = Wb @ Mf
        mb = (Wb @ V0) / den
        cb, sb = (Wb @ (np.cos(rad) * Mf)) / den, (Wb @ (np.sin(rad) * Mf)) / den
    out: list[dict[str, Any] | None] = []
    for j in range(F):
        if sw[j] <= 0:
            out.append(None)
            continue
        x, ww = V[M[:, j], j], w[M[:, j]]
        rec: dict[str, Any] = {"mean": float(mean[j]), "ess": float(ess[j]), "n": int(M[:, j].sum())}
        if circ[j]:
            boot = np.degrees(np.arctan2(sb[:, j], cb[:, j]))
            rec["se"] = float(np.sqrt(np.nanmean(_wrap(boot - mean[j]) ** 2))) if n > 1 else 0.0
            R = float(np.hypot(C[j], S[j]))
            rec["sd"] = float(np.degrees(np.sqrt(max(0.0, -2.0 * math.log(max(R, 1e-12))))))
            xu = mean[j] + _wrap(x - mean[j])
            rec["q25"], rec["median"], rec["q75"] = (float(_wrap(np.array(v))) for v in weighted_quantile(xu, ww, [0.25, 0.5, 0.75]))
        else:
            rec["se"] = float(np.nanstd(mb[:, j])) if n > 1 else 0.0
            if types[j] == "binary":
                rec["n_true"] = int((x > 0.5).sum())
            else:
                rec["sd"] = float(np.sqrt(max(0.0, (ww * (x - mean[j]) ** 2).sum() / ww.sum())))
                rec["q25"], rec["median"], rec["q75"] = weighted_quantile(x, ww, [0.25, 0.5, 0.75])
        out.append(rec)
    return out


def compare(a: dict[str, Any], b: dict[str, Any], vtype: str, unit: str) -> dict[str, Any] | None:
    """Difference of feature statistics ``a`` (this basin) minus ``b`` (the reference), when it separates them."""
    if a is None or b is None:
        return None
    delta = float(_wrap(np.array(a["mean"] - b["mean"]))) if vtype == "circular" else a["mean"] - b["mean"]
    se = math.hypot(a["se"], b["se"])
    z = delta / se if se > 0 else (math.inf if delta else 0.0)
    if abs(z) < Z_MIN:
        return None
    if vtype == "binary":
        if abs(delta) < DELTA_MIN:
            return None
        score = abs(delta)
    else:
        pooled = math.sqrt(0.5 * (a.get("sd", 0.0) ** 2 + b.get("sd", 0.0) ** 2))
        effect = abs(delta) / pooled if pooled > 0 else math.inf
        if effect < EFFECT_MIN or abs(delta) < ABS_MIN.get(unit, 0.0):
            return None
        # at most 0.95, so an interaction that switches fully ranks ahead of the distance that goes with it
        score = 0.95 * (1.0 - math.exp(-min(effect, 50.0) / 2.0))
    return {"delta": delta, "se": se, "z": z if math.isfinite(z) else None, "score": score}


# ----------------------------------------------------------------------------- members of the basins
def _grid(entry: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    nb = int(entry["nb"])
    return np.linspace(entry["x"][0], entry["x"][1], nb + 1), np.linspace(entry["y"][0], entry["y"][1], nb + 1), np.array(entry["labels"])


def basin_of(cv: np.ndarray, entry: dict[str, Any]) -> np.ndarray:
    """Basin number (1-based, the map's order; 0 outside every basin) of CV points ``(n, 2)`` on the map's grid."""
    ex, ey, lab = _grid(entry)
    nb = lab.shape[0]
    bx, by = np.searchsorted(ex, cv[:, 0]) - 1, np.searchsorted(ey, cv[:, 1]) - 1
    inside = (bx >= 0) & (bx < nb) & (by >= 0) & (by < nb)
    out = np.zeros(len(cv), dtype=int)
    out[inside] = lab[bx[inside], by[inside]]
    return out


def newest_cell(repo: Path, roots: list[str], target: str, method: str) -> dict[str, Any] | None:
    """The newest CV dump of one method across ``roots`` (``basin_structures.load_cells``' rule)."""
    from scripts.progress_report import fes2d

    best = None
    for root in roots:
        cdir = repo / root / target / method
        try:
            got = fes2d.load(cdir, target, method)
        except Exception as exc:  # noqa: BLE001
            log(f"  skip {target}/{method} in {root}: {type(exc).__name__}: {exc}")
            got = None
        if got is not None and (best is None or got["round"] > best["round"]):
            got["dir"] = cdir
            best = got
    return best


def gather_all(entry: dict[str, Any], cell: dict[str, Any], target: str, method: str) -> tuple[dict[int, list[dict]], list[float], dict[str, Any]]:
    """Every intact dumped structure of the cell in each basin, with its sample's weight; the cell's population of
    each basin on the map's grid; and counts."""
    from scripts.progress_report.basin_structures import BREAK_FRAC, _ca_index, chain_breaks, dumped_structures

    nbas = len(entry["basins"])
    which = basin_of(cell["cv"], entry)
    tot = float(cell["w"].sum())
    pops = [float(cell["w"][which == k].sum() / tot) for k in range(1, nbas + 1)]
    key = {(int(s), int(r), int(w)): i for i, (s, r, w) in enumerate(zip(cell["step"], cell["rep"], cell["walker"])) if s % 250 == 0}
    members: dict[int, list[dict]] = {k: [] for k in range(1, nbas + 1)}
    n_dumped = n_torn = 0
    for npz in dumped_structures(cell["dir"]):
        z = np.load(npz)
        torn = chain_breaks(z["coords"], *_ca_index(npz)) > BREAK_FRAC
        for row, (s, r, w) in enumerate(zip(z["mc_step"], z["replica_idx"], z["walker_idx"])):
            if torn[row]:
                n_torn += 1
                continue
            i = key.get((int(s), int(r), int(w)))
            if i is None:
                continue
            n_dumped += 1
            k = int(which[i])
            if k:
                members[k].append({"id": f"{target}|{method}|{int(s)}|{int(r)}|{int(w)}", "method": method, "step": int(s),
                                   "npz": str(npz), "row": row, "cif": str(npz.parent / f"r{int(r):03d}_w{int(w):03d}.cif"),
                                   "cv": [float(cell["cv"][i, 0]), float(cell["cv"][i, 1])], "w": float(cell["w"][i])})
    return members, pops, {"n_dumped_matched": n_dumped, "n_torn": n_torn}


def gather_selection(entry: dict[str, Any], method: str) -> dict[int, list[dict]]:
    return {k: [dict(s) for s in b["members"] if s["method"] == method] for k, b in enumerate(entry["basins"], 1)}


def basin_fes_pops(target: str, method: str, entry: dict[str, Any]) -> list[float] | None:
    """The cell's basin populations from ``basin_fes_by_method`` when its map is this one."""
    p = BASIN_FES / f"{target}.json"
    if not p.is_file():
        return None
    d = json.loads(p.read_text())
    if d.get("labels") != entry.get("labels") or method not in (d.get("cells") or {}):
        return None
    return [float(v) for v in d["cells"][method]["pop"]]


@lru_cache(maxsize=256)
def _template_names(npz_dir: str) -> tuple[str, ...]:
    import glob

    cifs = sorted(glob.glob(os.path.join(npz_dir, "r*_w*.cif")))
    if not cifs:
        return ()
    return tuple(read_coords(cifs[0])[1])


def load_member_coords(members: list[dict], topo: Topology) -> tuple[np.ndarray, list[int]]:
    """Coordinates of the members (from their ``all_walkers.npz`` rows), and the positions of those that loaded."""
    names = tuple(str(n) for n in topo.name)
    out, ok = [], []
    by_npz: dict[str, list[int]] = {}
    for i, s in enumerate(members):
        by_npz.setdefault(s["npz"], []).append(i)
    for npz, idx in by_npz.items():
        tn = _template_names(str(Path(npz).parent))
        if tn and tn != names:
            log(f"  {npz}: atoms differ from the target topology, {len(idx)} members skipped")
            continue
        try:
            coords = np.load(npz)["coords"]
        except Exception as exc:  # noqa: BLE001
            log(f"  {npz}: {type(exc).__name__}: {exc}; {len(idx)} members skipped")
            continue
        for i in idx:
            row = coords[members[i]["row"], : topo.n]
            out.append(row.astype(np.float32))
            ok.append(i)
    order = np.argsort(ok)
    return (np.stack([out[j] for j in order]) if out else np.zeros((0, topo.n, 3), np.float32)), [ok[j] for j in order]


def rep_coords(rep: dict[str, Any], target: str, topo: Topology) -> tuple[np.ndarray | None, str | None]:
    """The representative's coordinates: its mmCIF, else its dump row, else the regenerated copy (13 Oct)."""
    import glob

    from scripts.progress_report.basin_structures import REGENERATED

    names = [str(n) for n in topo.name]
    cands = [rep.get("cif")]
    _t, m, s, r, w = rep["id"].split("|")
    cands += sorted(glob.glob(str(REGENERATED / f"{target}_b*_{m}*_s{int(s)}_r{int(r):03d}_w{int(w):03d}.cif")))
    for c in cands:
        if c and Path(c).is_file():
            xyz, nm = read_coords(c)
            if nm == names:
                return xyz, c
    npzs = [rep.get("npz")] + sorted(glob.glob(str(REGENERATED / target / m / "checkpoints" / f"step_{int(s):012d}" / "structures/all_walkers.npz")))
    for npz in npzs:
        if npz and Path(npz).is_file():
            z = np.load(npz)
            hit = np.flatnonzero((z["mc_step"] == int(s)) & (z["replica_idx"] == int(r)) & (z["walker_idx"] == int(w)))
            if len(hit) and z["coords"].shape[1] >= topo.n:
                return z["coords"][hit[0], : topo.n].astype(np.float32), f"{npz}#row{int(hit[0])}"
    return None, None


# ----------------------------------------------------------------------------- one target, one method
def _round(v: Any, unit: str) -> Any:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return None
    if isinstance(v, (int, np.integer)):
        return int(v)
    nd = {"A": 3, "deg": 1, "frac": 3, "": 4}.get(unit, 4)
    return round(float(v), nd)


def analyse_method(target: str, method: str, entry: dict[str, Any], cfg: dict[str, Any], members: dict[int, list[dict]],
                   pops: list[float] | None, args: argparse.Namespace, topo: Topology, reps: list[tuple[np.ndarray | None, str | None]],
                   extra: dict[str, Any]) -> dict[str, Any]:
    offset = int(cfg.get("offset", 0))
    rng = np.random.default_rng([SEED, zlib.crc32(f"{target}|{method}".encode())])
    n_cand = {k: len(v) for k, v in members.items()}
    for k, v in members.items():  # uniform subsample: the self-normalised estimate stays unbiased in the limit
        if len(v) > args.max_per_basin:
            pick = np.sort(rng.choice(len(v), size=args.max_per_basin, replace=False))
            members[k] = [v[i] for i in pick]
    flat = [(k, s) for k in sorted(members) for s in members[k]]
    X, ok = load_member_coords([s for _k, s in flat], topo)
    flat = [flat[i] for i in ok]
    basin_rows = {k: [i for i, (kk, _s) in enumerate(flat) if kk == k] for k in members}
    w_all = np.array([s["w"] for _k, s in flat], dtype=float)
    rep_rows = {}
    frames = [X]
    for k, (xyz, _src) in enumerate(reps, 1):
        if xyz is not None:
            rep_rows[k] = len(flat) + len(rep_rows)
            frames.append(xyz[None])
    XA = np.concatenate(frames) if frames else X
    t0 = time.time()
    vals, info, skipped, ex = extract(topo, XA, offset, cfg.get("features"), mols_dir=args.mols_dir, hbond_angle=args.hbond_angle)
    log(f"  {target}/{method}: {len(flat)} members + {len(rep_rows)} representatives, {len(vals)} features in {time.time() - t0:.1f}s")
    names = list(vals)
    V = np.stack([vals[n] for n in names], axis=1) if names else np.zeros((len(XA), 0))
    types = [info[n]["type"] for n in names]
    stats: dict[int, list] = {}
    for k, rows in basin_rows.items():
        if rows:
            stats[k] = basin_stats(V[rows], w_all[rows], types, np.random.default_rng([SEED, zlib.crc32(f"{target}|{method}|{k}".encode())]), args.n_boot)
    # which features to keep: named always; ligand ones held somewhere; protein ones that switch between basins
    big = [k for k in stats if len(basin_rows[k]) >= MIN_MEMBERS]
    keep = []
    for j, n in enumerate(names):
        meta = info[n]
        occ = [stats[k][j]["mean"] for k in stats if stats[k][j] is not None]
        rep_has = any(V[r, j] > 0.5 for r in rep_rows.values()) if meta["type"] == "binary" else False
        if meta["scope"] == "named":
            keep.append(j)
        elif meta["scope"] in ("ligand", "other"):
            if meta["type"] == "binary" and ((occ and max(occ) >= LIGAND_MIN) or rep_has):
                keep.append(j)
        elif meta["type"] == "binary" and len(big) >= 2:
            ob = [stats[k][j]["mean"] for k in big if stats[k][j] is not None]
            if len(ob) >= 2 and max(ob) - min(ob) >= args.switch_min:
                keep.append(j)
    kept_contacts = {n.split(" ", 1)[1] for n in (names[j] for j in keep) if info[n]["kind"] == "contact"}
    keep += [j for j, n in enumerate(names) if info[n]["kind"] == "mindist" and info[n]["scope"] == "ligand" and n.split(" ", 1)[1] in kept_contacts]
    keep = sorted(set(keep))
    n_protein_keys = sum(1 for n in names if info[n]["scope"] == "protein")
    # per basin
    dominant = 1
    out_basins = []
    for k, b in enumerate(entry["basins"], 1):
        rows = basin_rows.get(k, [])
        feats = {}
        for j in keep:
            n = names[j]
            unit = info[n]["unit"]
            s = stats.get(k, [None] * len(names))[j]
            rv = V[rep_rows[k], j] if k in rep_rows else None
            rec = {"rep_value": _round(rv, unit) if rv is None or np.isfinite(rv) else None}
            if s is not None:
                rec.update({kk: _round(vv, unit if kk not in ("ess", "n", "n_true") else "") for kk, vv in s.items()})
                rec["ess"] = round(s["ess"], 1)
            feats[n] = rec
        w = w_all[rows] if rows else np.zeros(0)
        out_basins.append({
            "id": k, "label": b.get("label"), "pop": b["pop"], "pop_method": None if pops is None else pops[k - 1],
            "fmin": b.get("fmin"), "centre": b.get("centre"), "n_candidates": n_cand.get(k, 0), "n_members": len(rows),
            "ess": round(float(w.sum() ** 2 / (w @ w)), 1) if len(w) else 0.0,
            "rep": {"id": b["rep"]["id"], "method": b["rep"]["method"], "path": reps[k - 1][1], "cv": b["rep"].get("cv"),
                    "available": reps[k - 1][0] is not None},
            "features": feats,
        })
    # what separates each basin from the dominant one (basin 1 from basin 2)
    for k, ob in enumerate(out_basins, 1):
        ref = dominant if k != dominant else (2 if len(out_basins) >= 2 else None)
        ob["switching_ref"] = ref
        ob["switching"] = []
        if ref is None or k not in stats or ref not in stats:
            continue
        rows = []
        for j in keep:
            n = names[j]
            c = compare(stats[k][j], stats[ref][j], info[n]["type"], info[n]["unit"])
            if c is None:
                continue
            unit = info[n]["unit"]
            rows.append({"feature": n, "kind": info[n]["kind"], "scope": info[n]["scope"], "unit": unit,
                         "mean": _round(stats[k][j]["mean"], unit), "mean_ref": _round(stats[ref][j]["mean"], unit),
                         "delta": _round(c["delta"], unit), "se": _round(c["se"], unit), "z": None if c["z"] is None else round(c["z"], 1),
                         "score": round(c["score"], 4),
                         "rep": ob["features"][n]["rep_value"], "rep_ref": out_basins[ref - 1]["features"][n]["rep_value"]})
        rows.sort(key=lambda r: -r["score"])
        ob["switching"] = rows[:N_TOP]
    conserved = []
    for j in keep:
        n = names[j]
        if info[n]["type"] != "binary":
            continue
        occ = [stats[k][j]["mean"] if stats[k][j] is not None else 0.0 for k in big]
        if big and min(occ) >= 0.8:
            conserved.append({"feature": n, "kind": info[n]["kind"], "scope": info[n]["scope"], "min": round(min(occ), 4),
                              "by_basin": {str(k): round(o, 4) for k, o in zip(big, occ)}})
    # hydrogen bonds, salt bridges and coordination ahead of plain contacts
    conserved.sort(key=lambda r: (r["kind"] == "contact", r["scope"] == "named", -r["min"]))
    return {
        "target": target, "method": method, "label": cfg.get("label", target),
        "numbering": {"offset": offset, "scheme": cfg.get("numbering", "model numbering" if not offset else "model + offset")},
        "cv": {"x": entry.get("cv_x"), "y": entry.get("cv_y")},
        **extra,
        "members_mode": args.members,
        "weights": "importance weight of each member's CV sample in its cell (fes2d.load, the page's weights), self-normalised within the basin",
        "criteria": {
            "hbond": f"donor-acceptor heavy atoms <= {HBOND_A} A" + (f" and every heavy-atom antecedent angle >= {args.hbond_angle} deg" if args.hbond_angle else
                                                                   "; no hydrogens in the dumps, so distance only (no angle criterion)"),
            "contact": f"any heavy-atom pair <= {CONTACT_A} A", "saltbridge": f"cationic and anionic group atoms <= {SALT_A} A",
            "coord": f"metal to N/O <= {COORD_A} A", "pocket": f"ligand closest approach kept for residues within {POCKET_A} A of it in a member",
            "backbone_separation": BB_SEP, "switch_min": args.switch_min, "ligand_min": LIGAND_MIN,
            "separates": f"|delta| >= {Z_MIN} standard errors, and binary |delta| >= {DELTA_MIN}; continuous >= {EFFECT_MIN} pooled SD and >= {ABS_MIN}",
            "se": f"bootstrap over the basin's members ({args.n_boot} resamples)", "max_per_basin": args.max_per_basin,
        },
        "ligand_chemistry": ex.chemistry,
        "n_protein_interactions_seen": n_protein_keys,
        "dominant_basin": dominant,
        "basins": out_basins,
        "conserved": conserved[:60],
        "feature_info": {names[j]: info[names[j]] for j in keep},
        "skipped": skipped,
    }


# ----------------------------------------------------------------------------- summary
def _fmt(v: Any, unit: str) -> str:
    if v is None:
        return "–"
    if unit == "":
        return f"{v:.2f}"
    if unit == "deg":
        return f"{v:.0f}°"
    if unit == "frac":
        return f"{v:.2f}"
    return f"{v:.1f} Å"


def summary_md(target: str, docs: list[dict[str, Any]], n_lines: int = 8) -> str:
    if not docs:
        return f"# {target}\n\nNo cell had members in a basin.\n"
    d0 = docs[0]
    off = d0["numbering"]["offset"]
    lines = [f"# {target}: basin mechanisms", "",
             f"{d0['label']}. Map: {d0.get('selection')} (CVs {d0['cv']['x']} / {d0['cv']['y']}). "
             f"Residues numbered as model + {off} ({d0['numbering']['scheme']}). Hydrogen bonds: {d0['criteria']['hbond']}. "
             f"Written by scripts/progress_report/basin_contacts.py on {time.strftime('%Y-%m-%d')}; every number below is in "
             f"`<method>.json` beside this file.", ""]
    for d in docs:
        cell = d.get("cell") or {}
        lines += [f"## {d['method']}" + (f" (round {cell.get('round')}, {cell.get('n_samples')} CV samples)" if cell else ""), "",
                  "| basin | pop (map) | pop (this cell) | members | ESS | representative |", "|---|---|---|---|---|---|"]
        for b in d["basins"]:
            pm = "–" if b["pop_method"] is None else f"{b['pop_method']:.3g}"
            lines.append(f"| {b['id']} | {b['pop']:.3g} | {pm} | {b['n_members']} of {b['n_candidates']} | {b['ess']:.0f} | "
                         f"{b['rep']['id']}{'' if b['rep']['available'] else ' (missing)'} |")
        lines.append("")
        for b in d["basins"]:
            if not b["n_members"]:
                continue
            ref = b["switching_ref"]
            if ref is not None and not any(o["id"] == ref and o["n_members"] for o in d["basins"]):
                ref = None  # nothing to compare with in this cell
            low = " (fewer than 3 members: read as anecdote)" if b["n_members"] < MIN_MEMBERS else ""
            # the named features are in the table below; the discovered interactions first, then distances
            auto = [r for r in b["switching"] if r["scope"] != "named"]
            show = ([r for r in auto if r["unit"] == ""] + [r for r in auto if r["unit"] != ""])[:n_lines]
            mirror = ref is not None and b["id"] == d["dominant_basin"] and any(
                o["id"] == ref and o["switching_ref"] == b["id"] and o["n_members"] for o in d["basins"])
            if mirror and show:
                lines.append(f"**Basin {b['id']}** against basin {ref}: the features of basin {ref} against basin {b['id']} below, "
                             "signs reversed (both lists are in the JSON).")
            elif ref and show:
                lines.append(f"**Basin {b['id']}** against basin {ref}{low} (basin {ref} → basin {b['id']}; ± is the standard error of the difference):")
                for r in show:
                    u = r["unit"]
                    lines.append(f"- {r['feature']}: {_fmt(r['mean_ref'], u)} → {_fmt(r['mean'], u)} "
                                 f"(Δ {r['delta']:+.2f}{'' if u in ('', 'frac') else (' Å' if u == 'A' else '°')} ± {r['se']:.2f}; "
                                 f"representatives {_fmt(r['rep_ref'], u)} → {_fmt(r['rep'], u)})")
            elif ref:
                lines.append(f"**Basin {b['id']}** against basin {ref}{low}: no discovered interaction separates them at the thresholds"
                             + (" (see the named features)." if b["switching"] else "."))
            else:
                top = sorted(((n, f) for n, f in b["features"].items()
                              if d["feature_info"][n]["type"] == "binary" and d["feature_info"][n]["scope"] != "named" and f.get("mean") is not None),
                             key=lambda kv: (d["feature_info"][kv[0]]["kind"] == "contact", -kv[1]["mean"]))[:n_lines]
                if top:
                    lines.append(f"**Basin {b['id']}** (the only basin with members in this cell), most persistent ligand interactions:")
                    lines += [f"- {n}: {f['mean']:.2f} ± {f['se']:.2f} (representative {_fmt(f.get('rep_value'), '')})" for n, f in top]
                else:
                    lines.append(f"**Basin {b['id']}** (the only basin with members in this cell): no ligand interaction, and intra-protein "
                                 "ones are kept only where they switch between basins; see the named features.")
            lines.append("")
        if d["conserved"] and len([b for b in d["basins"] if b["n_members"] >= MIN_MEMBERS]) >= 2:
            held = [c for c in d["conserved"] if c["scope"] != "named"][: n_lines + 4]
            lines.append("Held in every basin with at least 3 members (occupancy ≥ 0.8, lowest basin shown): "
                         + "; ".join(f"{c['feature']} ({c['min']:.2f})" for c in held) + ".")
            lines.append("")
        named = [n for n, i in d["feature_info"].items() if i["scope"] == "named"]
        if named:
            lines += ["| named feature | " + " | ".join(f"basin {b['id']}" for b in d["basins"]) + " |",
                      "|---|" + "---|" * len(d["basins"])]
            for n in named:
                u = d["feature_info"][n]["unit"]
                cells = []
                for b in d["basins"]:
                    f = b["features"].get(n, {})
                    rep = f"(rep {_fmt(f.get('rep_value'), u)})"
                    cells.append(f"– {rep}" if f.get("mean") is None else f"{_fmt(f['mean'], u)} ± {f['se']:.2g} {rep}")
                lines.append(f"| {n} | " + " | ".join(cells) + " |")
            lines.append("")
        if d["skipped"]:
            lines += ["Skipped named features: " + "; ".join(f"{k} ({v})" for k, v in d["skipped"].items()) + ".", ""]
    return "\n".join(lines)


# ----------------------------------------------------------------------------- driver
def _roots(set_key: str) -> list[str]:
    from scripts.progress_report.basin_structures import ARCHIVE_ROOTS
    from scripts.progress_report.common import load_run_sets

    rs = [r for r in load_run_sets() if r.key == set_key]
    if not rs:
        raise SystemExit(f"unknown run set {set_key!r}")
    return list(rs[0].ablation_roots) + list(ARCHIVE_ROOTS)


def run_set_for(target: str, default: str) -> str:
    from scripts.progress_report.common import EFTU_SWITCH_TARGETS

    return "eftu_switch" if target in EFTU_SWITCH_TARGETS else default


def build_map(repo: Path, target: str, set_key: str, out: Path) -> dict[str, Any] | None:
    """A basin map of a target missing from the selection, made as ``basin_structures select`` makes one."""
    from scripts.progress_report.basin_structures import select_target

    rng = np.random.default_rng([20261004, zlib.crc32(target.encode())])  # basin_structures' SEED and per-target stream
    got = select_target(repo, _roots(set_key), target, rng, log=log)
    if got is not None:
        out.mkdir(parents=True, exist_ok=True)
        (out / "selection.json").write_text(json.dumps({target: got}))
    return got


def analyse_target(target: str, entry: dict[str, Any], cfg: dict[str, Any], args: argparse.Namespace, sel_path: str) -> list[dict[str, Any]]:
    from scripts.progress_report.common import METHODS

    reps_src = [b["rep"] for b in entry["basins"]]
    topo = None
    for rep in reps_src:
        if rep.get("cif") and Path(rep["cif"]).is_file():
            topo = read_topology(rep["cif"])
            break
    if topo is None:
        for b in entry["basins"]:
            for s in b["members"]:
                cifs = sorted(Path(s["npz"]).parent.glob("r*_w*.cif"))
                if cifs:
                    topo = read_topology(cifs[0])
                    break
            if topo is not None:
                break
    if topo is None:
        log(f"  {target}: no structure file to read a topology from")
        return []
    reps = [rep_coords(r, target, topo) for r in reps_src]
    for k, (xyz, src) in enumerate(reps, 1):
        if xyz is None:
            log(f"  {target}: representative of basin {k} ({reps_src[k - 1]['id']}) not found")
    methods = [m for m in METHODS if not args.methods or m in args.methods]
    out_dir = args.out / target
    out_dir.mkdir(parents=True, exist_ok=True)
    docs = []
    roots = _roots(run_set_for(target, args.set)) if args.members == "all" else []
    for m in methods:
        extra: dict[str, Any] = {"selection": sel_path}
        if args.members == "all":
            cell = newest_cell(args.repo_root, roots, target, m)
            if cell is None:
                log(f"  {target}/{m}: no CV dump")
                continue
            members, pops, counts = gather_all(entry, cell, target, m)
            extra["cell"] = {"dir": str(cell["dir"]), "dump": cell["dump"], "round": cell["round"], "n_samples": cell["n"],
                             "ess": round(cell["ess"] * cell["n"], 1), **counts}
            del cell
        else:
            members = gather_selection(entry, m)
            pops = basin_fes_pops(target, m, entry)
        if not any(members.values()):
            log(f"  {target}/{m}: no member in any basin")
            continue
        doc = analyse_method(target, m, entry, cfg, members, pops, args, topo, reps, extra)
        path = out_dir / f"{m}.json"
        path.write_text(json.dumps(doc, indent=1, ensure_ascii=False))
        log(f"  wrote {path} ({path.stat().st_size / 1e3:.0f} kB)")
        docs.append(doc)
    if docs:
        if args.methods:  # a partial run: keep the methods of an earlier run in the summary
            for m in METHODS:
                p = out_dir / f"{m}.json"
                if m not in args.methods and p.is_file():
                    docs.append(json.loads(p.read_text()))
            docs.sort(key=lambda d: METHODS.index(d["method"]) if d["method"] in METHODS else 99)
        (out_dir / "summary.md").write_text(summary_md(target, docs))
        log(f"  wrote {out_dir / 'summary.md'}")
    return docs


def main() -> None:
    import yaml

    from scripts.progress_report.common import DEFAULT_REPO_ROOT

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--targets", nargs="*", default=None, help="default: every target of the map (and of the config, with --build-missing)")
    ap.add_argument("--methods", nargs="*", default=None)
    ap.add_argument("--selection", type=Path, default=DEFAULT_SELECTION, help="basin map (basin_structures selection.json)")
    ap.add_argument("--features", type=Path, default=DEFAULT_FEATURES)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--members", choices=["all", "selection"], default="all")
    ap.add_argument("--max-per-basin", type=int, default=MAX_PER_BASIN)
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--switch-min", type=float, default=SWITCH_MIN)
    ap.add_argument("--hbond-angle", type=float, default=None, help="add a heavy-atom antecedent angle criterion (degrees)")
    ap.add_argument("--build-missing", action="store_true", help="make a basin map for a configured target missing from the selection")
    ap.add_argument("--set", default="af3", help="run-set key whose cells are read (EF-Tu switch targets use eftu_switch)")
    ap.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT)
    ap.add_argument("--mols-dir", type=Path, default=MOLS_DIR)
    args = ap.parse_args()
    cfg_all = yaml.safe_load(args.features.read_text()) if args.features.is_file() else {}
    sel = json.loads(args.selection.read_text())
    targets = args.targets or (list(sel) + [t for t in (cfg_all.get("targets") or {})
                                            if t not in sel and (args.build_missing or (args.out / t / "selection.json").is_file())])
    args.out.mkdir(parents=True, exist_ok=True)
    for t in targets:
        log(f"== {t}")
        cfg = resolve_config(cfg_all, t) or {"offset": 0, "features": {}, "label": t}
        entry, sel_path = sel.get(t), str(args.selection)
        if entry is None:
            local = args.out / t / "selection.json"  # a map this script built earlier (delete it to rebuild)
            if local.is_file():
                entry, sel_path = json.loads(local.read_text())[t], str(local)
            elif args.build_missing:
                log(f"  {t} is not on the map; building one")
                entry, sel_path = build_map(args.repo_root, t, run_set_for(t, args.set), args.out / t), str(args.out / t / "selection.json")
            if entry is None:
                log(f"  {t}: no basin map (not in {args.selection}; --build-missing makes one)")
                continue
        analyse_target(t, entry, cfg, args, sel_path)


if __name__ == "__main__":
    main()
