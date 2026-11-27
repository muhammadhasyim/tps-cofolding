"""p38alpha with 4-FPP alone and with SB203580 and 4-FPP: ligand poses against the crystal poses, and the rotamers
of the lid of the lipid pocket and of the gate of the ATP site.

The crystal poses are the two copies of 4-FPP in 2P5A (copy B at the ATP site, copy C in the lipid pocket) and
SB203580 in 1A9U. A generated ligand is compared with a crystal pose after superposing the C-alpha atoms of the
residues that line that pose in the crystal (the binding site, so that a different orientation of the lobes does
not count as an error of the ligand), and the RMSD is the smallest over the symmetry-equivalent atom orders.
"""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from tps_cofolding.analysis import dumped_structures, read_sample_table, superposition
from tps_cofolding.analysis.structure_features import dihedral
from tps_cofolding_paper.experiment.ensembles import cell_of
from tps_cofolding_paper.experiment.tables import P38_POCKETS, ROTAMERS
from tps_cofolding_paper.landscapes import REGIONS
from tps_cofolding_paper.settings import PaperPaths

__all__ = ["chi1", "p38_poses", "p38_references", "pose_rmsds", "pose_statistics", "read_atom_site", "rotamer_wells", "rotamers"]


def read_atom_site(path: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """A structure written by the sampler, from its ``_atom_site`` loop: the coordinates of the polymer atoms in
    file order, the sequence number and the atom name of each (-1 where the file gives no number), and the atoms
    of every other molecule by the name of its chemical component."""
    cols, prot, res, name = [], [], [], []
    lig: dict[str, list] = {}
    for line in open(path):
        if line.startswith("_atom_site."):
            cols.append(line.strip()[len("_atom_site."):])
        elif line.startswith(("ATOM", "HETATM")):
            f = line.split()
            c = {k: f[i] for i, k in enumerate(cols)}
            xyz = (float(c["Cartn_x"]), float(c["Cartn_y"]), float(c["Cartn_z"]))
            if f[0] == "ATOM":
                prot.append(xyz)
                s = c.get("label_seq_id", ".")
                res.append(int(s) if s.lstrip("-").isdigit() else -1)
                name.append(c["label_atom_id"])
            else:
                lig.setdefault(c["label_comp_id"], []).append(xyz)
    return np.array(prot), np.array(res), np.array(name), {k: np.array(v) for k, v in lig.items()}


def p38_references(paths: PaperPaths, template: Path) -> dict[str, Any]:
    """The crystal poses in one frame, and the C-alpha atoms that line each of them.

    The frame is that of 2P5A: its resolved protein atoms (``pidx`` into the atoms of the model, ``pref``), the
    two copies of 4-FPP, and the complex of 1A9U with SB203580 moved rigidly onto 2P5A over the common atoms. The
    pocket of a pose is the C-alpha atoms of the residues with an atom within the radius of the crystal ligand
    (for the two copies of 4-FPP among the atoms 2P5A resolves). ``template`` is a structure of the model, for the
    residue and name of every atom.
    """
    b, c = (np.load(paths.xtal_ref(*P38_POCKETS[k]), allow_pickle=True) for k in ("copy_B", "copy_C"))
    pidx, pref = b["prot_idx"], b["prot_ref"]
    prot, _res, _name, lig = read_atom_site(paths.xtal_ref(*P38_POCKETS["sb203580_complex"]))
    R0, t0 = superposition(prot[pidx], pref)
    sb_prot, sb = prot @ R0.T + t0, lig["SB2"] @ R0.T + t0
    zs = np.load(paths.xtal_ref(*P38_POCKETS["sb203580_reference"]), allow_pickle=True)
    sb_perm = zs["perms"] if "perms" in zs.files else np.arange(len(sb))[None]
    _p, res, name, _l = read_atom_site(template)
    radius = P38_POCKETS["radius"]

    def lining(reference: np.ndarray, pose: np.ndarray, atoms: np.ndarray | None) -> np.ndarray:
        d = np.linalg.norm(reference[:, None, :] - pose[None], axis=2).min(1)
        near = set(res[(atoms if atoms is not None else np.arange(len(reference)))[d <= radius]])
        ca = np.flatnonzero((name == "CA") & np.isin(res, list(near)))
        return np.intersect1d(ca, atoms) if atoms is not None else ca

    return {"pidx": pidx, "pref": pref, "B": b["lig_ref"], "C": c["lig_ref"], "SB": sb, "sb_prot": sb_prot,
            "perm_gg5": b["perms"], "perm_sb": sb_perm, "res": res, "name": name,
            "pocket_B": lining(pref, b["lig_ref"], pidx), "pocket_C": lining(pref, c["lig_ref"], pidx), "pocket_SB": lining(sb_prot, sb, None)}


def pose_rmsds(path: str | Path, refs: dict[str, Any]) -> dict[str, tuple[float, np.ndarray]]:
    """Every ligand of one structure against every crystal pose with as many atoms: ``"<pose>:<component>" ->
    (RMSD, the ligand in the frame of the pose)``."""
    prot, _res, _name, lig = read_atom_site(path)
    out = {}
    for site in ("B", "C", "SB"):
        ref, idx = refs[site], refs[f"pocket_{site}"]
        if site == "SB":
            R, t = superposition(prot[idx], refs["sb_prot"][idx])
        else:
            R, t = superposition(prot[idx], refs["pref"][np.searchsorted(refs["pidx"], idx)])
        for code in P38_POCKETS["ligands"]:
            if code in lig:
                X = lig[code] @ R.T + t
                if len(X) == len(ref):
                    perms = refs["perm_gg5"] if code == "GG5" else refs["perm_sb"]
                    out[f"{site}:{code}"] = (float(min(np.sqrt(((X[p] - ref) ** 2).sum(1).mean()) for p in perms)), X)
    return out


def pose_statistics(values: np.ndarray, within: float) -> dict[str, Any]:
    """The chance that a ligand lies within a distance of a crystal pose, and the median RMSD of those that do."""
    v = np.asarray(values, dtype=float)
    near = v < within
    return {"n": int(len(v)), "n_within": int(near.sum()), "chance": float(near.mean()),
            "median_within_A": float(np.median(v[near])) if near.any() else None}


def chi1(X: np.ndarray, atoms: dict[tuple[int, str], int], residue: int) -> np.ndarray:
    """The side-chain dihedral N-CA-CB-CG of one residue for structures ``X`` ``(n, atoms, 3)``, in degrees."""
    n, ca, cb, cg = (atoms[(residue, a)] for a in ("N", "CA", "CB", "CG"))
    return dihedral(X[:, n], X[:, ca], X[:, cb], X[:, cg])


def rotamer_wells(angle: np.ndarray, wells: dict[str, tuple[float, float]]) -> dict[str, float]:
    """The chance of each well of a dihedral given in degrees: ``low <= angle mod 360 < high``."""
    a = np.mod(np.asarray(angle, dtype=float), 360.0)
    return {k: float(((a >= lo) & (a < hi)).mean()) for k, (lo, hi) in wells.items()}


def _dumped(paths: PaperPaths, target: str) -> list[Path]:
    return dumped_structures(paths.run_dir(cell_of(target, "iid", paths).archived_run))


def rotamers(paths: PaperPaths, name: str = "Trp197") -> dict[str, Any]:
    """The rotamer of a side chain over the dumped structures of independent generation: per target the number
    of structures and how many have the magnitude of chi1 above the flip threshold."""
    spec = ROTAMERS[name]
    out: dict[str, Any] = {"residue_of_model": spec["residue"], "flipped_above_deg": spec["flipped_above"], "targets": {}}
    for target in spec["targets"]:
        angles = []
        for f in _dumped(paths, target):
            prot, res, nm, _lig = read_atom_site(f)
            at = {(int(r), str(a)): i for i, (r, a) in enumerate(zip(res, nm))}
            angles.append(chi1(prot[None], at, spec["residue"])[0])
        a = np.array(angles)
        k = int((np.abs(a) > spec["flipped_above"]).sum())
        out["targets"][target] = {"n": int(len(a)), "n_flipped": k, "chance_flipped": k / len(a), "chance_not_flipped": 1 - k / len(a)}
    return out


def p38_poses(paths: PaperPaths, targets: Sequence[str] = P38_POCKETS["targets"]) -> dict[str, Any]:
    """Poses of the ligands of the two inputs of p38alpha.

    Per target: from the table of samples of its independent generation, the chance that 4-FPP lies within the
    pose distance of its crystal pose at the ATP site and in the lipid pocket, with the median RMSD of those
    draws (the stored collective variables); and from the dumped structures, the RMSD of every ligand to every
    crystal pose in the frame of its pocket, stored as ``<stored target>.npz`` with the superposed ligands.
    """
    within = P38_POCKETS["pose_within"]
    refs = p38_references(paths, _dumped(paths, targets[0])[0])
    out_dir = paths.p38_pocket_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {"pose_within_A": within, "targets": {}}
    for target in targets:
        cell = cell_of(target, "iid", paths)
        cvs = sorted({r.cv for r in REGIONS if r.target == target})
        table = read_sample_table(paths.run_dir(cell.archived_run) / "samples.csv", cvs)
        rec: dict[str, Any] = {"samples": {r.name: pose_statistics(table[r.cv], r.high) for r in REGIONS if r.target == target}}
        files = _dumped(paths, target)
        rows = [pose_rmsds(f, refs) for f in files]
        data: dict[str, np.ndarray] = {}
        for k in sorted({k for r in rows for k in r}):
            ok = [i for i, r in enumerate(rows) if k in r]
            data[f"rmsd_{k}"] = np.array([rows[i][k][0] for i in ok])
            data[f"xyz_{k}"] = np.stack([rows[i][k][1] for i in ok])
        np.savez(out_dir / f"{cell.stored_target}.npz", files=np.array([f.name for f in files]), **data)
        rec["dumped"] = {k[5:]: pose_statistics(v, within) | {"median_A": float(np.median(v))} for k, v in data.items() if k.startswith("rmsd_")}
        report["targets"][target] = rec
    return report
