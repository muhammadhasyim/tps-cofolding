#!/usr/bin/env python
"""Handedness of the generated aurodox (CCD ``MAU``) against the crystal ligand of 1HA3 (22 Nov 2026).

Boltz-2 writes no bond orders, so the handedness of a generated ligand is read from its coordinates. For every
stereocentre of ``MAU`` the signed volume of the tetrahedron of its neighbours is compared with the same volume in
the crystal ligand, and a sign change is a mirrored centre. For every non-ring double bond with a heavy substituent
on each side, the dihedral of the two substituents is compared with the crystal one, and a change of side is a
flipped bond. The reference is the 1HA3 ligand itself (``cache/xtal_refs/eftu_switch/eftu_aurodox_mau_1HA3.npz``),
whose signs agree with the CCD conformer at all eleven centres.

Measured over the stored independent draws of the aurodox cell and over the representative structure of every state
and saddle of the aurodox pose plane. The result feeds the bottom row of Figure 13
(``body_figures.eftu_gtp_aurodox``) and the aurodox paragraph of Section 3.4.

    PYTHONPATH=src:. python -P -m scripts.paper.aurodox_stereo [--step 25]
"""
from __future__ import annotations

import argparse
import ast
import json
import pickle
import zipfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
CCD = Path.home() / ".boltz" / "mols" / "MAU.pkl"
XTAL = REPO / "cache/xtal_refs/eftu_switch/eftu_aurodox_mau_1HA3.npz"
IID = REPO / "outputs/eftu_switch_af3/eftu_aurodox/iid"
PLANE = REPO / "outputs/analysis/eftu_expanded_20261101/structures"
OUT = REPO / "outputs/analysis/aurodox_stereo_20261122"
LIG = "MAU"


def read_cif_ligand(path: Path, names: list[str]) -> np.ndarray:
    """The ligand's heavy atoms of ``path``, in the atom order of the CCD molecule."""
    lines = path.read_text().splitlines()
    head = [l.split()[0] for l in lines if l.startswith("_atom_site.")]
    col = {h.split(".")[1]: i for i, h in enumerate(head)}
    rows = [l.split() for l in lines if l.startswith(("ATOM", "HETATM"))]
    rows = [r for r in rows if r[col["label_comp_id"]] == LIG]
    nm = [r[col["label_atom_id"]].strip('"') for r in rows]
    X = np.array([[float(r[col[c]]) for c in ("Cartn_x", "Cartn_y", "Cartn_z")] for r in rows])
    return X[[nm.index(n) for n in names]]


def ligand_slice(path: Path) -> tuple[int, int, list[str]]:
    """Where the ligand sits among the heavy atoms of a dumped structure, and its atom names in that order."""
    lines = path.read_text().splitlines()
    head = [l.split()[0] for l in lines if l.startswith("_atom_site.")]
    col = {h.split(".")[1]: i for i, h in enumerate(head)}
    rows = [l.split() for l in lines if l.startswith(("ATOM", "HETATM"))]
    at = [i for i, r in enumerate(rows) if r[col["label_comp_id"]] == LIG]
    return at[0], at[-1] + 1, [rows[i][col["label_atom_id"]].strip('"') for i in at]


def geometry(mol) -> tuple[list, list]:
    """The stereocentres (index, name, neighbours) and the non-ring double bonds (four atoms of their dihedral)."""
    from rdkit import Chem

    names = [a.GetProp("name") for a in mol.GetAtoms()]
    Chem.AssignStereochemistryFrom3D(mol)
    centres = []
    for idx, _ in Chem.FindMolChiralCenters(mol, includeUnassigned=True, useLegacyImplementation=False):
        nbrs = sorted(n.GetIdx() for n in mol.GetAtomWithIdx(idx).GetNeighbors())
        centres.append((idx, names[idx], nbrs))
    bonds = []
    for b in mol.GetBonds():
        if b.GetBondType() != Chem.BondType.DOUBLE or b.IsInRing():
            continue
        u, v = b.GetBeginAtom(), b.GetEndAtom()
        nu = [n.GetIdx() for n in u.GetNeighbors() if n.GetIdx() != v.GetIdx() and n.GetAtomicNum() > 1]
        nv = [n.GetIdx() for n in v.GetNeighbors() if n.GetIdx() != u.GetIdx() and n.GetAtomicNum() > 1]
        if nu and nv:
            bonds.append((min(nu), u.GetIdx(), v.GetIdx(), min(nv), f"{names[u.GetIdx()]}={names[v.GetIdx()]}"))
    return centres, bonds


def signed_volume(X: np.ndarray, idx: int, nbrs: list[int]) -> float:
    if len(nbrs) == 3:
        v = [X[n] - X[idx] for n in nbrs]
    else:
        v = [X[n] - X[nbrs[3]] for n in nbrs[:3]]
    return float(np.dot(v[0], np.cross(v[1], v[2])))


def dihedral(X: np.ndarray, a: int, b: int, c: int, d: int) -> float:
    b0, b1, b2 = X[a] - X[b], X[c] - X[b], X[d] - X[c]
    b1 = b1 / np.linalg.norm(b1)
    v, w = b0 - b0.dot(b1) * b1, b2 - b2.dot(b1) * b1
    return float(np.degrees(np.arctan2(np.cross(b1, v).dot(w), v.dot(w))))


def coords_memmap(npz: Path) -> np.memmap:
    """The stored coordinates of a terminal ensemble, read in place (the array is far larger than memory)."""
    zf = zipfile.ZipFile(npz)
    info = zf.getinfo("coords.npy")
    if info.compress_type != 0:
        raise SystemExit("coords.npy is compressed; read it with np.load instead")
    with open(npz, "rb") as fh:
        fh.seek(info.header_offset)
        h = fh.read(30)
        fh.seek(info.header_offset + 30 + int.from_bytes(h[26:28], "little") + int.from_bytes(h[28:30], "little"))
        ver = fh.read(8)
        n = int.from_bytes(fh.read(2) if ver[6] == 1 else fh.read(4), "little")
        d = ast.literal_eval(fh.read(n).decode())
        return np.memmap(npz, dtype=np.dtype(d["descr"]), mode="r", offset=fh.tell(), shape=d["shape"])


def main() -> None:
    from rdkit import Chem

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--step", type=int, default=25, help="every n-th stored draw (default 25)")
    a = ap.parse_args()

    mol = Chem.RemoveHs(pickle.load(open(CCD, "rb")))
    names = [at.GetProp("name") for at in mol.GetAtoms()]
    centres, bonds = geometry(mol)

    sample = sorted(p for p in (IID / "checkpoints").glob("step_*/structures/*.cif"))[0]
    lo, hi, order_names = ligand_slice(sample)
    order = [order_names.index(n) for n in names]
    if hi - lo != len(names):
        raise SystemExit(f"{hi - lo} ligand atoms in the dump against {len(names)} in the CCD molecule")

    xtal = np.load(XTAL, allow_pickle=True)["lig_ref"].astype(float)[order]
    ref_v = {i: signed_volume(xtal, i, nb) for i, _, nb in centres}
    ref_cis = [abs(dihedral(xtal, *q[:4])) < 90.0 for q in bonds]
    ccd = mol.GetConformer().GetPositions()
    agree = sum(np.sign(ref_v[i]) == np.sign(signed_volume(ccd, i, nb)) for i, _, nb in centres)

    def audit(X: np.ndarray) -> tuple[list[str], list[str]]:
        inv_c = [nm for i, nm, nb in centres if np.sign(signed_volume(X, i, nb)) != np.sign(ref_v[i])]
        inv_b = [q[4] for q, cis in zip(bonds, ref_cis) if (abs(dihedral(X, *q[:4])) < 90.0) != cis]
        return inv_c, inv_b

    reps = {}
    for p in sorted(PLANE.glob("aurodox-antibiotic_*.cif")):
        inv_c, inv_b = audit(read_cif_ligand(p, names))
        reps[p.stem.split("_", 1)[1]] = {"centres": inv_c, "bonds": inv_b}

    A = coords_memmap(IID / "tps_terminal_ensemble.npz")
    idx = np.arange(0, A.shape[0], a.step)
    nc = np.zeros(len(centres))
    nb_ = np.zeros(len(bonds))
    per_c, per_b = [], []
    for k in idx:
        X = np.asarray(A[k, lo:hi], dtype=float)[order]
        inv_c, inv_b = audit(X)
        per_c.append(len(inv_c))
        per_b.append(len(inv_b))
        for j, (_, nm, _) in enumerate(centres):
            nc[j] += nm in inv_c
        for j, q in enumerate(bonds):
            nb_[j] += q[4] in inv_b
    per_c, per_b = np.array(per_c), np.array(per_b)

    OUT.mkdir(parents=True, exist_ok=True)
    res = {
        "reference": "1HA3 ligand (cache/xtal_refs/eftu_switch/eftu_aurodox_mau_1HA3.npz)",
        "crystal_matches_ccd_centres": f"{agree}/{len(centres)}",
        "centres": [nm for _, nm, _ in centres],
        "bonds": [q[4] for q in bonds],
        "draws": {"frames": int(len(idx)), "stored": int(A.shape[0]), "step": a.step},
        "centre_mirrored": {nm: float(nc[j] / len(idx)) for j, (_, nm, _) in enumerate(centres)},
        "bond_flipped": {q[4]: float(nb_[j] / len(idx)) for j, q in enumerate(bonds)},
        "per_draw_centres": np.bincount(per_c, minlength=len(centres) + 1).tolist(),
        "per_draw_bonds": np.bincount(per_b, minlength=len(bonds) + 1).tolist(),
        "median_centres": float(np.median(per_c)),
        "any_mirrored": float(np.mean((per_c + per_b) > 0)),
        "states": reps,
    }
    (OUT / "stereo.json").write_text(json.dumps(res, indent=1))
    print(f"{len(idx)} of {A.shape[0]} draws; median {res['median_centres']:.0f} of {len(centres)} centres mirrored; "
          f"any defect in {100 * res['any_mirrored']:.1f}%")


if __name__ == "__main__":
    main()
