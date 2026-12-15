"""Checks on a dragged structure (heavy atoms): chirality, bonds, contacts, and its distance to model structures.

Atoms are described as by :func:`tps_cofolding.forcefields.structure.read_heavy_atoms`: (residue number, residue
name or "LIG", atom name, element), and coordinates are in Å.
"""
from __future__ import annotations

import numpy as np


def kabsch_rmsd(a: np.ndarray, b: np.ndarray) -> float:
    """RMSD (Å) of two structures (n, 3) after the best superposition (rotation without reflection)."""
    a0, b0 = a - a.mean(0), b - b.mean(0)
    u, s, vt = np.linalg.svd(a0.T @ b0)
    d = np.sign(np.linalg.det(u @ vt))
    e0 = (a0 ** 2).sum() + (b0 ** 2).sum()
    return float(np.sqrt(max(e0 - 2.0 * (s[0] + s[1] + d * s[2]), 0.0) / len(a)))


_METAL_ELEMENTS = frozenset({"MG", "ZN", "CA", "MN", "FE", "CU", "CO", "NI", "NA", "K", "CL"})


def _polymer_residue_blocks(atoms) -> list[tuple[int, dict[str, int]]]:
    """Group contiguous polymer atoms into ``(resseq, {atom_name: atom_idx})`` blocks without cross-chain collisions."""
    blocks: list[tuple[int, dict[str, int]]] = []
    cur_res: int | None = None
    cur_rname: str | None = None
    cur_map: dict[str, int] = {}
    for i, a in enumerate(atoms):
        if a[1] == "LIG":
            if cur_map and cur_res is not None:
                blocks.append((cur_res, cur_map))
            cur_res, cur_rname, cur_map = None, None, {}
            continue
        rnum, rname, aname = int(a[0]), str(a[1]), str(a[2])
        if cur_res != rnum or cur_rname != rname or aname in cur_map:
            if cur_map and cur_res is not None:
                blocks.append((cur_res, cur_map))
            cur_res, cur_rname, cur_map = rnum, rname, {}
        cur_map[aname] = i
    if cur_map and cur_res is not None:
        blocks.append((cur_res, cur_map))
    return blocks


def bonded(atoms, x: np.ndarray) -> np.ndarray:
    """Covalently bonded heavy-atom pairs: within 1.95 Å (2.3 Å for S-S) and in the same residue, or the peptide C-N of
    consecutive residues. Close contacts between other residues are clashes of the structure, not bonds."""
    d = np.linalg.norm(x[:, None] - x[None], axis=-1)
    n = len(atoms)
    block_id = np.full(n, -1, dtype=int)
    block_res: list[int] = []
    for bid, (rnum, amap) in enumerate(_polymer_residue_blocks(atoms)):
        block_res.append(rnum)
        for idx in amap.values():
            block_id[idx] = bid
    # Non-metal LIG atoms may still share intra-ligand covalent bonds (< 1.95 A); monoatomic ions never form covalent bonds.
    lig_group = np.array(
        [-2 if (a[1] == "LIG" and str(a[3]).upper() not in _METAL_ELEMENTS) else -3 - i for i, a in enumerate(atoms)]
    )
    group = np.where(block_id >= 0, block_id, lig_group)
    name = np.array([a[2] for a in atoms])
    same = group[:, None] == group[None]
    pep = np.zeros((n, n), dtype=bool)
    for bid in range(len(block_res) - 1):
        if block_res[bid + 1] - block_res[bid] == 1:
            c_idx = next((idx for idx in np.flatnonzero(block_id == bid) if atoms[idx][2] == "C"), None)
            n_idx = next((idx for idx in np.flatnonzero(block_id == bid + 1) if atoms[idx][2] == "N"), None)
            if c_idx is not None and n_idx is not None:
                pep[c_idx, n_idx] = True
    ss = (name[:, None] == "SG") & (name[None] == "SG") & (d < 2.3)
    return ((d < 1.95) & (same | pep | pep.T) | ss) & ~np.eye(len(d), dtype=bool)


def chirality_volumes(atoms, x: np.ndarray) -> np.ndarray:
    """Signed volume at each C-alpha that has a C-beta (the same sign for every L residue). ``x``: (..., n, 3)."""
    rows = [
        [amap["CA"], amap["N"], amap["C"], amap["CB"]]
        for _r, amap in _polymer_residue_blocks(atoms)
        if all(n in amap for n in ("CA", "N", "C", "CB"))
    ]
    q = np.array(rows, dtype=int).reshape(-1, 4)
    if len(q) == 0:
        return np.zeros(x.shape[:-2] + (0,), dtype=float)
    ca, n, c, cb = (x[..., q[:, k], :] for k in range(4))
    return np.einsum("...ij,...ij->...i", n - ca, np.cross(c - ca, cb - ca))


class Geometry:
    """Checks of one structure against its start, to store with each record of a drag.

    ``atoms``: (residue number, residue name, atom name, element) per heavy atom; ``x_start`` (n, 3) the heavy atoms
    at the start; ``refs``: (label, cv values, coords) of model structures to compare with; ``cv_func`` the
    collective variables on heavy atoms. Calling the object with heavy atoms (n, 3) returns

        chir_flips    number of chiral centres (C-alpha of residues with a C-beta, ligand sulfoxides) whose signed
                      volume changed sign since the start
        bond_dev      largest change of a covalent bond length since the start (Å)
        min_contact   shortest distance between atoms that are neither bonded nor 1-3 (Å)
        rmsd_start    RMSD to the start (Å)
        rmsd_model    RMSD to the model structure nearest in the collective variables (Å; nan without ``refs``)
        model_ref     index of that structure (-1 without ``refs``)
    """

    def __init__(self, atoms, x_start: np.ndarray, refs, cv_func):
        self.x_start = np.array(x_start)
        chir_rows = [
            [amap["CA"], amap["N"], amap["C"], amap["CB"]]
            for _r, amap in _polymer_residue_blocks(atoms)
            if all(n in amap for n in ("CA", "N", "C", "CB"))
        ]
        self.chir = np.array(chir_rows, dtype=int).reshape(-1, 4)
        self.sulfoxide = self._sulfoxides(atoms, self.x_start)  # (m, 4): sulfur and its three heavy neighbours
        self.chir0 = self._chir(self.x_start)
        d = np.linalg.norm(self.x_start[:, None] - self.x_start[None], axis=-1)
        bond = bonded(atoms, self.x_start)
        self.bi, self.bj = np.nonzero(np.triu(bond))
        self.b0 = d[self.bi, self.bj]
        near = bond | (bond.astype(int) @ bond.astype(int) > 0) | np.eye(len(d), dtype=bool)  # bonded or 1-3
        self.ni, self.nj = np.nonzero(np.triu(~near))
        self.refs = [(lab, np.asarray(cv), np.asarray(x)) for lab, cv, x in refs]
        self.cv_func = cv_func

    @staticmethod
    def _sulfoxides(atoms, x: np.ndarray) -> np.ndarray:
        """Ligand sulfur atoms with exactly three heavy neighbours within 2 Å (a sulfoxide: a stereocentre that the
        force field does not hold), as rows (S, neighbour, neighbour, neighbour) in atom order."""
        rows = []
        for i, a in enumerate(atoms):
            if a[1] == "LIG" and a[3] == "S":
                nb = [j for j, b in enumerate(atoms) if j != i and b[1] == "LIG" and np.linalg.norm(x[j] - x[i]) < 2.0]
                if len(nb) == 3:
                    rows.append([i, *nb])
        return np.array(rows, dtype=int).reshape(-1, 4)

    def _chir(self, x):
        out = []
        if len(self.chir):
            ca, n, c, cb = (x[self.chir[:, k]] for k in range(4))
            out.append(np.sign(np.einsum("ij,ij->i", n - ca, np.cross(c - ca, cb - ca))))
        if len(self.sulfoxide):
            s, a, b, c = (x[self.sulfoxide[:, k]] for k in range(4))
            out.append(np.sign(np.einsum("ij,ij->i", a - s, np.cross(b - s, c - s))))
        return np.concatenate(out) if out else np.zeros(0)

    def __call__(self, xh: np.ndarray) -> dict:
        s, _ = self.cv_func(xh)
        k = int(np.argmin([np.linalg.norm(cv - s) for _, cv, _ in self.refs])) if self.refs else -1
        return {
            "chir_flips": float((self._chir(xh) != self.chir0).sum()),
            "bond_dev": float(np.abs(np.linalg.norm(xh[self.bi] - xh[self.bj], axis=1) - self.b0).max()),
            "min_contact": float(np.linalg.norm(xh[self.ni] - xh[self.nj], axis=1).min()),
            "rmsd_start": kabsch_rmsd(xh, self.x_start),
            "rmsd_model": kabsch_rmsd(xh, self.refs[k][2]) if k >= 0 else np.nan,
            "model_ref": float(k),
        }
