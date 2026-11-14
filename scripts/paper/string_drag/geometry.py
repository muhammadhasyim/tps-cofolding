"""Checks on a dragged structure (heavy atoms): chirality, bonds, contacts, and its distance to model structures."""
from __future__ import annotations

import numpy as np


def kabsch_rmsd(a: np.ndarray, b: np.ndarray) -> float:
    a0, b0 = a - a.mean(0), b - b.mean(0)
    u, s, vt = np.linalg.svd(a0.T @ b0)
    d = np.sign(np.linalg.det(u @ vt))
    e0 = (a0 ** 2).sum() + (b0 ** 2).sum()
    return float(np.sqrt(max(e0 - 2.0 * (s[0] + s[1] + d * s[2]), 0.0) / len(a)))


def bonded(atoms, x: np.ndarray) -> np.ndarray:
    """Covalently bonded heavy-atom pairs: within 1.95 Å (2.3 Å for S-S) and in the same residue, or the peptide C-N of
    consecutive residues. Close contacts between other residues are clashes of the structure, not bonds."""
    d = np.linalg.norm(x[:, None] - x[None], axis=-1)
    res = np.array([a[0] if a[1] != "LIG" else -1 for a in atoms])
    name = np.array([a[2] for a in atoms])
    same = res[:, None] == res[None]
    pep = ((res[None] - res[:, None]) == 1) & (name[:, None] == "C") & (name[None] == "N") & (res[:, None] >= 0)
    ss = (name[:, None] == "SG") & (name[None] == "SG") & (d < 2.3)
    return ((d < 1.95) & (same | pep | pep.T) | ss) & ~np.eye(len(d), dtype=bool)


def chirality_volumes(atoms, x: np.ndarray) -> np.ndarray:
    """Signed volume at each C-alpha that has a C-beta (the same sign for every L residue). ``x``: (..., n, 3)."""
    ix = {(a[0], a[2]): i for i, a in enumerate(atoms) if a[1] != "LIG"}
    q = np.array([[ix[(r, "CA")], ix[(r, "N")], ix[(r, "C")], ix[(r, "CB")]]
                  for r in sorted({a[0] for a in atoms}) if all((r, n) in ix for n in ("CA", "N", "C", "CB"))])
    ca, n, c, cb = (x[..., q[:, k], :] for k in range(4))
    return np.einsum("...ij,...ij->...i", n - ca, np.cross(c - ca, cb - ca))


class Geometry:
    """``atoms``: (residue number, residue name, atom name, element) per heavy atom; ``refs``: (label, cv values, coords)."""

    def __init__(self, atoms, x_start: np.ndarray, refs, cv_func):
        self.x_start = np.array(x_start)
        ix = {(a[0], a[2]): i for i, a in enumerate(atoms) if a[1] != "LIG"}
        self.chir = np.array([[ix[(r, "CA")], ix[(r, "N")], ix[(r, "C")], ix[(r, "CB")]]
                              for r in sorted({a[0] for a in atoms}) if all((r, n) in ix for n in ("CA", "N", "C", "CB"))])
        self.chir0 = self._chir(self.x_start)
        d = np.linalg.norm(self.x_start[:, None] - self.x_start[None], axis=-1)
        bond = bonded(atoms, self.x_start)
        self.bi, self.bj = np.nonzero(np.triu(bond))
        self.b0 = d[self.bi, self.bj]
        near = bond | (bond.astype(int) @ bond.astype(int) > 0) | np.eye(len(d), dtype=bool)  # bonded or 1-3
        self.ni, self.nj = np.nonzero(np.triu(~near))
        self.refs = [(lab, np.asarray(cv), np.asarray(x)) for lab, cv, x in refs]
        self.cv_func = cv_func

    def _chir(self, x):
        if not len(self.chir):
            return np.zeros(0)
        ca, n, c, cb = (x[self.chir[:, k]] for k in range(4))
        return np.sign(np.einsum("ij,ij->i", n - ca, np.cross(c - ca, cb - ca)))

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
