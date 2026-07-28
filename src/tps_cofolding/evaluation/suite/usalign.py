"""Optional USalign RMSD helper (ConforNets protocol reconciliation).

ConforNets switched from mdtraj/Kabsch to a USalign binary, noting 0.1–3 Å
global RMSD shifts (~1–2% success-rate change). This module shells out to
``third_party/confornets/packages/USalign`` when present and falls back to a
Kabsch Cα RMSD otherwise.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from tps_cofolding.paths import repo_root

__all__ = ["kabsch_rmsd", "resolve_usalign_binary", "usalign_rmsd"]


def resolve_usalign_binary() -> Path | None:
    candidates = [
        repo_root() / "third_party" / "confornets" / "packages" / "USalign",
        Path(shutil.which("USalign") or ""),
    ]
    for c in candidates:
        if c and c.is_file():
            return c
    return None


def kabsch_rmsd(mobile: np.ndarray, target: np.ndarray) -> float:
    """Cα / backbone Kabsch RMSD in Å for equal-length ``(N, 3)`` arrays."""
    a = np.asarray(mobile, dtype=np.float64)
    b = np.asarray(target, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 2 or a.shape[1] != 3:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    a = a - a.mean(axis=0)
    b = b - b.mean(axis=0)
    h = a.T @ b
    u, _, vt = np.linalg.svd(h)
    r = vt.T @ u.T
    if np.linalg.det(r) < 0:
        vt[-1, :] *= -1
        r = vt.T @ u.T
    a_rot = a @ r.T
    return float(np.sqrt(np.mean(np.sum((a_rot - b) ** 2, axis=1))))


def _write_ca_pdb(path: Path, coords: np.ndarray) -> None:
    lines = []
    for i, xyz in enumerate(np.asarray(coords), start=1):
        lines.append(
            f"ATOM  {i:5d}  CA  ALA A{i:4d}    "
            f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00  0.00           C\n"
        )
    lines.append("END\n")
    path.write_text("".join(lines), encoding="utf-8")


def usalign_rmsd(mobile: np.ndarray, target: np.ndarray) -> float:
    """RMSD via USalign binary when available; else Kabsch."""
    binary = resolve_usalign_binary()
    if binary is None:
        return kabsch_rmsd(mobile, target)
    with tempfile.TemporaryDirectory() as tmp:
        tdir = Path(tmp)
        mob = tdir / "mobile.pdb"
        tgt = tdir / "target.pdb"
        _write_ca_pdb(mob, mobile)
        _write_ca_pdb(tgt, target)
        proc = subprocess.run(
            [str(binary), str(mob), str(tgt), "-ter", "0"],
            check=False,
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            return kabsch_rmsd(mobile, target)
        # Parse "RMSD= x.xxx" from stdout
        for line in proc.stdout.splitlines():
            if "RMSD" in line.upper() and "=" in line:
                try:
                    return float(line.split("=")[-1].split()[0])
                except ValueError:
                    continue
        return kabsch_rmsd(mobile, target)
