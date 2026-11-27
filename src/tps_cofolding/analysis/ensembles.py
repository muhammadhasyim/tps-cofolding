"""Every structure a run kept for its untempered replica, with the collective variables stored beside it.

A run exports its terminal ensemble as one file in its run folder: the coordinates of every draw of replica 0, the
values of all stored collective variables, and the round of every draw. Rows run by round and, within a round,
by walker, and hold exactly the coordinates of the structures the run dumped at its checkpoints. The file names
no atoms; a structure dumped by the same run gives the atom order (its atoms are the first rows of the padded
coordinates) and serves as the template when a row is written out as mmCIF.

:class:`TerminalEnsemble` reads the small arrays at once and the coordinates on demand: memory-mapped when the
file stores them uncompressed (the ensembles of large targets exceed memory), read whole otherwise.
"""
from __future__ import annotations

import struct
import zipfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

__all__ = ["ENSEMBLE_FILE", "TerminalEnsemble", "dumped_structures", "npz_member"]

#: Name of the terminal ensemble in a run folder.
ENSEMBLE_FILE = "tps_terminal_ensemble.npz"
#: Where a run dumps the structures of replica 0 at its checkpoints, below the run folder.
DUMPED = "checkpoints/step_*/structures/r000_w*.cif"


def npz_member(path: str | Path, name: str) -> np.ndarray:
    """One array of an ``.npz`` file: memory-mapped when it is stored uncompressed, read whole otherwise.

    ``name`` is the name of the member in the archive (``"coords.npy"``).
    """
    from numpy.lib import format as npf

    with zipfile.ZipFile(path) as archive:
        info = archive.getinfo(name)
        if info.compress_type != 0:
            with archive.open(name) as fh:
                return npf.read_array(fh)
    with open(path, "rb") as f:
        f.seek(info.header_offset)
        n, m = struct.unpack("<HH", f.read(30)[26:30])
        f.seek(info.header_offset + 30 + n + m)
        version = npf.read_magic(f)
        shape, fortran, dtype = npf.read_array_header_1_0(f) if version == (1, 0) else npf.read_array_header_2_0(f)
        offset = f.tell()
    return np.memmap(path, dtype=dtype, mode="r", offset=offset, shape=shape, order="F" if fortran else "C")


def dumped_structures(run_dir: str | Path) -> list[Path]:
    """The structures of replica 0 that a run dumped at its checkpoints, sorted by checkpoint and walker."""
    import glob

    return [Path(f) for f in sorted(glob.glob(str(Path(run_dir) / DUMPED)))]


class TerminalEnsemble:
    """The terminal ensemble of one run.

    Attributes
    ----------
    run_dir, path :
        The run folder and the ensemble file in it.
    names :
        Names of the stored collective variables.
    cv :
        Their values, ``(n, len(names))``.
    round, walker :
        Round and walker of every row (the walker is the position of the row within its round).
    template :
        A structure dumped by the run: it gives the atom order.
    """

    def __init__(self, run_dir: str | Path, template: str | Path | None = None) -> None:
        self.run_dir, self.path = Path(run_dir), Path(run_dir) / ENSEMBLE_FILE
        self.names = [str(x) for x in np.asarray(npz_member(self.path, "cv_names.npy"))]
        self.cv = np.asarray(npz_member(self.path, "sample_cvs.npy"), dtype=float)
        self.round = np.asarray(npz_member(self.path, "sample_times.npy")).astype(int)
        u, first = np.unique(self.round, return_index=True)
        self.walker = np.arange(len(self.round)) - first[np.searchsorted(u, self.round)]
        self._xyz: np.ndarray | None = None
        if template is None:
            dumped = dumped_structures(self.run_dir)
            if not dumped:
                raise FileNotFoundError(f"{self.run_dir} holds no dumped structure to take the atom order from")
            template = dumped[0]
        self.template = Path(template)

    def __len__(self) -> int:
        return len(self.round)

    def column(self, name: str) -> np.ndarray:
        """The values of one stored collective variable."""
        return self.cv[:, self.names.index(name)]

    def all_coords(self) -> np.ndarray:
        """The stored coordinates ``(n, padded atoms, 3)`` as they are on disk (single precision, perhaps a
        memory map)."""
        if self._xyz is None:
            self._xyz = npz_member(self.path, "coords.npy")
        return self._xyz

    def coords(self, rows: Sequence[int] | np.ndarray) -> np.ndarray:
        """Coordinates of the given rows, ``(len(rows), padded atoms, 3)`` in double precision."""
        return np.asarray(self.all_coords()[np.asarray(rows)], dtype=float)

    def finite_rows(self, n_atoms: int | None = None, chunk: int = 4000) -> np.ndarray:
        """For every row, whether all coordinates of its first ``n_atoms`` atoms are finite (default: the atoms
        of the template). A row with a missing coordinate is no structure and must not stand for a mark."""
        n_atoms = len(self.atom_index()) if n_atoms is None else n_atoms
        xyz = self.all_coords()
        ok = np.ones(len(self), dtype=bool)
        for k in range(0, len(self), chunk):
            ok[k:k + chunk] = np.isfinite(np.asarray(xyz[k:k + chunk, :n_atoms])).all(axis=(1, 2))
        return ok

    def _structure(self) -> Any:
        import gemmi

        return gemmi.read_structure(str(self.template))

    def atom_index(self) -> dict[tuple[str, int, str], int]:
        """``(chain, residue number, atom name) -> column`` of the coordinates, from the template."""
        st = self._structure()
        return {(ch.name, r.seqid.num, a.name): i
                for i, (ch, r, a) in enumerate((ch, r, a) for ch in st[0] for r in ch for a in r)}

    def residue_names(self) -> dict[tuple[str, int], str]:
        """``(chain, residue number) -> residue name`` of the template."""
        return {(ch.name, r.seqid.num): r.name for ch in self._structure()[0] for r in ch}

    def elements(self) -> list[str]:
        """Element of every atom of the template, in the order of the coordinates."""
        return [a.element.name for ch in self._structure()[0] for r in ch for a in r]

    def write_structure(self, row: int, path: str | Path) -> Path:
        """Write the structure of ``row`` as mmCIF: the template's atoms at this row's positions."""
        import gemmi

        st = self._structure()
        X = self.coords([row])[0]
        for i, a in enumerate(a for ch in st[0] for r in ch for a in r):
            a.pos = gemmi.Position(*map(float, X[i]))
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        st.make_mmcif_document().write_file(str(path))
        return path

    def ident(self, row: int, run: str | None = None) -> dict[str, Any]:
        """What identifies a row: the run (``run`` if given, else the run folder), the row, its round and
        walker, and its stored collective variables by name."""
        return {"cell": str(self.run_dir) if run is None else run, "row": int(row), "round": int(self.round[row]),
                "walker": int(self.walker[row]), "cv": {n: float(v) for n, v in zip(self.names, self.cv[row])}}
