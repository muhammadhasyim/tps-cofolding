"""The weighted samples of the EF-Tu cells, one file per cell, and the cells of a plane.

A cell is read once with the paper's weights (:func:`tps_cofolding.analysis.load_cell`: uniform for independent
generation, epoch MBAR for a run under one OPES bias, self-normalised importance sampling on the untempered
replica of a composite run, after the burn-in of its campaign). Every stored collective variable is renamed and
converted to angstrom (:data:`~tps_cofolding_paper.eftu.tables.STORED_CVS`) and kept in single precision, with
the log-weights and the round and walker of every sample, in ``<planes>/cells/<input>__<method>.npz``, where
``<planes>`` is the folder of the EF-Tu planes
(:attr:`~tps_cofolding_paper.settings.PaperPaths.eftu_plane_dir`). A plane reads its two variables from these
files; no copy per plane is written.

The run folder of a cell must hold, as its newest checkpoint, the one of the round the paper analyses
(``cells.tsv``). Independent generation may have gone on: its later rounds are cut, which changes nothing else.
For every other method the weights depend on the last round, so a later checkpoint is refused.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from tps_cofolding.analysis import PlaneCell, load_cell, plane_cell
from tps_cofolding_paper.eftu.tables import INPUTS, STORED_CVS, EftuCell, eftu_cells, plane_of
from tps_cofolding_paper.settings import PaperPaths

__all__ = ["cache_cell", "cell_file", "cells_of", "in_angstrom", "load_plane_cells", "plane_paths", "read_columns"]


def plane_paths(paths: PaperPaths) -> PaperPaths:
    """``paths`` with the folder of landscapes and of cell files set to those of the EF-Tu planes, so that the
    functions of the landscape and structure packages write there."""
    return paths.with_(landscapes=paths.eftu_planes, cells=f"{paths.eftu_planes}/cells")


def cell_file(paths: PaperPaths, input: str, method: str) -> Path:
    """The file with the weighted samples of one cell."""
    return paths.eftu_plane_dir / "cells" / f"{input}__{method}.npz"


def cells_of(input: str, paths: PaperPaths) -> list[EftuCell]:
    """The cells of one Boltz input, in the order of the table."""
    return [c for c in eftu_cells(paths.reproduce) if c.input == input]


def in_angstrom(names, cv: np.ndarray) -> tuple[list[str], np.ndarray]:
    """The stored variables that the analysis uses, renamed and in angstrom (single precision)."""
    out_names, cols = [], []
    for j, n in enumerate(names):
        if n in STORED_CVS:
            out_names.append(STORED_CVS[n][0])
            cols.append(np.asarray(cv)[:, j] * STORED_CVS[n][1])
    return out_names, np.column_stack(cols).astype(np.float32)


def cache_cell(cell: EftuCell, paths: PaperPaths, *, overwrite: bool = False) -> Path:
    """Read one cell's run with the paper's weights and store it; an existing file is kept unless ``overwrite``."""
    path = cell_file(paths, cell.input, cell.method)
    if path.is_file() and not overwrite:
        return path
    samples = load_cell(paths.tree_run("eftu_cells", cell.target, cell.method), paths.indexed(cell.campaign))
    keep = np.ones(samples.n, dtype=bool)
    if samples.last_round > cell.analysed_round:
        if not cell.independent:
            raise ValueError(f"{cell.target}/{cell.method}: the run folder holds round {samples.last_round}, the paper "
                             f"analyses round {cell.analysed_round}; the weights of this method depend on the last "
                             "round, so the checkpoint of the analysed round must be the newest one")
        keep = samples.round <= cell.analysed_round
    names, cv = in_angstrom(samples.cv_names, samples.cv[keep])
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.npz")
    np.savez(tmp, cv=cv, lw=samples.log_weights[keep], step=samples.round[keep], walker=samples.walker[keep],
             names=np.array(names), cv_x=STORED_CVS[samples.plane[0]][0], cv_y=STORED_CVS[samples.plane[1]][0],
             estimator=json.dumps(samples.estimator), cell=f"{paths.eftu_cells}/{cell.target}/{cell.method}")
    tmp.replace(path)
    return path


def read_columns(path: Path, columns) -> dict[str, np.ndarray]:
    """Named variables of a cell file with its log-weights (``lw``), rounds (``step``) and walkers."""
    with np.load(path, allow_pickle=False) as z:
        names = [str(n) for n in z["names"]]
        out = {c: z["cv"][:, names.index(c)] for c in columns}
        out.update(lw=z["lw"], step=z["step"], walker=z["walker"], estimator=json.loads(str(z["estimator"])))
    return out


def load_plane_cells(plane: str, paths: PaperPaths) -> list[PlaneCell]:
    """The cells of the plane ``<input>-<plane>`` on its two variables, in the order of their file names.

    The order is part of the analysis: the bootstrap resamples the cells in turn from one random stream. A
    method without a cell file is left out.
    """
    input, _short, cv_x, cv_y = plane_of(plane)
    if input not in INPUTS:
        raise KeyError(f"no Boltz input {input!r}")
    out = []
    for c in sorted(cells_of(input, paths), key=lambda c: f"{c.method}.npz"):
        path = cell_file(paths, input, c.method)
        if not path.is_file():
            continue
        z = read_columns(path, (cv_x, cv_y))
        out.append(plane_cell(c.method, np.column_stack([z[cv_x], z[cv_y]]), z["lw"], z["step"],
                              estimator=z["estimator"], cv_x=cv_x, cv_y=cv_y))
    if not out:
        raise FileNotFoundError(f"no cell files for {plane} in {paths.eftu_plane_dir / 'cells'}")
    return out
