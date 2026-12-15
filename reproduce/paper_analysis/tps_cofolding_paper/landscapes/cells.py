"""The weighted samples of every cell, kept in one file per cell.

Reading a run and solving its weights is the slow part of the analysis (:func:`tps_cofolding.analysis.load_cell`),
so it runs once per cell and its result is stored: the values of all stored collective variables (single
precision), the log-weights, the round and walker of every sample, the names of the variables, the two that span
the plane and the estimator used. :func:`load_cells` turns the files of a target into the cells on the plane that
the landscape analysis takes. The files are in the folder of cell files below the root of the analysis products
(:attr:`~tps_cofolding_paper.settings.PaperPaths.cell_dir`).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from tps_cofolding.analysis import PlaneCell, load_cell, plane_cell
from tps_cofolding_paper.landscapes.targets import PaperCell, PaperTarget, scale
from tps_cofolding_paper.settings import PaperPaths

__all__ = ["cache_cell", "cell_order", "load_cells", "read_cell_file", "write_cell_file"]


def write_cell_file(path: Path, *, cv, log_weights, round, walker, names, cv_x: str, cv_y: str, estimator, run: str) -> None:
    """Store one cell's weighted samples (see the module docstring for the content)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, cv=np.asarray(cv).astype(np.float32), lw=np.asarray(log_weights), step=np.asarray(round),
             walker=np.asarray(walker), names=np.array([str(n) for n in names]), cv_x=cv_x, cv_y=cv_y,
             estimator=json.dumps(estimator), cell=run)


def cache_cell(target: PaperTarget, cell: PaperCell, paths: PaperPaths, *, overwrite: bool = False) -> Path:
    """Read one cell's run with the paper's weights and store it; an existing file is kept unless ``overwrite``.

    Independent draws get uniform weights and no burn-in; a run under one OPES bias epoch MBAR unless every kept
    sample was drawn under the frozen bias; a composite run self-normalised importance sampling on its untempered
    replica (the defaults of :func:`tps_cofolding.analysis.load_cell`). A target with a plane of its own (the
    Runs N' Poses complexes) is weighted by self-normalised importance sampling, and its samples off that plane
    are dropped.
    """
    path = paths.cell_file(cell.stored_target, cell.stored_method)
    if path.is_file() and not overwrite:
        return path
    run_dir = paths.run_dir(cell.archived_run)
    campaign = paths.indexed(cell.campaign)
    if target.plane is None:
        samples = load_cell(run_dir, campaign)
        keep = np.ones(samples.n, dtype=bool)
        cv_x, cv_y = samples.plane
    else:
        samples = load_cell(run_dir, campaign, estimator="snis")
        cv_x, cv_y = target.plane
        keep = np.isfinite(samples.log_weights) & np.isfinite(samples.on_plane(cv_x, cv_y)).all(1)
    if samples.last_round > cell.analysed_round:
        if not cell.independent:
            raise ValueError(
                f"{cell.stored_target}/{cell.stored_method}: run folder holds round {samples.last_round}, "
                f"the paper analyses round {cell.analysed_round}; biased weights depend on the last round",
            )
        keep = keep & (samples.round <= cell.analysed_round)
    write_cell_file(path, cv=samples.cv[keep], log_weights=samples.log_weights[keep], round=samples.round[keep],
                    walker=samples.walker[keep], names=samples.cv_names, cv_x=cv_x, cv_y=cv_y,
                    estimator=samples.estimator, run=cell.archived_run)
    return path


def read_cell_file(path: Path, method: str) -> PlaneCell:
    """The cell on its plane from a cell file, in the units of the analysis.

    The stored values are single precision and are scaled to angstrom in single precision before they are
    widened, which is what the stored products were computed from.
    """
    with np.load(path, allow_pickle=False) as z:
        names = [str(n) for n in z["names"]]
        cv_x, cv_y = str(z["cv_x"]), str(z["cv_y"])
        ix, iy = names.index(cv_x), names.index(cv_y)
        xy = np.column_stack([z["cv"][:, ix] * scale(cv_x), z["cv"][:, iy] * scale(cv_y)])
        return plane_cell(method, xy, z["lw"], z["step"], estimator=json.loads(str(z["estimator"])), cv_x=cv_x, cv_y=cv_y)


def cell_order(cells: list[PaperCell]) -> list[PaperCell]:
    """The cells in the order of their file names.

    The order is part of the analysis: the bootstrap resamples the cells in turn from one random stream, and ties
    between methods are broken by it. It is the order in which the stored products were computed.
    """
    return sorted(cells, key=lambda c: f"{c.stored_method}.npz")


def load_cells(target: PaperTarget, paths: PaperPaths) -> list[PlaneCell]:
    """All cells of a target on its plane, labelled with their stored method names, in file order."""
    out = []
    for c in cell_order(list(target.cells)):
        path = paths.cell_file(c.stored_target, c.stored_method)
        if not path.is_file():
            raise FileNotFoundError(f"no cell file for {c.target} / {c.method}: {path.name}")
        out.append(read_cell_file(path, c.stored_method))
    return out
