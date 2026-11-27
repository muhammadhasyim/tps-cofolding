"""The histories of the cells of a target on its scoring grid: from the run folders, and kept in one file.

Reading the runs and solving the weights at every scoring round is the slow part of the comparison
(:func:`tps_cofolding.analysis.coverage.cell_history`), so it runs once per target and is stored
(:func:`gather_target`, :func:`write_histories`, :func:`read_histories`). The weights are the paper's: epoch MBAR
for a run under one OPES bias that still moved after the burn-in of its last round, and self-normalised
importance sampling with the bias in force before each draw otherwise, on the untempered replica of a ladder. The
burn-in of the campaign applies to every cell, independent generation included. A cell is followed up to its last
round in the table of cells.
"""
from __future__ import annotations

import logging
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from tps_cofolding.analysis.cell import cell_kind, frozen_before_burnin, plane_spec, read_campaign
from tps_cofolding.analysis.coverage import CellHistory, cell_history, grid_index
from tps_cofolding.analysis.settings import ComparisonSettings
from tps_cofolding.analysis.weights import CellRows, load_cell_rows
from tps_cofolding.reweighting.epoch_mbar import ReplayMismatchError
from tps_cofolding_paper.landscapes.targets import PaperCell
from tps_cofolding_paper.methods_comparison.tables import ComparisonTarget, stored_compute
from tps_cofolding_paper.settings import PaperPaths

__all__ = [
    "gather_cell",
    "gather_target",
    "histories_file",
    "load_rows_for_comparison",
    "read_histories",
    "write_histories",
]

logger = logging.getLogger(__name__)

#: Names under which the first stored histories keep each array (read by :func:`read_histories`).
_STORED_NAMES = {"density": "final", "histogram": "raw", "densities": "H", "bin_ess_rounds": "BE",
                 "compute": "gh", "last_round": "r_end"}
#: The first stored histories call epoch MBAR ``mbar``.
_STORED_ESTIMATOR = {"mbar": "epoch_mbar"}


def histories_file(paths: PaperPaths, stored_target: str) -> Path:
    """The file holding the histories of the cells of one target."""
    return paths.methods_comparison_dir / "histories" / f"{stored_target}.npz"


def write_histories(path: Path, cells: Mapping[str, CellHistory], unit_hours: float) -> None:
    """Store the histories of a target: every array of every cell under ``<method>::<name>``, and the compute of
    one round of the independent generation under ``unit``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    flat = {"unit": np.asarray(unit_hours)}
    for m, c in cells.items():
        for k, v in c.to_arrays().items():
            flat[f"{m}::{k}"] = v
    np.savez_compressed(path, **flat)


def read_histories(path: Path) -> tuple[dict[str, CellHistory], float]:
    """The histories of a target and the compute of one round of its independent generation.

    Files written by :func:`write_histories` and the first stored ones, which name some arrays differently, are
    both read.
    """
    with np.load(path, allow_pickle=False) as z:
        unit = float(z["unit"] if "unit" in z.files else z["u"])
        raw: dict[str, dict[str, np.ndarray]] = {}
        for key in z.files:
            if "::" in key:
                m, k = key.split("::")
                raw.setdefault(m, {})[k] = z[key]
    cells = {}
    for m, arrays in raw.items():
        named = {k: arrays[_STORED_NAMES.get(k, k)] if _STORED_NAMES.get(k, k) in arrays else arrays[k]
                 for k in ("density", "bin_ess", "histogram", "rounds", "first", "densities", "bin_ess_rounds",
                           "last_round", "estimator")}
        compute = arrays.get("compute", arrays.get(_STORED_NAMES["compute"]))
        if compute is not None:
            named["compute"] = compute
        named["estimator"] = np.asarray(_STORED_ESTIMATOR.get(str(named["estimator"]), str(named["estimator"])))
        cells[m] = CellHistory.from_arrays(named)
    return cells, unit


def load_rows_for_comparison(run_dir: Path, campaign: Path) -> CellRows:
    """Every stored sample of a cell with the paper's weights for the comparison of methods (see the module
    docstring). A replay of the bias that disagrees with what the run stored falls back to self-normalised
    importance sampling with the bias before each draw."""
    data = read_campaign(campaign)
    kind = cell_kind(data)
    if kind == "opes" and not frozen_before_burnin(run_dir, plane_spec(data).burnin_fraction):
        try:
            return load_cell_rows(run_dir, data, estimator="epoch_mbar")
        except ReplayMismatchError as exc:
            logger.warning("%s: the replay of the bias failed (%s); importance sampling with the bias before each "
                           "draw", run_dir, exc)
    return load_cell_rows(run_dir, data, estimator="snis")


def gather_cell(
    paths: PaperPaths,
    target: ComparisonTarget,
    cell: PaperCell,
    settings: ComparisonSettings = ComparisonSettings(),
) -> CellHistory | None:
    """The history of one cell from its run folder, with the compute of ``compute.tsv`` at its scoring rounds
    (``nan`` at a round the table does not hold)."""
    rows = load_rows_for_comparison(paths.run_dir(cell.archived_run), paths.indexed(cell.campaign))
    flat = grid_index(rows.column(target.plane[0]), rows.column(target.plane[1]), target.x_range, target.y_range,
                      settings.n_bins)
    hours = stored_compute().get((target.name, cell.method), {})
    return cell_history(
        flat, rows.round, rows.replica, rows.valid, rows.log_weights_of, rows.burnin_fraction,
        last_round=cell.analysed_round, estimator=rows.estimator,
        compute_of=lambda rounds: np.array([hours.get(int(r), np.nan) for r in rounds]), settings=settings,
    )


def gather_target(
    paths: PaperPaths,
    target: ComparisonTarget,
    settings: ComparisonSettings = ComparisonSettings(),
    *,
    overwrite: bool = False,
) -> dict[str, CellHistory]:
    """The histories of every cell of a target, read from the stored file when there is one."""
    path = histories_file(paths, target.stored_name)
    if path.is_file() and not overwrite:
        return read_histories(path)[0]
    cells = {}
    for cell in target.cells:
        h = gather_cell(paths, target, cell, settings)
        if h is not None:
            cells[cell.method] = h
    write_histories(path, cells, target.unit_hours)
    return cells
