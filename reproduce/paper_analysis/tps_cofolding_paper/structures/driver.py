"""The structure at every state, transition state and intermediate of a target's landscape.

For each mark of the landscape document of a target, the representative is the medoid of the draws that lie near
it on the plane (:mod:`tps_cofolding.analysis.representatives`, :mod:`tps_cofolding.analysis.mark_structures`).
Draws come from the terminal ensembles of the target's cells, located by their own stored collective variables,
so no weights are involved. A cell whose run folder holds no terminal ensemble, or whose ensemble does not store
the two variables of the plane, is reported and left out.

Written below the folder of landscapes: ``structures/<name>_<mark>.cif`` for every mark (``S1``, ``T1-2-0``,
``I1-2-0`` and so on) and ``<name>_structures.json``, which lists for every mark its position, the file, the
cell and row it comes from, the number of draws the medoid was sought among, and for a state that is the
conformation of an earlier one the key of that state (``same_as``).

    python -m tps_cofolding_paper.structures --runs RUNS --analysis ANALYSIS --targets chignolin rnp_8cjg
"""
from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from tps_cofolding.analysis import EnsembleCell, PickedMark, RepresentativeSettings, TerminalEnsemble, pick_mark_structures
from tps_cofolding.analysis.ensembles import ENSEMBLE_FILE
from tps_cofolding_paper.landscapes import paper_targets, scale
from tps_cofolding_paper.landscapes.targets import PaperTarget
from tps_cofolding_paper.settings import PaperPaths, add_root_options
from tps_cofolding_paper.structures.tables import atoms_of

__all__ = ["ensemble_cells", "main", "pick"]


def _log(msg: str) -> None:
    print(time.strftime("[%H:%M:%S] ") + msg, flush=True)


def ensemble_cells(target: PaperTarget, document: dict[str, Any], paths: PaperPaths,
                   log: Callable[[str], None] = _log) -> list[EnsembleCell]:
    """The cells of a landscape document whose structures can be used, with their positions on its plane."""
    cv_x, cv_y = document["cv_x"], document["cv_y"]
    out = []
    for c in document["cells"]:
        cell = target.cell(c["method"])
        run = paths.run_dir(cell.archived_run)
        if not (run / ENSEMBLE_FILE).is_file():
            log(f"{target.stored_name}: no terminal ensemble in {cell.archived_run}")
            continue
        ensemble = TerminalEnsemble(run)
        if cv_x not in ensemble.names or cv_y not in ensemble.names:
            log(f"{target.stored_name}: the terminal ensemble of {cell.stored_method} lacks {cv_x} / {cv_y}")
            continue
        xy = np.column_stack([ensemble.column(cv_x) * scale(cv_x), ensemble.column(cv_y) * scale(cv_y)])
        out.append(EnsembleCell(method=c["method"], ensemble=ensemble, xy=xy, last_round=cell.analysed_round,
                                run=cell.archived_run))
    return out


def pick(
    target: PaperTarget,
    paths: PaperPaths,
    tag: str = "",
    settings: RepresentativeSettings = RepresentativeSettings(),
    *,
    write: bool = True,
    log: Callable[[str], None] = _log,
) -> tuple[dict[str, Any], list[PickedMark], list[EnsembleCell]]:
    """Choose and write the representative structures of one target.

    ``tag`` selects another document of the target than the merged one (``"_pooled"``, ``"_m_iid"``). Returns
    the document of structures, the picked marks and the cells they refer to.
    """
    name = f"{target.stored_name}{tag}"
    document = json.loads(paths.document(name).read_text(encoding="utf-8"))
    cells = ensemble_cells(target, document, paths, log)
    focus, core = atoms_of(target.stored_name)
    picked = pick_mark_structures(document, cells, focus, core, settings) if cells else []
    res: dict[str, Any] = {"target": target.stored_name, "reading": tag or "pooled", "r_pick_bins": settings.r_pick, "marks": []}
    for p in picked:
        key = p.mark["key"]
        if p.cell is None:
            res["marks"].append(p.to_dict(cells))
            continue
        out = paths.structure(name, key)
        if write:
            cells[p.cell].ensemble.write_structure(p.row, out)
        res["marks"].append(p.to_dict(cells, paths.relative_to_analysis(out)))
        e = cells[p.cell].ensemble
        log(f"{name} {key}: {cells[p.cell].method} draw (round {e.round[p.row]}, walker {e.walker[p.row]}), {p.n} draws "
            f"within {settings.r_pick} bins, median RMSD to the medoid {p.medoid_rmsd_median:.2f} A"
            + (f"; the conformation of {p.same_as} ({p.same_max_displacement:.2f} A < {settings.same} A)" if p.same_as else ""))
    if write:
        paths.structures_document(name).write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    return res, picked, cells


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_root_options(ap)
    ap.add_argument("--targets", nargs="+", required=True, help="targets by their name in the index")
    ap.add_argument("--tag", default="", help="suffix of the document read instead of the merged one")
    a = ap.parse_args(argv)
    paths = PaperPaths.from_options(a)
    targets = paper_targets(paths.reproduce)
    for t in a.targets:
        pick(targets[t], paths, a.tag)


if __name__ == "__main__":
    main()
