"""The planes of the EF-Tu study, from the run folders of its cells to the documents the figures and the
adiabatic mapping read.

Stages, in order (products below ``<analysis>/<eftu_planes>``; a plane is ``<input>-<plane>``):

``cache``       the weighted samples of every cell, ``cells/<input>__<method>.npz``
                (:mod:`tps_cofolding_paper.eftu.cells`);
``analyze``     for every plane the chain of the landscape package (two scales, the pooled surface and every
                method's own, what the methods agree on, the merge of the scales): ``<plane>_pooled.json``,
                ``<plane>_m_<method>.json``, ``<plane>_full.json``, ``<plane>_core.json`` (and the same with
                ``<plane>_core`` in place of ``<plane>``) with their surfaces ``..._surface.npz``; the merged
                consensus as ``<plane>_strict.json``; and ``<plane>.json``, the consensus with a string to every
                shallow hollow that at least three methods reproduce
                (:mod:`tps_cofolding.analysis.shallow_hollows`), with ``<plane>_surface.npz``;
``valid``       for every cell, which rows of its terminal ensemble hold a complete structure,
                ``valid/<target>__<method>.npy`` (optional: without it the rows a structure is chosen among
                are checked);
``structures``  the representative structure of every state, transition state and robust intermediate of a
                plane, ``structures/<plane>_<mark>.cif`` and ``<plane>_structures.json``
                (:mod:`tps_cofolding.analysis.mark_structures`), then its route;
``routes``      the route of a plane alone, ``<plane>_route.json`` and, where it was thinned,
                ``<plane>_route_full.json`` (:mod:`tps_cofolding.analysis.routes`).

``<plane>.json``, ``<plane>_structures.json``, ``<plane>_route.json`` and the structures are what the EF-Tu
systems of :mod:`tps_cofolding_paper.adiabatic_mapping` read.

    python -m tps_cofolding_paper.eftu cache      --runs RUNS --analysis ANALYSIS
    python -m tps_cofolding_paper.eftu analyze    --analysis ANALYSIS --inputs gdp --planes couple
    python -m tps_cofolding_paper.eftu structures --runs RUNS --analysis ANALYSIS --inputs gdp --planes couple

Every state of every plane is on its route (no ceiling on the landscape), and protein selections are kept to
chain A, since the ternary input holds a second amino-acid residue numbered 1, the esterified Phe.
"""
from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from tps_cofolding.analysis import (
    EnsembleCell,
    LandscapeSettings,
    PickedMark,
    PooledSurface,
    RepresentativeSettings,
    TerminalEnsemble,
    pick_mark_structures,
)
from tps_cofolding.analysis.ensembles import ENSEMBLE_FILE
from tps_cofolding.analysis.routes import continuous_route, thin_route, walk_states
from tps_cofolding.analysis.settings import HollowSettings, RouteSettings
from tps_cofolding.analysis.shallow_hollows import HollowOutcome, connect_shallow_hollows
from tps_cofolding_paper.eftu.cells import cache_cell, cells_of, load_plane_cells, plane_paths
from tps_cofolding_paper.eftu.tables import INPUTS, PROTEIN_CHAIN, STORED_CVS, atoms_of, eftu_cells, plane_names, plane_of
from tps_cofolding_paper.landscapes.driver import TargetProducts, analyze_cells, write_products
from tps_cofolding_paper.settings import PaperPaths, add_root_options

__all__ = ["ROUTE", "analyze_plane", "cache", "ensemble_cells", "main", "mark_entry", "pick", "pick_structures", "route",
           "route_of", "valid_rows"]

#: The route of an EF-Tu plane takes every state, whatever its height.
ROUTE = RouteSettings(f_max=float("inf"))
_ANALYSIS_NAME = {v[0]: (k, v[1]) for k, v in STORED_CVS.items()}


def _log(msg: str) -> None:
    print(time.strftime("[%H:%M:%S] ") + msg, flush=True)


def _write_json(path, document: dict[str, Any]) -> None:
    path.write_text(json.dumps(document, indent=1, default=float), encoding="utf-8")


def cache(paths: PaperPaths, inputs: Sequence[str] | None = None, methods: Sequence[str] | None = None, *,
          overwrite: bool = False, log: Callable[[str], None] = _log) -> list:
    """Store the weighted samples of the cells of ``inputs`` (default: all); a cell that cannot be read is
    reported and skipped."""
    done = []
    for c in eftu_cells(paths.reproduce):
        if (inputs and c.input not in inputs) or (methods and c.method not in methods):
            continue
        try:
            done.append(cache_cell(c, paths, overwrite=overwrite))
            log(f"cell file {done[-1].name}")
        except Exception as exc:  # noqa: BLE001 - a missing run must not stop the other cells
            log(f"FAILED {c.target}/{c.method}: {type(exc).__name__}: {exc}")
    return done


def analyze_plane(
    plane: str,
    paths: PaperPaths,
    settings: LandscapeSettings = LandscapeSettings(),
    hollows: HollowSettings = HollowSettings(),
    *,
    write: bool = True,
    log: Callable[[str], None] = _log,
) -> tuple[TargetProducts, dict[str, Any], list[HollowOutcome]]:
    """The landscape chain of one plane and its shallow hollows.

    Returns the products of the chain (``products.merged`` is the strict consensus), the document with the
    hollows connected and what became of each hollow.
    """
    products = analyze_cells(plane, load_plane_cells(plane, paths), settings, log=log)
    connected, outcomes = connect_shallow_hollows(products.merged, products.surfaces[plane], settings, hollows)
    for o in outcomes:
        log(f"{plane}: hollow at ({o.xy[0]:.2f}, {o.xy[1]:.2f}), {len(o.methods)} methods: "
            + (f"state {o.state}, joined to state {o.joined_to}" if o.state is not None else f"left merged ({o.why})"))
    document = connected.to_dict()
    if write:
        pp = plane_paths(paths)
        write_products(products, pp)
        _write_json(pp.document(f"{plane}_strict"), products.merged.to_dict())
        _write_json(pp.document(plane), document)
    return products, document, outcomes


def valid_rows(paths: PaperPaths, target: str, method: str, *, compute: bool = False) -> np.ndarray | None:
    """Which rows of a cell's terminal ensemble hold a complete structure: the stored mask, computed and stored
    first with ``compute``; ``None`` when there is none."""
    path = paths.eftu_plane_dir / "valid" / f"{target}__{method}.npy"
    if path.is_file():
        return np.load(path)
    if not compute:
        return None
    ok = TerminalEnsemble(paths.tree_run("eftu_cells", target, method)).finite_rows()
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, ok)
    return ok


def ensemble_cells(plane: str, document: dict[str, Any], paths: PaperPaths,
                   log: Callable[[str], None] = _log) -> list[EnsembleCell]:
    """The cells of a plane whose structures can be used, with the position of every row on the plane in
    angstrom. Rows that a stored mask marks as incomplete get no position."""
    input, _short, cv_x, cv_y = plane_of(plane)
    by_method = {c.method: c for c in cells_of(input, paths)}
    (sx, fx), (sy, fy) = _ANALYSIS_NAME[cv_x], _ANALYSIS_NAME[cv_y]
    out = []
    for c in document["cells"]:
        cell = by_method[c["method"]]
        run = paths.tree_run("eftu_cells", cell.target, cell.method)
        if not (run / ENSEMBLE_FILE).is_file():
            log(f"{plane}: no terminal ensemble for {cell.target}/{cell.method}")
            continue
        ensemble = TerminalEnsemble(run)
        xy = np.column_stack([ensemble.column(sx) * fx, ensemble.column(sy) * fy])
        ok = valid_rows(paths, cell.target, cell.method)
        if ok is not None:
            bad = np.ones(len(xy), dtype=bool)  # rows beyond the scanned ones are not trusted
            n = min(len(ok), len(xy))
            bad[:n] = ~ok[:n]
            xy[bad] = np.nan
        out.append(EnsembleCell(method=cell.method, ensemble=ensemble, xy=xy, last_round=cell.analysed_round,
                                run=f"{paths.eftu_cells}/{cell.target}/{cell.method}"))
    return out


def pick_structures(plane: str, document: dict[str, Any], cells: Sequence[EnsembleCell],
                    settings: RepresentativeSettings = RepresentativeSettings()) -> list[PickedMark]:
    """The representative structure of every mark of a plane, from the given cells."""
    focus, core = atoms_of(plane)
    return pick_mark_structures(document, cells, focus, core, settings, protein_chains=(PROTEIN_CHAIN,))


def mark_entry(picked: PickedMark, cells: Sequence[EnsembleCell], structure: str | None = None) -> dict[str, Any]:
    """The entry of a picked mark in the document of structures, with the stored collective variables of its
    row under their names of the analysis and in angstrom."""
    out = picked.to_dict(cells, structure)
    if "ident" in out:
        out["ident"]["cv"] = {STORED_CVS[n][0]: v * STORED_CVS[n][1] for n, v in out["ident"]["cv"].items() if n in STORED_CVS}
    return out


def pick(plane: str, paths: PaperPaths, settings: RepresentativeSettings = RepresentativeSettings(), *,
         write: bool = True, log: Callable[[str], None] = _log) -> tuple[dict[str, Any], list[PickedMark], list[EnsembleCell]]:
    """Choose and write the representative structures of one plane, then its route."""
    pp = plane_paths(paths)
    document = json.loads(pp.document(plane).read_text(encoding="utf-8"))
    cells = ensemble_cells(plane, document, paths, log)
    picked = pick_structures(plane, document, cells, settings) if cells else []
    res: dict[str, Any] = {"target": plane, "reading": "pooled", "r_pick_bins": settings.r_pick, "marks": []}
    for p in picked:
        key = p.mark["key"]
        if p.cell is None:
            res["marks"].append(mark_entry(p, cells))
            continue
        e = cells[p.cell].ensemble
        if not np.isfinite(e.coords([p.row])).all():
            raise ValueError(f"{plane} {key}: the chosen row {p.row} of {cells[p.cell].method} holds an incomplete "
                             "structure; run the stage 'valid' and pick again")
        out = pp.structure(plane, key)
        if write:
            e.write_structure(p.row, out)
        res["marks"].append(mark_entry(p, cells, paths.relative_to_analysis(out)))
        log(f"{plane} {key}: {cells[p.cell].method} draw (round {e.round[p.row]}, walker {e.walker[p.row]}), {p.n} draws "
            f"within {settings.r_pick} bins, median RMSD to the medoid {p.medoid_rmsd_median:.2f} A"
            + (f"; the conformation of {p.same_as}" if p.same_as else ""))
    if write:
        _write_json(pp.structures_document(plane), res)
        route(plane, paths, log=log)
    return res, picked, list(cells)


def route_of(document: dict[str, Any], structures: dict[str, Any] | None, surface: PooledSurface | None,
             settings: RouteSettings = ROUTE) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """The route of a plane from its document, its document of structures and its surface: the route to show
    and, where that was thinned, the full one."""
    same = [m["key"] for m in (structures or {}).get("marks", []) if m.get("same_as")]
    size = (surface.xe[1] - surface.xe[0], surface.ye[1] - surface.ye[0]) if surface is not None else None
    return thin_route(continuous_route(walk_states(document, same, settings), document, size, settings), settings)


def route(plane: str, paths: PaperPaths, settings: RouteSettings = ROUTE, *, write: bool = True,
          log: Callable[[str], None] = _log) -> dict[str, Any]:
    """The route of one plane from its stored documents."""
    pp = plane_paths(paths)
    document = json.loads(pp.document(plane).read_text(encoding="utf-8"))
    sp = pp.structures_document(plane)
    structures = json.loads(sp.read_text(encoding="utf-8")) if sp.is_file() else None
    surface = None
    if pp.surface(plane).is_file():
        with np.load(pp.surface(plane)) as z:
            surface = PooledSurface.from_arrays({k: z[k] for k in z.files})
    shown, full = route_of(document, structures, surface, settings)
    head = {"target": plane, "reading": "pooled"}
    if write:
        _write_json(paths.eftu_plane_dir / f"{plane}_route.json", {**head, **shown})
        if full is not None:
            _write_json(paths.eftu_plane_dir / f"{plane}_route_full.json", {**head, **full})
    log(f"{plane} route: {' -> '.join(shown['order'])}")
    return {**head, **shown}


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["cache", "analyze", "valid", "structures", "routes", "chances", "accuracy",
                                      "motions", "contacts", "members"])
    add_root_options(ap)
    ap.add_argument("--inputs", nargs="+", choices=list(INPUTS), help="Boltz inputs (default: all five)")
    ap.add_argument("--planes", nargs="+", help="short plane names such as swing, switch, couple (default: all)")
    ap.add_argument("--methods", nargs="+", help="cache, valid: methods (default: all five)")
    ap.add_argument("--overwrite", action="store_true", help="cache: replace existing cell files")
    ap.add_argument("--nucleotide-rows", choices=["dumped", "ensemble"], default="dumped",
                    help="accuracy: the structures the pose of the nucleotide is taken over; 'ensemble' (every row of "
                         "the terminal ensemble) is what the bars of the paper show")
    a = ap.parse_args(argv)
    paths = PaperPaths.from_options(a)
    planes = plane_names(a.inputs, a.planes)
    if a.stage == "cache":
        cache(paths, a.inputs, a.methods, overwrite=a.overwrite)
    elif a.stage == "analyze":
        for p in planes:
            analyze_plane(p, paths)
    elif a.stage == "valid":
        for c in eftu_cells(paths.reproduce):
            if (not a.inputs or c.input in a.inputs) and (not a.methods or c.method in a.methods):
                ok = valid_rows(paths, c.target, c.method, compute=True)
                _log(f"{c.target}/{c.method}: {int((~ok).sum())} of {len(ok)} rows are incomplete")
    elif a.stage == "structures":
        for p in planes:
            pick(p, paths)
    elif a.stage == "routes":
        for p in planes:
            route(p, paths)
    else:
        from tps_cofolding_paper.eftu import numbers

        extra = {"nucleotide_rows": a.nucleotide_rows} if a.stage == "accuracy" else {}
        getattr(numbers, a.stage)(paths, inputs=a.inputs, **extra)


if __name__ == "__main__":
    main()
