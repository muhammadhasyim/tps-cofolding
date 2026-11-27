"""The Runs N' Poses landscapes with every sample spread over one count of the pocket coverage.

The similarity score on the x axis of these landscapes contains a count of residues, so the score of one pose
takes discrete levels that a histogram resolves as separate minima (:mod:`tps_cofolding.analysis.spreading`).
Two stages, per complex:

``scores``  from the coordinates of the cell's terminal ensemble, the closest approach of every residue to the
            ligand, the pocket coverage recomputed (and checked against the stored column), the shape term of
            each sample's nearest training pose and the step of its score, ``shape / n`` for a pocket of ``n``
            residues. Writes ``<target>_scores.npz``: the stored score and ligand RMSD, the step, the weights,
            and the coverage with a smooth cutoff for comparison.
``spread``  the stored landscape of the complex with the effect of the spreading added and nothing else: the
            surface, the minima that stand out on it, the profile of every stored string with the same change
            added, and the final states where the spreading merges levels of one pose
            (:data:`~tps_cofolding_paper.runs_n_poses.tables.FINAL_STATES`). Writes ``<target>_spread.json``
            and ``<target>_spread_surface.npz``.

    python -m tps_cofolding_paper.runs_n_poses scores spread --runs RUNS --analysis ANALYSIS

Everything is written below ``<analysis>/runs_n_poses``; the training pockets are read from the fetched data
(``sucos_refs/<target>/boltz2.json``).
"""
from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from tps_cofolding.analysis import (
    SpreadingSettings,
    TerminalEnsemble,
    coverage_steps,
    npz_member,
    persistent_minima,
    residue_ligand_distances,
    spread_landscape,
)
from tps_cofolding.analysis.spreading import interpolate
from tps_cofolding.forcefields.structure import read_heavy_atoms
from tps_cofolding_paper.landscapes import paper_targets
from tps_cofolding_paper.landscapes.targets import PaperTarget
from tps_cofolding_paper.runs_n_poses.tables import COLUMNS, FINAL_STATES, TARGETS
from tps_cofolding_paper.settings import PaperPaths, add_root_options

__all__ = ["final_states", "main", "scores", "spread"]


def _log(msg: str) -> None:
    print(time.strftime("[%H:%M:%S] ") + msg, flush=True)


def covered_residues(target: PaperTarget, paths: PaperPaths, residues: np.ndarray) -> np.ndarray:
    """``(training poses, residues)``: which residues of the complex the pocket of each training pose covers."""
    bundle = json.loads(paths.sucos_ref(target.stored_name, "boltz2.json").read_text(encoding="utf-8"))
    return np.array([np.isin(residues, [int(q[1]) for q in r["covered_query_residues"]]) for r in bundle["references"]])


def residue_of_atoms(ensemble: TerminalEnsemble, n_columns: int) -> np.ndarray:
    """Per column of the coordinates: the residue number of a protein atom, 0 for the ligand, -1 for padding."""
    atoms, _x = read_heavy_atoms(ensemble.template)
    res = np.full(n_columns, -1, dtype=int)
    res[:len(atoms)] = [0 if a[1] == "LIG" else int(a[0]) for a in atoms]
    return res


def scores(target: PaperTarget, paths: PaperPaths, settings: SpreadingSettings = SpreadingSettings(), *,
           write: bool = True, log: Callable[[str], None] = _log) -> dict[str, np.ndarray]:
    """The per-sample table of one complex (see the module docstring)."""
    cell = target.cells[0]
    ensemble = TerminalEnsemble(paths.run_dir(cell.archived_run))
    coords = ensemble.all_coords()
    dmin, rid = residue_ligand_distances(coords, residue_of_atoms(ensemble, coords.shape[1]))
    col = {key: ensemble.column(name) for key, name in COLUMNS.items()}
    out = table(dmin, covered_residues(target, paths, rid), col, np.asarray(npz_member(ensemble.path, "weights.npy"), dtype=float),
                settings, log=lambda m: log(f"{target.stored_name}: {m}"))
    if write:
        paths.runs_n_poses_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(paths.runs_n_poses_dir / f"{target.stored_name}_scores.npz", **out)
    return out


def table(dmin: np.ndarray, covered: np.ndarray, col: dict[str, np.ndarray], weights: np.ndarray,
          settings: SpreadingSettings = SpreadingSettings(), *, log: Callable[[str], None] = _log) -> dict[str, np.ndarray]:
    """The per-sample table from the distances, the training pockets and the stored columns of a cell."""
    c = coverage_steps(dmin, covered, col["score"], col["reference"], settings)
    ok = np.isfinite(col["coverage"])
    agree = np.abs(c["q_hard_max"][ok] - col["coverage"][ok]) < 1e-6
    fin = np.isfinite(c["shape_ref"]) & np.isfinite(col["shape"])
    log(f"{len(dmin)} samples, {dmin.shape[1]} residues; the recomputed coverage equals the stored column for "
        f"{100 * agree.mean():.3f}% of {int(ok.sum())} samples; the shape term of the sample's reference is at most the "
        f"stored best shape for {100 * np.mean(c['shape_ref'][fin] <= col['shape'][fin] + 1e-6):.3f}%")
    out = {"x_hard": col["score"], "y": col["rmsd"], "shape_ref": c["shape_ref"], "q_hard": c["q_hard"], "n_hard": c["n_hard"],
           "step": c["step"]}
    for wd in settings.soft_widths:
        out[f"q_soft_{wd}"], out[f"x_soft_{wd}"] = c[f"q_soft_{wd}"], c[f"x_soft_{wd}"]
    out["w"] = weights
    return out


def final_states(name: str, document: dict[str, Any], F_at: Callable[[Sequence[float]], float],
                 changes: dict[tuple, tuple[float, float]]) -> list[dict[str, Any]]:
    """The states of a complex after the spreading: key, number, position and ``F``.

    Where :data:`FINAL_STATES` lists the complex, its states are those of the table and ``F`` is read off the
    new surface (zero for the first). Otherwise the states of the document keep their numbers, and the ``F`` of
    a state at the end of a string moves by the change of the profile there (``changes``), not below zero.
    """
    by_id = {s["id"]: s for s in document["states"]}
    final = FINAL_STATES.get(name)
    if final:
        out = []
        for key, number in final["states"].items():
            s = by_id[int(key[1:])]
            out.append({"key": key, "state": number, "xy": s["xy"], "F": 0.0 if number == "1" else F_at(s["xy"]),
                        "levels": [k for k, into in final["merged"].items() if into == key]})
        return out
    out = []
    for s in document["states"]:
        moved = [d for (a, b), (da, db) in changes.items() for sid, d in ((a, da), (b, db)) if sid == s["id"]]
        out.append({"key": f"S{s['id']}", "state": str(s["id"]), "xy": s["xy"],
                    "F": max(s["F"] + moved[0], 0.0) if moved else s["F"], "levels": []})
    return out


def spread(target: PaperTarget, paths: PaperPaths, settings: SpreadingSettings = SpreadingSettings(), *,
           table_: dict[str, np.ndarray] | None = None, write: bool = True, log: Callable[[str], None] = _log) -> dict[str, Any]:
    """The stored landscape of one complex with every sample spread over one count (see the module docstring).

    Returns the document that is written, with the arrays of the surface under ``"surface"``.
    """
    name = target.stored_name
    if table_ is None:
        with np.load(paths.runs_n_poses_dir / f"{name}_scores.npz") as z:
            table_ = {k: z[k] for k in z.files}
    w = table_["w"] / np.nansum(table_["w"])
    with np.load(paths.surface(name)) as z:
        xe, ye, F0 = z["xe"], z["ye"], z["F"]
    document = json.loads(paths.document(name).read_text(encoding="utf-8"))
    L = spread_landscape(F0, table_["x_hard"], table_["y"], w, table_["step"], xe, ye, settings)
    xc, yc = 0.5 * (xe[1:] + xe[:-1]), 0.5 * (ye[1:] + ye[:-1])

    def minima(F: np.ndarray) -> list[list[float]]:
        return [[float(xc[i]), float(yc[j]), f, p] for i, j, f, p in persistent_minima(F, settings)]

    keep_strings = FINAL_STATES.get(name, {}).get("strings", True)
    edges, changes = [], {}
    for e in document["edges"] if keep_strings else []:
        if not e.get("valid", True) or not e.get("string_xy"):
            continue
        F = np.array([np.nan if v is None else v for v in e["F"]], dtype=float)
        new = L.shifted_profile(np.array(e["string_xy"], dtype=float), F, xe, ye)
        ok = np.isfinite(new) & np.isfinite(F)
        edges.append({"from": e["from"], "to": e["to"], "string_xy": e["string_xy"],
                      "F": [None if not np.isfinite(v) else float(v) for v in new], "F_stored": e["F"],
                      "change_max": float(np.max(np.abs(new[ok] - F[ok])))})
        changes[(e["from"], e["to"])] = (float(new[0] - F[0]), float(new[-1] - F[-1]))
    states = final_states(name, document, lambda xy: float(interpolate(L.F, xe, ye, xy)[0]), changes)
    out = {"target": name, "cv_x": document["cv_x"], "cv_y": document["cv_y"], "minima": minima(L.F),
           "stored_minima": minima(F0), "states": states, "edges": edges,
           "profile_change_max": max((e["change_max"] for e in edges), default=None)}
    log(f"{name}: {len(out['minima'])} minima stand out on the new surface ({len(out['stored_minima'])} on the stored one); "
        f"states {[(s['state'], round(s['F'], 2)) for s in states]}; largest change of a string profile {out['profile_change_max']}")
    if write:
        paths.runs_n_poses_dir.mkdir(parents=True, exist_ok=True)
        np.savez(paths.runs_n_poses_dir / f"{name}_spread_surface.npz", xe=xe, ye=ye, F=L.F)
        (paths.runs_n_poses_dir / f"{name}_spread.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return {**out, "surface": {"xe": xe, "ye": ye, "F": L.F, "delta": L.delta, "plain": L.plain, "spread": L.spread}}


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stages", nargs="+", choices=["scores", "spread"])
    add_root_options(ap)
    ap.add_argument("--targets", nargs="+", default=list(TARGETS), help="complexes by their name in the index")
    a = ap.parse_args(argv)
    paths = PaperPaths.from_options(a)
    targets = paper_targets(paths.reproduce)
    for stage in a.stages:
        for t in a.targets:
            {"scores": scores, "spread": spread}[stage](targets[t], paths)


if __name__ == "__main__":
    main()
