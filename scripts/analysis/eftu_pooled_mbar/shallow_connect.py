"""Shallow states of the ``pairs_v6`` catalogues, connected to the strings and given conformations.

A shallow state is a true minimum of a resolved surface that the catalogue turned down only because it lies less than
the 1-unit merge floor below the level joining it to a deeper minimum: positive curvature on spline and finite differences,
enough effective samples, off the support edge, in the bootstrap's shape test, and with a merge-tree depth above three
bootstrap errors (``basin_audit``). The floor keeps its meaning: basin counts stay those of ``pairs_v6``, and shallow states are
listed apart. No minimum is added on noise, and no ``‡`` is added: a crest under the floor is not a confirmed saddle.

Connection, in order of depth of the minimum (deepest first, so later states can join earlier branches):

* ``on_string``: within 2 bins of an image of a catalogued primary string, so the string already passes through it;
* ``branch``: a new string, relaxed with the engine's code with both ends fixed, from the state along the lowest-barrier
  route to the nearest point of a catalogued string or earlier branch, or to a catalogued state if the plane has no string;
* ``none``: no route inside the resolved region (the state keeps its mark and conformation).

Each state gets a representative frame from the selector the catalogued states use. Writes
``<OUT>/shallow_states/<cond>/<pair>.json`` and ``summary.json``. Reads only; artefact planes are skipped.

    python -m scripts.analysis.eftu_pooled_mbar.shallow_connect --cond gdp
"""
from __future__ import annotations

import argparse
import json

import numpy as np
from scipy.ndimage import label

from scripts.analysis.eftu_allpairs_20261101.pair_engine import _fast_relax_string_in_support
from scripts.analysis.eftu_allpairs_20261101.structure_diagnostics import find_representative_frame_for_point
from scripts.analysis.eftu_multicv_20261101.surface_and_topology import (
    AnalysisConfig,
    PeriodicAwareField,
    classify_string_profile,
    minimax_to,
    to_cv,
    valley_path,
)
from scripts.analysis.eftu_pooled_mbar.amber_frames import artefact_plane
from scripts.analysis.eftu_pooled_mbar.cells import CONDS, OUT
from scripts.analysis.eftu_pooled_mbar.run_pairs import method_cells, pooled_cell

ON_STRING_BINS = 2.0


def is_shallow_state(r: dict) -> bool:
    """A ``basin_audit`` row turned down only by the merge floor, with a depth above the statistical noise."""
    return (r["cls"] == "rejected" and r["why_class"] == "depth" and r["in_sup"] and not r["open"]
            and r["persistence"] >= 3.0 * (r["stat_err"] or 0.0))


def string_through(u, strings: list[dict]) -> tuple[dict | None, int, float]:
    """The first catalogued string (in catalogue order, the order overview rows draw them) with an image within
    ``ON_STRING_BINS`` of ``u``, its nearest image and the distance in bins."""
    for edge in strings:
        phi = np.asarray(edge["string_u"], dtype=np.float64)
        d = np.hypot(phi[:, 0] - u[0], phi[:, 1] - u[1])
        j = int(np.argmin(d))
        if d[j] <= ON_STRING_BINS:
            return edge, j, float(d[j])
    return None, -1, float("inf")


def connect_plane(S: dict, F: np.ndarray, sup: np.ndarray, wells: list[dict], states: list[dict], strings: list[dict],
                  cfg: AnalysisConfig, first_id: int) -> tuple[list[dict], list[dict]]:
    """Connection of each well; returns the wells with ids and connection records, and the new branch edges."""
    fld = PeriodicAwareField(F, sup, cfg)
    known = list(strings)
    branches: list[dict] = []
    out: list[dict] = []
    for k, w in enumerate(sorted(wells, key=lambda r: r["F"])):
        sid = first_id + k
        rec = dict(w, id=sid, label=f"S{sid}", shallow=True)
        q = (int(w["bin"][0]), int(w["bin"][1]))
        edge, image, dist = string_through(w["u"], strings)
        if edge is not None:
            rec["connection"] = dict(type="on_string", path_id=edge["path_id"], image=image, distance_bins=round(dist, 2))
            out.append(rec)
            continue
        # targets: every image of a string or earlier branch; the states when the plane has no string
        targets: dict[tuple[int, int], tuple] = {}
        for e in known:
            for j, p in enumerate(e["string_u"]):
                targets.setdefault((int(round(p[0])), int(round(p[1]))), ("string", e["path_id"], j, tuple(p)))
        for st in states:
            targets[(int(st["bin"][0]), int(st["bin"][1]))] = ("state", st["id"], -1, tuple(st["u"]))
        targets = {t: v for t, v in targets.items() if sup[t] and np.hypot(t[0] - q[0], t[1] - q[1]) > ON_STRING_BINS}
        level = minimax_to(F, sup, q, set(targets), cfg) if targets else float("inf")
        if not np.isfinite(level):
            rec["connection"] = dict(type="none", why="no route inside the resolved region")
            out.append(rec)
            continue
        lab, _ = label(sup & np.isfinite(F) & (F <= level + 1e-9), structure=np.ones((3, 3)))
        reachable = [t for t in targets if lab[t] == lab[q] and lab[q] > 0]
        goal = min(reachable, key=lambda t: np.hypot(t[0] - q[0], t[1] - q[1]))
        kind, ref, image, u_end = targets[goal]
        grid = valley_path(F, sup, q, goal, level, cfg)
        if grid is None:
            rec["connection"] = dict(type="none", why="valley path search did not converge")
            out.append(rec)
            continue
        phi, fv, iters, conv = _fast_relax_string_in_support(fld, grid, (w["u"], list(u_end)), sup, cfg)
        cls = classify_string_profile(S, fld, phi, fv, [], cfg)
        ii = np.clip(np.round(phi[:, 0]).astype(int), 0, F.shape[0] - 1)
        jj = np.clip(np.round(phi[:, 1]).astype(int), 0, F.shape[1] - 1)
        crest = float(np.nanmax(fv))
        branch = {
            "rank": 1,
            "path_id": f"S{sid}_branch",
            "path_type": "shallow_state_branch",
            "shallow_branch": True,
            "from": int(ref) if kind == "state" else -sid,
            "to": sid,
            "valid": True,
            "strictly_within_support": bool(sup[ii, jj].all()),
            "minimax_bottleneck_level": float(level),
            "max_F": crest,
            "string_iterations": int(iters),
            "string_converged": bool(conv),
            "n_string_images": len(phi),
            "string_u": phi[::-1].tolist(),  # join -> state, so a route walks out to the state
            "string_xy": [to_cv(S, p) for p in phi[::-1]],
            "F": fv[::-1].tolist(),
            "s": (cls["s"][-1] - np.asarray(cls["s"])[::-1]).tolist() if "s" in cls else None,
            "length_bins": cls.get("length_bins"),
            "transition_states": [],  # the crest of a branch is under the floor: never a confirmed saddle here
            "rejected_maxima": cls.get("transition_states", []) + cls.get("rejected_maxima", []),
            "intermediates": [],
            "plateaus": [],
        }
        branches.append(branch)
        known.append(branch)
        rec["connection"] = dict(type="branch", path_id=branch["path_id"], join=kind,
                                 join_ref=ref, join_image=image, barrier_from_state=round(crest - float(fv[0]), 3),
                                 level_above_state=round(float(level) - float(F[q]), 3),
                                 converged=bool(conv), within_support=branch["strictly_within_support"])
        out.append(rec)
    return out, branches


def run_condition(c: str, root: str, audit: str, out_name: str) -> dict:
    cell = pooled_cell(c)
    by_method = method_cells(cell, c)
    rows = [json.loads(line) for line in (OUT / audit / "minima.jsonl").read_text().splitlines()]
    rows = [r for r in rows if r["cond"] == c and is_shallow_state(r)]
    out_dir = OUT / out_name / c
    out_dir.mkdir(parents=True, exist_ok=True)
    counts = dict(planes=0, planes_with_shallow=0, shallow_states=0, on_string=0, branch=0, none=0)
    cfg = AnalysisConfig()
    for f in sorted((OUT / root / c).glob("*/pair_summary.json")):
        s = json.loads(f.read_text())
        cx, cy = s["cv_x"]["cv_id"], s["cv_y"]["cv_id"]
        if artefact_plane(cx, cy):
            continue
        counts["planes"] += 1
        mine = [r for r in rows if r["pair"] == f.parent.name]
        if not mine:
            (out_dir / f"{f.parent.name}.json").write_text(json.dumps({"states": [], "branches": []}))
            continue
        z = np.load(f.parent / "surface_and_catalogs.npz")
        S = {k: z[k] for k in z.files}
        sup = np.asarray(z["sup"], dtype=bool)
        F = np.where(sup, np.asarray(z["F"], dtype=np.float64), np.nan)
        rejected = s["basins"]["rejected_minima"]
        wells = []
        for r in mine:
            match = min(rejected, key=lambda x: np.hypot(x["bin"][0] - r["bin"][0], x["bin"][1] - r["bin"][1]))
            wells.append(dict(bin=match["bin"], u=match["u"], xy=match["xy"], F=match["F"], err=match["err"],
                              eig=match["eig"], eig_fd=match["eig_fd"], ess_bin=match["ess_bin"], depth=r["persistence"],
                              stat_err=r["stat_err"], population_basin=None))
        states = s["basins"]["states"]
        strings = [b["primary_path"] for b in s["pathways"]["basin_pairs"] if b.get("connected") and b.get("primary_path")]
        first = max(st["id"] for st in states) + 1
        done, branches = connect_plane(S, F, sup, wells, states, strings, cfg, first)
        comp = {st["id"]: st["component"] for st in states}
        for w in done:
            w["component"] = comp.get(w["connection"].get("join_ref"), states[0]["component"])
            w["representative_frame"] = find_representative_frame_for_point(c, by_method, cx, cy, w["xy"], z["xe"], z["ye"])
            w["representative_frame_id"] = w["representative_frame"]["frame_id"]
            counts[w["connection"]["type"]] += 1
        (out_dir / f"{f.parent.name}.json").write_text(json.dumps({"states": done, "branches": branches}, indent=1))
        counts["planes_with_shallow"] += 1
        counts["shallow_states"] += len(done)
    return counts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cond", nargs="*", default=list(CONDS))
    ap.add_argument("--root", default="pairs_v6")
    ap.add_argument("--audit", default="basin_audit")
    ap.add_argument("--out", default="shallow_states")
    a = ap.parse_args()
    for c in a.cond:
        counts = run_condition(c, a.root, a.audit, a.out)
        (OUT / a.out / f"summary_{c}.json").write_text(json.dumps(counts, indent=1))
        print(c, counts, flush=True)


if __name__ == "__main__":
    main()
