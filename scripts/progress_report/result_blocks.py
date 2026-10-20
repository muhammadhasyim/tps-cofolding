#!/usr/bin/env python
"""Data blocks of the progress page's results parts that come from analysis outputs, not from the run state.

``agnostic()``     Part 1, accuracy against convergence: the numbers of the paper's ``fig_agnostic``
                   (``paper_results.fig_agnostic``) in the form the page draws. Per method, coverage of the target's
                   support and free-energy error against compute in i.i.d.-round equivalents (median and interquartile
                   range over targets, drawn where every target has run that far); and every cell at one compute budget
                   against the i.i.d. cell of its own target (coverage gain, accuracy), with the Pareto front of the
                   medians.
``cn_transfer()``  Part 3, transferability of ConforNet: the numbers of ``fig_cn_accuracy`` per target, ordered by
                   sequence distance to PF0708: RMSD of the nearest basin to each reference state, the closest sample of
                   any cell, and the population of that basin.

Both read ``outputs/analysis`` and write nothing; ``build_progress_report`` puts the result into the page data.
"""
from __future__ import annotations

import datetime as dt
import json
import warnings
from pathlib import Path

import numpy as np

from scripts.progress_report import paper_results as pr
from scripts.progress_report.paper_figures import _pareto

TARGET_LABEL = {
    "chignolin": "Chignolin", "mek1": "MAP2K1–FZC", "1a9u": "p38α–SB203580", "kinase": "Src kinase", "cryptic": "EF-Tu",
    "p38_gg5": "p38α + 4-FPP", "p38_sb2_gg5": "p38α + SB203580 + 4-FPP", "p38_apo": "p38α, no ligand",
}
#: Compute grid of the curves: log-spaced, in i.i.d.-round equivalents.
GRID = np.geomspace(3, 6500, 80)
#: A curve is drawn where every target of the method has run that far (solid) and, beyond that, where at least this many
#: have (dotted, the set of targets behind it shrinking): the shortest cell would otherwise cap every curve.
MIN_PARTIAL = 5


def _num(v: float, digits: int = 4) -> float | None:
    return float(f"{v:.{digits}g}") if v is not None and np.isfinite(v) else None


def _day(path: Path) -> str:
    return dt.datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d")


def agnostic(agn_dir: Path | None = None, budget: float | None = None) -> dict:
    agn_dir = agn_dir or pr.AGN
    budget = budget or pr.AGN_BUDGET
    files = {t: agn_dir / f"{t}.json" for t in pr.AGN_TARGETS if (agn_dir / f"{t}.json").is_file()}
    docs = {t: json.loads(f.read_text()) for t, f in files.items()}
    if not docs:
        return {}
    newest = max(_day(f) for f in files.values())
    out: dict = {
        "budget": budget,
        "targets": [{"key": t, "label": TARGET_LABEL.get(t, t), "updated": _day(files[t]), "stale": _day(files[t]) < newest,
                     "missing": [m for m in pr.METHODS if m not in docs[t]["cells"]]} for t in docs],
        "curves": {}, "gain": {}, "front": [],
    }
    for key, log in (("coverage", False), ("err", True)):
        out["curves"][key] = {}
        for m in pr.METHODS:
            Y = np.array([pr._agn_at(d["cells"][m], key, GRID, log) for d in docs.values() if m in d["cells"]])
            if not len(Y):
                continue
            cnt = np.isfinite(Y).sum(0)
            ok = cnt >= min(MIN_PARTIAL, len(Y))
            if not ok.any():
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                q1, med, q3 = (np.nanpercentile(Y, q, axis=0) for q in (25, 50, 75))
            out["curves"][key][m] = {"n": int(len(Y)), "x": [_num(v) for v in GRID[ok]], "q1": [_num(v) for v in q1[ok]],
                                     "med": [_num(v) for v in med[ok]], "q3": [_num(v) for v in q3[ok]],
                                     "cnt": [int(c) for c in cnt[ok]], "full": [bool(c == len(Y)) for c in cnt[ok]]}
    at = np.array([budget])
    cells: dict[str, dict[str, tuple[float, float]]] = {}
    for m in pr.METHODS:
        for t, d in docs.items():
            c = d["cells"].get(m)
            if c is None:
                continue
            cov, err = pr._agn_at(c, "coverage", at)[0], pr._agn_at(c, "err", at, log=True)[0]
            if np.isfinite(cov) and np.isfinite(err):
                cells.setdefault(m, {})[t] = (float(cov), float(err))
    base = cells.get("iid", {})
    meds = [(0.0, 0.0, "iid")]
    out["gain"]["iid"] = {"n": len(base), "gain": 0.0, "acc": 1.0, "points": []}
    for m in pr.METHODS:
        if m == "iid" or m not in cells:
            continue
        rows = [(t, v[0] - base[t][0], float(np.log10(base[t][1] / v[1]))) for t, v in cells[m].items() if t in base]
        if not rows:
            continue
        g = np.array([r[1] for r in rows])
        la = np.array([r[2] for r in rows])
        mg, ma = float(np.median(g)), float(np.median(la))
        meds.append((mg, ma, m))
        out["gain"][m] = {
            "n": len(rows), "gain": _num(mg), "acc": _num(10 ** ma),
            "gq": [_num(v) for v in np.percentile(g, [10, 25, 75, 90])],
            "aq": [_num(10 ** v) for v in np.percentile(la, [10, 25, 75, 90])],
            "points": [[t, _num(x), _num(10 ** y)] for t, x, y in rows],
        }
    out["front"] = [a[2] for a in _pareto(meds)]
    return out


def cn_transfer(path: Path | None = None) -> dict:
    path = path or (pr.CNACC / "accuracy.json")
    if not path.is_file():
        return {}
    A = json.loads(path.read_text())
    rows = []
    for t, T in A["targets"].items():
        row = {"key": t, "identity": T["identity"], "d": _num(T["d"]), "templated": bool(T["templated"]),
               "refs": T["refs"]["pdb"], "separation_A": _num(10 * T["refs"]["separation"]), "states": {}}
        for s in (1, 2):
            b = T["best"][f"state{s}"]
            br = 10 * b["basin_rmsd"]
            row["states"][str(s)] = {
                "basin": b["basin"], "basin_A": _num(br), "structure_A": _num(10 * b["structure_rmsd"]),
                "closest_sample_A": _num(10 * min(c[f"min_rmsd{s}"] for c in T["cells"].values())),
                "pop": _num(T["basins"][b["basin"] - 1]["pop"]), "hit": bool(br <= 10 * A["tau_nm"]),
                "iid_f": _num(T["cells"]["iid"][f"f{s}"]) if "iid" in T["cells"] else None,
            }
        row["iid_round"] = T["cells"]["iid"]["round"] if "iid" in T["cells"] else None
        rows.append(row)
    rows.sort(key=lambda r: r["d"])
    return {"tau_A": 10 * A["tau_nm"], "updated": _day(path), "targets": rows}


if __name__ == "__main__":
    a, c = agnostic(), cn_transfer()
    print("agnostic: targets", [t["key"] for t in a.get("targets", [])], "front", a.get("front"))
    print("cn_transfer:", [(r["key"], r["d"]) for r in c.get("targets", [])])
