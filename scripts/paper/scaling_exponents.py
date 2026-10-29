#!/usr/bin/env python
"""Local scaling exponents of the exploration and exploitation curves (Results, "Exploration vs. exploitation").

For every cell of ``frontier_absolute/{target}.json`` the exponents are least-squares slopes of ``ln C`` (coverage) and
``ln eps`` (landscape error) against ``ln x`` (compute in i.i.d.-round equivalents) over the cell's points with
``x >= X_MIN``, which leaves out the early regime where every method is still confined to the starting basin.
Medians and interquartile ranges over targets are reported per method, and the sensitivity of the medians to the
window (cutoffs of 30, 100 and 300, and the last decade of compute) is tabulated, since the OPES curves bend over as
their coverage saturates. For i.i.d. sampling the fit of ``ln C`` to ``ln ln x`` (the harmonic form of the coverage
law) is compared with the power law by R^2. Writes ``outputs/analysis/scaling_laws/exponents.json``.

    python -m scripts.paper.scaling_exponents
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
D = REPO / "outputs/analysis/frontier_absolute"
OUT = REPO / "outputs/analysis/scaling_laws"
TARGETS = ("chignolin", "mek1", "1a9u", "kinase", "cryptic", "p38_gg5", "p38_sb2_gg5", "p38_apo")
METHODS = ("iid", "opes_metad", "opes_explore", "composite_metad", "composite_explore")
NAME = {"iid": "i.i.d.", "opes_metad": "OPES MetaD", "opes_explore": "OPES Explore",
        "composite_metad": "Composite MetaD", "composite_explore": "Composite Explore"}
X_MIN = 30.0
#: targets whose shared exploitation domain holds only 12-20 bins (their error reaches the reference floor early)
TINY_DOMAIN = ("chignolin", "p38_gg5")
WINDOWS = (("x>=30", 30.0, None), ("x>=100", 100.0, None), ("x>=300", 300.0, None), ("last decade", None, None))


def arr(v) -> np.ndarray:
    return np.array([np.nan if a is None else a for a in v], dtype=float)


def slope(x: np.ndarray, y: np.ndarray, lo: float, hi: float = np.inf) -> tuple[float, float, int] | None:
    ok = np.isfinite(x) & np.isfinite(y) & (x >= lo) & (x <= hi) & (y > 0)
    if ok.sum() < 3:
        return None
    X, Y = np.log(x[ok]), np.log(y[ok])
    A = np.vstack([X, np.ones_like(X)]).T
    coef, resid, *_ = np.linalg.lstsq(A, Y, rcond=None)
    n = int(ok.sum())
    s2 = float(resid[0]) / (n - 2) if resid.size and n > 2 else 0.0
    se = float(np.sqrt(s2 / ((X - X.mean()) ** 2).sum()))
    return float(coef[0]), se, n


def quartiles(v: list[float]) -> dict:
    return {"median": float(np.median(v)), "q1": float(np.percentile(v, 25)), "q3": float(np.percentile(v, 75)),
            "n": len(v), "values": [float(a) for a in v]}


def main() -> None:
    data = {t: json.loads((D / f"{t}.json").read_text()) for t in TARGETS if (D / f"{t}.json").is_file()}
    res: dict = {"x_min": X_MIN, "cells": {}, "medians": {}, "window_sensitivity": {}}
    for t, d in data.items():
        res["cells"][t] = {}
        for m in METHODS:
            c = d["cells"].get(m)
            if not c:
                continue
            x, cov, err = arr(c["x"]), arr(c["coverage"]), arr(c["error"])
            ok = np.isfinite(x) & (x >= X_MIN) & (cov > 0)
            r2 = lambda X: float(np.corrcoef(X, np.log(cov[ok]))[0, 1] ** 2) if ok.sum() > 2 else float("nan")  # noqa: E731
            res["cells"][t][m] = {"cov_exp": slope(x, cov, X_MIN), "err_exp": slope(x, err, X_MIN),
                                  "r2_power": r2(np.log(x[ok])), "r2_loglog": r2(np.log(np.log(x[ok]))),
                                  "cov_end": float(cov[ok][-1]) if ok.any() else None,
                                  "x_end": float(x[ok][-1]) if ok.any() else None}
    for key, targets in (("cov_exp", TARGETS), ("err_exp", TARGETS),
                         ("err_exp_broad", tuple(t for t in TARGETS if t not in TINY_DOMAIN))):
        k = "err_exp" if key.startswith("err") else key
        res["medians"][key] = {m: quartiles([res["cells"][t][m][k][0] for t in targets
                                             if t in res["cells"] and m in res["cells"][t] and res["cells"][t][m][k]])
                               for m in METHODS}
    for key, which in (("coverage", TARGETS), ("error", tuple(t for t in TARGETS if t not in TINY_DOMAIN))):
        res["window_sensitivity"][key] = {}
        for lab, lo, hi in WINDOWS:
            row = {}
            for m in METHODS:
                v = []
                for t in which:
                    c = data.get(t, {}).get("cells", {}).get(m)
                    if not c:
                        continue
                    x, y = arr(c["x"]), arr(c[key])
                    xe = float(np.nanmax(x))
                    s = slope(x, y, lo if lo is not None else xe / 10, hi if hi is not None else xe)
                    if s:
                        v.append(s[0])
                row[m] = quartiles(v) if v else None
            res["window_sensitivity"][key][lab] = row
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "exponents.json").write_text(json.dumps(res, indent=1))
    for key in ("cov_exp", "err_exp", "err_exp_broad"):
        print(f"== {key} (median [IQR] over targets, x >= {X_MIN:g})")
        for m in METHODS:
            q = res["medians"][key][m]
            print(f"  {NAME[m]:18s} {q['median']:6.2f} [{q['q1']:.2f}, {q['q3']:.2f}]  n={q['n']}")
    for key in ("coverage", "error"):
        print(f"== window sensitivity of the median {key} exponent")
        for lab, row in res["window_sensitivity"][key].items():
            print(f"  {lab:12s}" + "".join(f"{NAME[m]:>18s} {row[m]['median']:5.2f}" for m in METHODS if row[m]))


if __name__ == "__main__":
    main()
