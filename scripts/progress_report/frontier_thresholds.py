#!/usr/bin/env python
"""Pareto frontier of coverage against free-energy error at a fixed compute, for three absolute support thresholds.

Reads ``outputs/analysis/convergence_agnostic/<target>.json`` (written by ``convergence_agnostic``): for every target
and method, the coverage of the support at each threshold (``coverage_T``) and the free-energy error (``err``, kBT),
both interpolated to the same compute ``x0`` (i.i.d.-round equivalents). The point of a method is the median over
targets. A method is on the front when no other method has at least its coverage and at most its error, and is better
in one of the two (the paper's dominance rule). Writes ``frontier_thresholds.json`` and ``frontier_thresholds.png``.

    pixi run python -m scripts.progress_report.frontier_thresholds [--x0 250]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[2]
OUT = _REPO / "outputs/analysis/convergence_agnostic"
THRESHOLDS = ("10.0", "15.0", "25.0")
METHODS = ("iid", "opes_metad", "opes_explore", "composite_metad", "composite_explore")


def at(cell: dict, key: str, x0: float) -> float | None:
    x = np.array([np.nan if v is None else v for v in cell["x"]], dtype=float)
    y = cell["coverage_T"][key] if key != "err" else cell["err"]
    y = np.array([np.nan if v is None else v for v in y], dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 2 or x0 < x[ok].min() or x0 > x[ok].max():
        return None
    return float(np.interp(x0, x[ok], y[ok]))


def dominated(p: tuple, q: tuple) -> bool:
    """q dominates p: at least p's coverage, at most p's error, better in one."""
    return q[0] >= p[0] and q[1] <= p[1] and (q[0] > p[0] or q[1] < p[1])


def front(points: dict) -> list:
    return [m for m, p in points.items() if not any(dominated(p, q) for k, q in points.items() if k != m)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--x0", type=float, default=250.0, help="compute in i.i.d.-round equivalents")
    args = ap.parse_args()
    docs = {p.stem: json.loads(p.read_text()) for p in sorted(OUT.glob("*.json")) if p.stem != "summary"}
    result = {"x0": args.x0, "thresholds": {}}
    for thr in THRESHOLDS:
        per = {}
        for m in METHODS:
            rows = []
            for t, d in docs.items():
                c = d["cells"].get(m)
                if c is None or "coverage_T" not in c:
                    continue
                cov, err = at(c, thr, args.x0), at(c, "err", args.x0)
                if cov is not None and err is not None:
                    rows.append((t, cov, err))
            if rows:
                per[m] = {"n": len(rows), "coverage": float(np.median([r[1] for r in rows])),
                          "error": float(np.median([r[2] for r in rows])),
                          "targets": {r[0]: [r[1], r[2]] for r in rows}}
        pts = {m: (v["coverage"], v["error"]) for m, v in per.items()}
        result["thresholds"][thr] = {"methods": per, "front": front(pts) if pts else [],
                                     "n_support": {t: d["n_support_T"][thr] for t, d in docs.items() if "n_support_T" in d}}
    (OUT / "frontier_thresholds.json").write_text(json.dumps(result, indent=1))
    for thr, r in result["thresholds"].items():
        print(f"threshold {thr} kBT (support bins per target: {r['n_support']})")
        for m, v in r["methods"].items():
            star = "*" if m in r["front"] else " "
            print(f"  {star} {m:17s} n={v['n']}  coverage {v['coverage']:.3f}  error {v['error']:.3f} kBT")
        print("  front:", r["front"])
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.6), sharey=True)
    for ax, thr in zip(axs, THRESHOLDS):
        r = result["thresholds"][thr]
        for m, v in r["methods"].items():
            on = m in r["front"]
            ax.scatter(v["coverage"], v["error"], s=46 if on else 26, zorder=3,
                       color="#1b5e8c" if on else "#9a9a9a", edgecolor="black", linewidth=0.5)
            ax.annotate(m, (v["coverage"], v["error"]), xytext=(4, 3), textcoords="offset points", fontsize=7)
        pts = sorted([(v["coverage"], v["error"]) for m, v in r["methods"].items() if m in r["front"]])
        if len(pts) > 1:
            ax.step([p[0] for p in pts], [p[1] for p in pts], where="post", color="#1b5e8c", linewidth=1)
        ax.set_title(f"support: bins within {float(thr):.0f} kBT of the minimum", fontsize=8)
        ax.set_xlabel(f"coverage of the support at {args.x0:.0f} i.i.d.-round equivalents", fontsize=7)
        ax.set_yscale("log")
        ax.grid(alpha=0.3, linewidth=0.5)
    axs[0].set_ylabel("free-energy error (kBT, median over targets)", fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "frontier_thresholds.png", dpi=170)
    print("wrote", OUT / "frontier_thresholds.png")


if __name__ == "__main__":
    main()
