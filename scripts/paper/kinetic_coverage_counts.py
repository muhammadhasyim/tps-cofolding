"""Coverage counted in one, two and three CVs from the same samples (9 Nov 2026).

For every restored sample table (samples/<target>__<method>.csv: round and every dumped CV per sample) the number of
distinct cells visited up to round r is counted in each sub-space of three CVs: the two the bias acts on (b1, b2) and
one it does not (u). Every axis is cut at the same physical resolution, a cell side of H standard deviations of that
CV in the independent-generation cell, so counts in different dimensions are comparable. Only samples inside the
paper's two-CV support (pooled -ln p within 25 of its minimum, frontier_absolute cache) are counted.

Prediction of the height-diffusion picture: the exponent is set by the number of *biased* CVs in the counting space;
a CV the bias does not act on stays Boltzmann-distributed in each column, so it multiplies the count by a factor
m = n(b1,b2,u) / n(b1,b2) that hardly grows. If the walkers explored u like a flattened coordinate, m would grow
like a third dimension (about half the exponent of a biased axis pair).

    PYTHONPATH=. pixi run python scripts/paper/kinetic_coverage_counts.py

The sample tables are fetched first with scripts/paper/kinetic_coverage_fetch.py.
"""
import json
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd
from scripts.progress_report import frontier_absolute as fa

HERE = Path(__file__).resolve().parents[2] / "outputs/analysis/scaling_laws/kinetic_20261109"
SEL = json.loads(Path("outputs/analysis/basin_structures/selection.json").read_text())
UNBIASED = {"cryptic": ("rmsd_to_holo",), "mek1": ("ligand_contacts", "rmsd_to_bound", "lddt_pli_xtal"),
            "1a9u": ("ligand_pocket_dist", "rmsd_to_bound", "lddt_pli_xtal"), "chignolin": ("rg", "end_to_end")}
HS = (1.0, 0.5)
WIN = ((10, 70), (70, 700))
RR = np.unique(np.round(np.geomspace(1, 7000, 70)).astype(int))


def slope(x, y, lo, hi):
    x = np.asarray(x, float); y = np.asarray(y, float)
    s = (x >= lo) & (x <= hi) & np.isfinite(y) & (y > 0)
    return float(np.polyfit(np.log(x[s]), np.log(y[s]), 1)[0]) if s.sum() > 2 else float("nan")


def distinct_by_round(step, cols):
    """Distinct cells visited up to each round of RR; ``cols`` are integer cell indices per axis."""
    key = np.zeros(len(step), dtype=np.int64)
    for c in cols:
        key = key * 100003 + (c - c.min())
    order = np.lexsort((step, key))
    k, s = key[order], step[order]
    first = s[np.r_[True, k[1:] != k[:-1]]]
    return np.searchsorted(np.sort(first), RR, side="right")


def support_mask(t):
    G = fa.load_gathered(t); C = G["cells"]
    pooled = fa.pool({m: c["raw"] for m, c in C.items()}, {m: c["bin_ess"] for m, c in C.items()})
    with np.errstate(divide="ignore"):
        F = -np.log(pooled / pooled.max())
    return (pooled > 0) & (F <= 25)


def main():
    out = {"rounds": RR.tolist(), "windows": WIN, "cases": {}}
    for t, cv_u in [(t, c) for t, cs in UNBIASED.items() for c in cs]:
        files = {m: HERE / "samples" / f"{t}__{m}.csv" for m in ("iid", "opes_metad", "opes_explore")}
        files = {m: f for m, f in files.items() if f.is_file()}
        if "iid" not in files or len(files) < 2:
            continue
        T = SEL[t]; nf = fa.NF
        names = {"b1": T["cv_x"], "b2": T["cv_y"], "u": cv_u}
        sup = support_mask(t)
        data = {}
        for m, f in files.items():
            df = pd.read_csv(f, usecols=["mc_step", *names.values()])
            df = df[np.isfinite(df[list(names.values())]).all(1)]
            fx = np.floor((df[names["b1"]].to_numpy() - T["x"][0]) / (T["x"][1] - T["x"][0]) * nf).astype(int)
            fy = np.floor((df[names["b2"]].to_numpy() - T["y"][0]) / (T["y"][1] - T["y"][0]) * nf).astype(int)
            inside = (fx >= 0) & (fx < nf) & (fy >= 0) & (fy < nf)
            keep = np.zeros(len(df), dtype=bool)
            keep[inside] = sup[(fx[inside] * nf + fy[inside])]
            data[m] = df[keep]
        sd = {k: float(data["iid"][names[k]].std()) for k in names}
        corr = float(np.corrcoef(np.c_[data["iid"][names["b1"]], data["iid"][names["b2"]]].T, data["iid"][names["u"]])[2, :2].__abs__().max())
        key = f"{t}:{cv_u}"
        out["cases"][key] = {"cvs": names, "iid_sd": sd, "max_abs_corr_u_with_biased_iid": corr, "cells": {}}
        print(f"\n=== {t}: biased {names['b1']}, {names['b2']}; unbiased {cv_u} (|corr| with a biased CV in i.i.d.: {corr:.2f})")
        for m, d in data.items():
            step = d["mc_step"].to_numpy().astype(np.int64)
            res = {}
            for h in HS:
                cell = {k: np.floor(d[names[k]].to_numpy() / (h * sd[k])).astype(np.int64) for k in names}
                r = {}
                for dim in (1, 2, 3):
                    for space in combinations(("b1", "b2", "u"), dim):
                        n = distinct_by_round(step, [cell[k] for k in space])
                        r["+".join(space)] = {"n": n.tolist(), "exp": [slope(RR, n, *w) for w in WIN]}
                n2 = np.array(r["b1+b2"]["n"], float); n3 = np.array(r["b1+b2+u"]["n"], float)
                r["m=3D/2D"] = {"n": (n3 / np.maximum(n2, 1)).tolist(), "exp": [slope(RR, n3 / np.maximum(n2, 1), *w) for w in WIN]}
                r["samples_per_3D_cell"] = float(len(d) / n3[-1])
                res[f"h={h}"] = r
                e = lambda k: "/".join(f"{x:.2f}" for x in r[k]["exp"])
                print(f"  {m:13s} h={h:3.1f}  1-D b1 {e('b1')}  b2 {e('b2')}  u {e('u')} | 2-D b1+b2 {e('b1+b2')}  b1+u {e('b1+u')}  b2+u {e('b2+u')}"
                      f" | 3-D {e('b1+b2+u')} | m {e('m=3D/2D')}  (cells 2-D {int(n2[-1])}, 3-D {int(n3[-1])}, m_end {n3[-1]/n2[-1]:.1f}, samples/3-D cell {r['samples_per_3D_cell']:.0f})")
            out["cases"][key]["cells"][m] = res
    (HERE / "count_dimensions.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
