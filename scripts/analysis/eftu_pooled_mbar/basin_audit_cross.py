"""Second stage of ``basin_audit``: are the well-sampled minima the catalogues missed distinct states, and does less
smoothing reveal more?

1. Cross-plane identity. The samples within 1.5 bins of a missed minimum are looked up on every other plane: which
   catalogued state's core (its watershed region within 1.5 units of its minimum) holds most of their weight. Missed
   minima sharing most of their weight are clustered into one physical candidate.
2. Recomputation check and sigma test. Each plane's histogram is rebuilt from the pooled samples; at sigma = 2 bins it must
   reproduce the stored surface. At sigma = 1 a minimum with persistence >= 1, Kish ESS >= 50 in its 5x5 neighbourhood and
   a matching hollow (persistence >= 0.5 within 3 bins) in both odd and even round blocks, with no sigma = 2 minimum
   within 4 bins, counts as hidden by the smoothing.

Writes ``<out>/cross_<cond>.json``. Reads only.

    python -m scripts.analysis.eftu_pooled_mbar.basin_audit_cross --cond gdp
"""
from __future__ import annotations

import argparse
import json

import numpy as np
from scipy.ndimage import gaussian_filter, uniform_filter

from scripts.analysis.eftu_pooled_mbar.amber_frames import artefact_plane
from scripts.analysis.eftu_pooled_mbar.basin_audit import merge_tree
from scripts.analysis.eftu_pooled_mbar.cells import OUT
from scripts.analysis.eftu_pooled_mbar.run_pairs import pooled_cell

CORE_UNITS = 1.5
MIN_ESS = 50.0


def lnp_surface(ix, iy, w, nb, area, sigma):
    h = np.zeros((nb, nb))
    np.add.at(h, (ix, iy), w)
    hs = gaussian_filter(h, sigma, mode="constant")
    with np.errstate(divide="ignore"):
        F = np.where(hs > 0, -np.log(hs / area), np.nan)
    return F - np.nanmin(F), h


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cond", required=True)
    ap.add_argument("--root", default="pairs_v6")
    ap.add_argument("--out", default="basin_audit")
    a = ap.parse_args()
    cell = pooled_cell(a.cond)
    w = cell["weights_norm"]
    block = cell["block_id"]
    minima = [json.loads(line) for line in (OUT / a.out / "minima.jsonl").read_text().splitlines()]
    minima = [r for r in minima if r["cond"] == a.cond]

    planes, skipped = {}, []
    for f in sorted((OUT / a.root / a.cond).glob("*/pair_summary.json")):
        s = json.loads(f.read_text())
        cx, cy = s["cv_x"]["cv_id"], s["cv_y"]["cv_id"]
        if artefact_plane(cx, cy):
            continue
        if cx not in cell or cy not in cell:
            skipped.append(f.parent.name)
            continue
        z = np.load(f.parent / "surface_and_catalogs.npz")
        u = np.load(f.parent / "uncertainty_components.npz")
        xe, ye = z["xe"], z["ye"]
        x, y = cell[cx], cell[cy]
        inside = np.isfinite(x) & np.isfinite(y) & (x >= xe[0]) & (x < xe[-1]) & (y >= ye[0]) & (y < ye[-1])
        ix = np.clip(np.searchsorted(xe, x, side="right") - 1, 0, len(xe) - 2)
        iy = np.clip(np.searchsorted(ye, y, side="right") - 1, 0, len(ye) - 2)
        F = np.asarray(u["F_unmasked"], dtype=np.float64)
        lab = np.asarray(z["watershed_labels"])
        states = s["basins"]["states"]
        core = np.zeros(F.shape, dtype=np.int16)
        for st in states:
            core[(lab == st["id"]) & np.isfinite(F) & (F <= st["F"] + float(np.nanmin(F)) + CORE_UNITS)] = st["id"]
        sample_core = np.where(inside, core[ix, iy], 0).astype(np.int16)
        planes[f.parent.name] = dict(cx=cx, cy=cy, xe=xe, ye=ye, ix=ix, iy=iy, inside=inside, F=F, states=states,
                                     core=sample_core, s=s)

    # recomputation check and the sigma = 1 search
    checks, hidden = [], []
    for name, p in planes.items():
        nb = len(p["xe"]) - 1
        area = (p["xe"][1] - p["xe"][0]) * (p["ye"][1] - p["ye"][0])
        sel = p["inside"]
        ix, iy, ws = p["ix"][sel], p["iy"][sel], w[sel]
        F2, _ = lnp_surface(ix, iy, ws, nb, area, 2.0)
        stored = p["F"] - np.nanmin(p["F"])
        both = np.isfinite(F2) & np.isfinite(stored) & (stored <= 16)
        checks.append(float(np.max(np.abs(F2[both] - stored[both]))) if both.any() else None)
        F1, h = lnp_surface(ix, iy, ws, nb, area, 1.0)
        tree1 = merge_tree(F1)
        tree2 = merge_tree(F2)
        h2 = np.zeros((nb, nb))
        np.add.at(h2, (ix, iy), ws ** 2)
        s1, s2 = uniform_filter(h, 5, mode="constant") * 25, uniform_filter(h2, 5, mode="constant") * 25
        with np.errstate(divide="ignore", invalid="ignore"):
            ess5 = np.where(s2 > 0, s1 ** 2 / s2, 0.0)
        cand = [m for m in tree1 if m["persistence"] >= 1.0 and ess5[tuple(m["bin"])] >= MIN_ESS
                and not any(np.hypot(m["bin"][0] - n["bin"][0], m["bin"][1] - n["bin"][1]) <= 4 for n in tree2)]
        if not cand:
            continue
        odd = (block[sel] % 2) == 1
        halves = [merge_tree(lnp_surface(ix[k], iy[k], ws[k], nb, area, 1.0)[0]) for k in (odd, ~odd)]
        for m in cand:
            if all(any(n["persistence"] >= 0.5 and np.hypot(m["bin"][0] - n["bin"][0], m["bin"][1] - n["bin"][1]) <= 3
                       for n in tr) for tr in halves):
                i, j = m["bin"]
                hidden.append(dict(pair=name, bin=m["bin"], F=m["F"], persistence=m["persistence"], ess5=float(ess5[i, j]),
                                   xy=[float(p["xe"][i] + 0.5 * (p["xe"][1] - p["xe"][0])), float(p["ye"][j] + 0.5 * (p["ye"][1] - p["ye"][0]))]))

    # cross-plane identity of the well-sampled missed minima
    missed = [r for r in minima if not r["artefact"] and r["cls"] not in ("state", "unresolved") and r["ess"] >= MIN_ESS
              and r["persistence"] >= max(0.5, 3 * (r["stat_err"] or 0)) and r["pair"] in planes]
    w_tot = w.sum()
    sets = []
    for r in missed:
        p = planes[r["pair"]]
        d = np.hypot(p["ix"] - r["bin"][0], p["iy"] - r["bin"][1])
        A = np.flatnonzero(p["inside"] & (d <= 1.5))
        wa = w[A]
        best, best_nonglobal = None, None
        for name, q in planes.items():
            if name == r["pair"]:
                continue
            vals = q["core"][A]
            for st in q["states"]:
                frac = float(wa[vals == st["id"]].sum() / max(wa.sum(), 1e-300))
                rec = dict(pair=name, state=st["label"], xy=st["xy"], F=st["F"], frac=round(frac, 3))
                if best is None or frac > best["frac"]:
                    best = rec
                if st["F"] > 1e-6 and (best_nonglobal is None or frac > best_nonglobal["frac"]):
                    best_nonglobal = rec
        sets.append(dict(r=r, A=A, wa=wa.sum(), best=best, best_nonglobal=best_nonglobal))
    # cluster: weighted overlap >= 0.3 of the smaller set joins two missed minima
    order = sorted(range(len(sets)), key=lambda k: -sets[k]["r"]["ess"])
    clusters = []
    for k in order:
        placed = False
        for c in clusters:
            common = np.intersect1d(sets[k]["A"], c["A"], assume_unique=True)
            if w[common].sum() >= 0.3 * min(sets[k]["wa"], w[c["A"]].sum()):
                c["members"].append(k)
                placed = True
                break
        if not placed:
            clusters.append(dict(A=sets[k]["A"], members=[k]))
    out = []
    for c in clusters:
        rep = sets[c["members"][0]]
        r = rep["r"]
        out.append(dict(
            representative=dict(pair=r["pair"], xy=r["xy"], F=r["F"], persistence=r["persistence"], ess=r["ess"], why=r["why"], in_sup=r["in_sup"]),
            n_planes=len(c["members"]), planes=[sets[k]["r"]["pair"] for k in c["members"]],
            best_state=rep["best"], best_nonglobal_state=rep["best_nonglobal"],
            max_nonglobal_frac=max((sets[k]["best_nonglobal"] or {"frac": 0})["frac"] for k in c["members"]),
            mass_near_min=float(rep["wa"] / w_tot)))
    doc = dict(cond=a.cond, n_planes=len(planes), skipped_planes=skipped,
               recompute_max_abs_diff_F_le_16=dict(median=float(np.median([c for c in checks if c is not None])),
                                                  max=float(np.max([c for c in checks if c is not None]))),
               n_missed_well_sampled=len(missed), clusters=out, hidden_by_smoothing=hidden)
    (OUT / a.out / f"cross_{a.cond}.json").write_text(json.dumps(doc, indent=1))
    print(a.cond, "planes", len(planes), "skipped", len(skipped), "recompute", doc["recompute_max_abs_diff_F_le_16"],
          "missed", len(missed), "clusters", len(out), "hidden", len(hidden), flush=True)


if __name__ == "__main__":
    main()
