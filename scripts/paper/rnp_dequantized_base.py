#!/usr/bin/env python
"""Figure 14's landscape data with the score spread over one count of coverage (22 Nov 2026).

The user, after ``rnp_soft_coverage.py`` showed that 8A3A's states 1 and 2 are one pose at two levels of a quantized
score: "Yes, rebuild it". This writes a copy of the figure's frozen inputs (``rnp_base``) whose landscapes carry the
effect of that spreading and nothing else:

* surface: the stored surface plus the difference between the spread and the plain surface, both recomputed here from
  the cell's reweighted ensemble on the stored grid with the stored smoothing (the plain one reproduces the stored
  surface to a median of 0.02 to 0.11), so the stored support is kept;
* strings: the stored strings of 8CJG and 8C3U, which the adiabatic mapping followed, with the same difference added to
  their profiles; their saddles and plateaus are checked below;
* 8A3A: states 1 and 2 (and key S3, already merged with S2) become state 1, the 26 degree pose (key S4) becomes state
  2, and the string between the two levels is dropped.

A persistence count on each new surface (minima at least 1 below the level at which they join a deeper one) is printed
as the check that no other state appears or disappears.

    PYTHONPATH=src:. nice -n 10 .pixi/envs/default/bin/python -P scripts/paper/rnp_dequantized_base.py
"""
from __future__ import annotations

import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("rsc", HERE / "rnp_soft_coverage.py")
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)
NEW = M.OUT / "rnp_base"


def persistent_minima(F: np.ndarray, floor: float = 1.0, below: float = 16.0) -> list[tuple[int, int, float, float]]:
    """(i, j, F, persistence) of the minima of a grid that stand at least ``floor`` below the level at which their basin
    joins a deeper one (8-neighbour merge tree over the finite bins)."""
    idx = [(F[i, j], i, j) for i in range(F.shape[0]) for j in range(F.shape[1]) if np.isfinite(F[i, j])]
    idx.sort()
    parent, low, out = {}, {}, []

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for f, i, j in idx:
        parent[(i, j)] = (i, j)
        low[(i, j)] = (f, i, j)
        roots = {find((i + di, j + dj)) for di in (-1, 0, 1) for dj in (-1, 0, 1)
                 if (di or dj) and (i + di, j + dj) in parent and (i + di, j + dj) != (i, j)}
        roots.discard((i, j))
        if not roots:
            continue
        keep = min(roots, key=lambda r: low[r])
        for r in roots - {keep}:
            m = low[r]
            if f - m[0] >= floor and m[0] <= below:
                out.append((m[1], m[2], float(m[0]), float(f - m[0])))
            parent[r] = keep
        parent[(i, j)] = keep
    root = find(next(iter(parent)))
    out.append((low[root][1], low[root][2], float(low[root][0]), float("inf")))
    return sorted(out, key=lambda q: q[2])


def main() -> None:
    if NEW.exists():
        shutil.rmtree(NEW)
    NEW.mkdir(parents=True)
    for name in ("structures", "insets", "energetics", "measurements.json", "geometry.json", "energetics_availability.json", "flow_arrows.json"):
        if (M.BASE / name).exists():
            (NEW / name).symlink_to(M.BASE / name)
    (NEW / "landscapes").mkdir()
    report = {}
    for t in M.TARGETS:
        S = dict(np.load(M.OUT / f"{t}_scores.npz"))
        w = S["w"] / np.nansum(S["w"])
        L = dict(np.load(M.BASE / "landscapes" / f"{t}.npz"))
        d = json.loads((M.BASE / "landscapes" / f"{t}.json").read_text())
        xe, ye, F0 = L["xe"], L["ye"], L["F"]
        plain = M.surface(S["x_hard"], S["y"], w, xe, ye)
        box = M.surface_step(S["x_hard"], S["y"], w, S["step"], xe, ye, frac=1.0, kernel="box")
        both = np.isfinite(plain) & np.isfinite(box)
        # zero both at the plain surface's minimum, so that the difference is the change of the spread alone
        delta = np.where(both, box - plain, 0.0)
        F1 = F0 + delta
        F1 = F1 - np.nanmin(F1)
        F1 = np.minimum(F1, np.nanmax(F0))  # the stored ceiling: thin bins at the edge of the support keep their colour scale
        xc, yc = 0.5 * (xe[1:] + xe[:-1]), 0.5 * (ye[1:] + ye[:-1])

        def at(xy, G):
            fi = (np.atleast_2d(xy)[:, 0] - xc[0]) / (xc[1] - xc[0])
            fj = (np.atleast_2d(xy)[:, 1] - yc[0]) / (yc[1] - yc[0])
            return map_coordinates(np.where(np.isfinite(G), G, np.nanmax(G)), [fi, fj], order=3, mode="nearest")

        mins = persistent_minima(F1)
        print(f"== {t}: minima of the new surface with persistence >= 1 (F <= 16):")
        for i, j, f, p in mins:
            print(f"     SuCOS {xc[i]:.3f}, RMSD {yc[j]:.2f}: F {f:.2f}, persistence {p:.2f}")
        old = persistent_minima(F0)
        print(f"   (stored surface: {len(old)} such minima: " + ", ".join(f"({xc[i]:.3f}, {yc[j]:.2f}; F {f:.1f})" for i, j, f, _p in old) + ")")
        shift = float(np.nanmin(F0 + delta))
        p = d["path"]
        rec = {"minima": [[float(xc[i]), float(yc[j]), f, p_] for i, j, f, p_ in mins]}
        if t == "rnp_8a3a_kyr":
            f4 = float(at(d["marks"]["S4"]["xy"], F1)[0])
            d["route"] = {**d["route"], "order": ["S1", "S4"], "steps": [], "prev": {}}
            d["path"] = {"xy": [], "F": [], "s": [], "at": {}, "plateaus": []}
            d["labels"] = {"S1": ["state", "1", "$0.0$, 100$\\%$"], "S4": ["state", "2", f"${f4:.1f}$, $8.8\\times10^{{-7}}$"]}
            for k in ("S2", "S3"):
                d["marks"].pop(k, None)
            rec["state2_F"] = f4
            print(f"   8A3A: one state at the crystal pose; the 26 degree pose (key S4) is state 2 at F {f4:.1f} (stored label 14.9)")
        else:
            xy = np.array(p["xy"], dtype=float)
            Fp = np.array([np.nan if v is None else v for v in p["F"]], dtype=float)
            ok = np.isfinite(xy).all(1) & np.isfinite(Fp)
            newF = Fp.copy()
            newF[ok] = Fp[ok] + at(xy[ok], np.where(both, delta, 0.0)) - shift
            s = np.array(p["s"], dtype=float)
            print(f"   string profile: largest change {np.nanmax(np.abs(newF[ok] - Fp[ok])):.2f}")
            for k, sk in p["at"].items():
                j = int(np.nanargmin(np.abs(s - sk)))
                print(f"     {k}: F {Fp[j]:.2f} -> {newF[j]:.2f}")
                if k in d["labels"] and k.startswith("S"):  # the heading's value moves by the change of the spread alone
                    kind, num, val = d["labels"][k]
                    head, tail = val.split(",", 1)
                    was = float(head.strip("$ "))
                    d["labels"][k] = [kind, num, f"${max(was + newF[j] - Fp[j], 0.0):.1f}$," + tail]
                    print(f"        heading {val}  ->  {d['labels'][k][2]}")
                if k.startswith("T"):  # still the highest point between its two states?
                    keys = list(p["at"])
                    a_, b_ = p["at"][keys[keys.index(k) - 1]], p["at"][keys[keys.index(k) + 1]]
                    seg = (s >= a_) & (s <= b_) & np.isfinite(newF)
                    top = s[seg][np.argmax(newF[seg])]
                    print(f"        highest point of its stretch at s = {top:.2f} (mark at {sk:.2f}); rise {np.max(newF[seg]) - newF[seg][0]:.2f}, drop {np.max(newF[seg]) - newF[seg][-1]:.2f}")
            for p0, p1, _h in p["plateaus"]:
                seg = (s >= p0) & (s <= p1) & np.isfinite(newF)
                print(f"     plateau {p0:.1f}-{p1:.1f}: F spans {np.ptp(newF[seg]):.2f} (was {np.ptp(Fp[seg]):.2f})")
            d["path"]["F"] = [None if not np.isfinite(v) else float(v) for v in newF]
            rec["profile_change_max"] = float(np.nanmax(np.abs(newF[ok] - Fp[ok])))
        np.savez(NEW / "landscapes" / f"{t}.npz", xe=xe, ye=ye, F=F1)
        (NEW / "landscapes" / f"{t}.json").write_text(json.dumps(d, indent=1))
        report[t] = rec
    (M.OUT / "dequantized_base.json").write_text(json.dumps(report, indent=1))
    print("wrote", NEW)


if __name__ == "__main__":
    main()
