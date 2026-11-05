"""Independent audit of the basin catalogues of a pair run: every minimum of every pair's unmasked pooled -ln p, found by
a merge tree written separately from the topology code (union-find over 8-connected bins in order of rising -ln p; a
minimum's persistence is how far above it its region joins a deeper one), then matched to what the catalogue did with it.

Classes per minimum: ``state`` (accepted), ``unresolved`` (labelled explored basin), ``rejected`` (candidate turned down,
with the reason) or ``unseen`` (never a candidate). A minimum touching unexplored bins is flagged ``open``: the surface
stops there, so its rim is not closed. Writes ``<out>/minima.jsonl`` and ``<out>/summary.json``. Reads only.

    python -m scripts.analysis.eftu_pooled_mbar.basin_audit --root pairs_v6
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict

import numpy as np
from scipy.ndimage import uniform_filter

from scripts.analysis.eftu_pooled_mbar.amber_frames import artefact_plane
from scripts.analysis.eftu_pooled_mbar.cells import OUT

CONDS = ("apo", "gnp", "gdp", "ternary", "aurodox")
MATCH_BINS = 4.0
STEPS = [(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1) if i or j]


def merge_tree(F: np.ndarray) -> list[dict]:
    """Minima of F (NaN = no surface) with persistence; the global minimum of each connected region has persistence inf."""
    nx, ny = F.shape
    order = np.argsort(F, axis=None)
    parent = -np.ones(F.size, dtype=np.int64)
    root_min = {}
    deaths = {}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for idx in order:
        i, j = np.unravel_index(idx, F.shape)
        if not np.isfinite(F[i, j]):
            continue
        parent[idx] = idx
        root_min[idx] = idx
        for di, dj in STEPS:
            a, b = i + di, j + dj
            if 0 <= a < nx and 0 <= b < ny and parent[a * ny + b] >= 0:
                r1, r2 = find(idx), find(a * ny + b)
                if r1 == r2:
                    continue
                m1, m2 = root_min[r1], root_min[r2]
                if F.flat[m1] > F.flat[m2]:
                    r1, r2, m1, m2 = r2, r1, m2, m1
                if m2 != idx:  # the shallower minimum dies here (a lone new bin is not a minimum)
                    deaths[m2] = float(F[i, j] - F.flat[m2])
                parent[r2] = r1
                root_min[r1] = m1
    out = [{"bin": [int(m // ny), int(m % ny)], "F": float(F.flat[m]), "persistence": p} for m, p in deaths.items()]
    roots = {root_min[find(idx)] for idx in np.flatnonzero(parent >= 0)}
    out += [{"bin": [int(m // ny), int(m % ny)], "F": float(F.flat[m]), "persistence": float("inf")} for m in roots]
    return out


def why_class(why: str) -> str:
    parts = []
    if "merged" in why:
        parts.append("depth")
    if "edge" in why:
        parts.append("edge")
    if "Hessian" in why or "stationary" in why:
        parts.append("curvature")
    if "effective samples" in why:
        parts.append("ess")
    if "hollow in only" in why:
        parts.append("bootstrap")
    return "+".join(parts) or "other"


def audit_pair(pdir) -> list[dict]:
    s = json.loads((pdir / "pair_summary.json").read_text())
    z = np.load(pdir / "surface_and_catalogs.npz")
    u = np.load(pdir / "uncertainty_components.npz") if (pdir / "uncertainty_components.npz").is_file() else {}
    stat = np.asarray(u["bootstrap_err"]) if hasattr(u, "files") else np.asarray(z["err"])
    xe, ye = z["xe"], z["ye"]
    dx, dy = xe[1] - xe[0], ye[1] - ye[0]
    F = np.asarray(z["F_pooled"], dtype=np.float64)
    F = np.where(np.isfinite(F), F, np.nan)
    n5 = uniform_filter(np.asarray(z["raw_counts_pooled"], dtype=np.float64), size=5, mode="constant") * 25
    ess = np.asarray(z["ess_pooled"])
    states = [tuple(b["bin"]) for b in s["basins"]["states"]]
    rej = s["basins"].get("rejected_minima", [])
    unres = []
    f_un = pdir / "explored_unresolved_basins.json"
    if f_un.is_file():
        for b in json.loads(f_un.read_text()).get("basins", []):
            unres.append(((b["xy"][0] - xe[0]) / dx - 0.5, (b["xy"][1] - ye[0]) / dy - 0.5))
    fin = np.isfinite(F)
    rows = []
    for m in merge_tree(F):
        i, j = m["bin"]
        near = lambda q: np.hypot(q[0] - i, q[1] - j) <= MATCH_BINS
        cls, why = "unseen", ""
        rj = [r for r in rej if near(r["bin"])]
        if any(near(q) for q in states):
            cls = "state"
        elif any(near(q) for q in unres):
            cls = "unresolved"
        elif rj:
            cls, why = "rejected", min(rj, key=lambda r: np.hypot(r["bin"][0] - i, r["bin"][1] - j))["why"]
        lo, hi = max(i - 1, 0), max(j - 1, 0)
        open_rim = not fin[lo:i + 2, hi:j + 2].all() or i in (0, F.shape[0] - 1) or j in (0, F.shape[1] - 1)
        rows.append(dict(
            pair=pdir.name, cv_x=s["cv_x"]["cv_id"], cv_y=s["cv_y"]["cv_id"], artefact=artefact_plane(s["cv_x"]["cv_id"], s["cv_y"]["cv_id"]),
            xy=[float(xe[i] + 0.5 * dx), float(ye[j] + 0.5 * dy)], bin=[i, j], F=m["F"], persistence=m["persistence"],
            cls=cls, why=why, why_class=why_class(why) if why else "", open=bool(open_rim),
            n5=float(n5[i, j]), ess=float(ess[i, j]), stat_err=float(stat[i, j]) if np.isfinite(stat[i, j]) else None,
            in_sup=bool(z["sup"][i, j]), err=float(z["err"][i, j]) if np.isfinite(z["err"][i, j]) else None))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", default="pairs_v6")
    ap.add_argument("--out", default="basin_audit")
    a = ap.parse_args()
    out = OUT / a.out
    out.mkdir(parents=True, exist_ok=True)
    summary = {}
    with (out / "minima.jsonl").open("w") as fh:
        for c in CONDS:
            pairs = sorted(p.parent for p in (OUT / a.root / c).glob("*/pair_summary.json"))
            rows = []
            for p in pairs:
                for r in audit_pair(p):
                    r["cond"] = c
                    fh.write(json.dumps(r) + "\n")
                    rows.append(r)
            summary[c] = {"n_pairs": len(pairs), "n_minima": len(rows)}
            print(c, summary[c], flush=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
