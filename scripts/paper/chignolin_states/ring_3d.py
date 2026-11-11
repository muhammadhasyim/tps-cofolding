"""Chignolin on three coordinates (Asp3 N-Gly7 O, Asp3 N-Thr8 O, Tyr2-Trp9 ring distance), every method on its own
surface (10 Nov 2026): is the misfolded hairpin a basin of its own, apart from state 2?

Per cell: the weighted histogram on a 3-D grid (0.25 A x 0.31 A x 0.25 A voxels), smoothed by a Gaussian of one voxel
(the physical width of the two-bin kernel of the paper's planes), -ln p from its own minimum, supported where the kernel
holds at least MIN_ESS effective samples (IID_ESS for the i.i.d. cell, as in the paper's per-method readings). From the positions of state 2 and of the mark m (medoid of the misfolded
structures), the local minima reached by steepest descent on the grid, and the lowest pass between them (the level of
the minimax path, 26 neighbours). A basin is counted as in the paper's rule: at least MERGE deep below the pass.

    PYTHONPATH=src:. nice pixi run python scripts/paper/chignolin_states/ring_3d.py
"""
import heapq
import itertools
import json

import numpy as np
from scipy.ndimage import gaussian_filter

from scripts.paper.chignolin_states.ring_coordinate import METHODS, OUT

EDGES = (np.linspace(2.0, 17.0, 61), np.linspace(1.4, 20.0, 61), np.linspace(3.5, 15.0, 47))
SIGMA, MIN_ESS, IID_ESS, MERGE = 1.0, 5.0, 0.3, 1.0  # support as in the paper's per-method readings
SEEDS = {"state 1": (6.36, 2.76, 5.3), "state 2": (4.93, 6.75, 4.9), "m": (3.12, 6.56, 10.0)}
NEIGH = [d for d in itertools.product((-1, 0, 1), repeat=3) if any(d)]


def surface(m: str) -> dict:
    z = np.load(OUT / f"samples_{m}.npz")
    ok = np.isfinite(z["lw"])
    X = np.column_stack([z["N3_O7"], z["N3_O8"], z["ring_dist"]])[ok]
    wr = np.exp(z["lw"][ok] - z["lw"][ok].max())  # relative to the largest (see raw_surface of the paper's analysis)
    w = wr / wr.sum()
    H = np.histogramdd(X, bins=EDGES, weights=w)[0]
    N = np.histogramdd(X, bins=EDGES)[0]
    P = gaussian_filter(H, SIGMA, mode="constant")
    # kernel-effective samples, as in the paper's surfaces: (sum w k)^2 / sum w^2 k^2, k = 1 at the centre, at most sum k
    num = gaussian_filter(np.histogramdd(X, bins=EDGES, weights=wr)[0], SIGMA, mode="constant") * (2 * np.pi * SIGMA ** 2) ** 1.5
    den = gaussian_filter(np.histogramdd(X, bins=EDGES, weights=wr ** 2)[0], SIGMA / np.sqrt(2.0), mode="constant") * (np.pi * SIGMA ** 2) ** 1.5
    cnt = gaussian_filter(N, SIGMA, mode="constant") * (2 * np.pi * SIGMA ** 2) ** 1.5
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        ess = np.clip(np.nan_to_num(np.where(den > 1e-280, num ** 2 / den, 0.0), posinf=0.0), 0.0, cnt)
        F = -np.log(P)
    sup = np.isfinite(F) & (ess >= (IID_ESS if m == "iid" else MIN_ESS))
    F = np.where(sup, F, np.nan)
    return {"F": F - np.nanmin(F), "sup": sup, "ess": ess, "N": N, "X": X, "w": w}


def voxel(p) -> tuple:
    return tuple(int(np.clip(np.digitize(v, e) - 1, 0, len(e) - 2)) for v, e in zip(p, EDGES))


def centre(q) -> list:
    return [round(float(0.5 * (e[i] + e[i + 1])), 2) for i, e in zip(q, EDGES)]


def descend(F, q):
    """Steepest descent on the grid from the nearest supported voxel."""
    if not np.isfinite(F[q]):
        idx = np.argwhere(np.isfinite(F))
        q = tuple(idx[np.argmin(((idx - np.array(q)) ** 2).sum(1))])
    while True:
        best = q
        for d in NEIGH:
            p = tuple(a + b for a, b in zip(q, d))
            if all(0 <= a < s for a, s in zip(p, F.shape)) and np.isfinite(F[p]) and F[p] < F[best]:
                best = p
        if best == q:
            return q
        q = best


def minimax(F, src, dst) -> float:
    """Level of the lowest pass from src to dst through supported voxels (inf if they do not connect)."""
    best = np.full(F.shape, np.inf)
    best[src] = F[src]
    heap = [(F[src], src)]
    while heap:
        lev, q = heapq.heappop(heap)
        if q == dst:
            return float(lev)
        if lev > best[q]:
            continue
        for d in NEIGH:
            p = tuple(a + b for a, b in zip(q, d))
            if all(0 <= a < s for a, s in zip(p, F.shape)) and np.isfinite(F[p]):
                nl = max(lev, F[p])
                if nl < best[p]:
                    best[p] = nl
                    heapq.heappush(heap, (nl, p))
    return float("inf")


if __name__ == "__main__":
    out = {}
    for m in METHODS:
        S = surface(m)
        F = S["F"]
        mins = {k: descend(F, voxel(p)) for k, p in SEEDS.items()}
        rec = {"minima": {k: {"voxel_centre": centre(q), "F": float(F[q]), "ess": float(S["ess"][q]), "raw_in_voxel": int(S["N"][q])}
                          for k, q in mins.items()}}
        distinct = mins["m"] != mins["state 2"]
        rec["m_is_own_minimum"] = bool(distinct)
        if distinct:
            lev = minimax(F, mins["state 2"], mins["m"])
            rec["pass_2_to_m"] = lev
            rec["depth_of_m"] = lev - float(F[mins["m"]])
            rec["depth_of_state_2_towards_m"] = lev - float(F[mins["state 2"]])
            rec["m_is_basin"] = bool(np.isfinite(lev) and lev - F[mins["m"]] >= MERGE and lev - F[mins["state 2"]] >= MERGE)
        lev1 = minimax(F, mins["state 1"], mins["m"])
        rec["pass_1_to_m"] = lev1
        # raw and weighted content of the misfolded region with the rings apart, and of the same region with them packed
        X, w = S["X"], S["w"]
        reg = (X[:, 0] < 3.5) & (X[:, 1] > 4.5)
        rec["region_x<3.5,y>4.5"] = {"raw": int(reg.sum()), "raw_rings_apart(>7.5)": int((reg & (X[:, 2] > 7.5)).sum()),
                                      "weight": float(w[reg].sum()), "weight_rings_apart": float(w[reg & (X[:, 2] > 7.5)].sum())}
        out[m] = rec
        print(m, json.dumps(rec, indent=None, default=float), flush=True)
    (OUT / "ring_3d.json").write_text(json.dumps(out, indent=1, default=float))
