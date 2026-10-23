#!/usr/bin/env python
"""Saddles of the model's landscape -ln p between the states of each case study, and the path through them.

For each case study and each method's surface (``basin_fes/{target}.json``, the 120 x 120 ``f_hi`` grid, -ln p
relative to its minimum), the states of the paper panel (``paper_target_panels.PANELS[t]['marks']``, in the order of
``CASE_PATH``) are snapped to the lowest bin within ``SNAP`` bins, and consecutive states are joined by the lowest
path of the landscape:

``level``   the bottleneck: the lowest value of -ln p at which the two states are connected through sampled bins
            (8-connected), found by Dijkstra on the running maximum along a path;
``path``    the minimum -ln p path: a zero-temperature string (``string``) started from the grid valley route (the path
            of least sum(step length * exp(F / TAU)) through the bins at most ``level + SLACK``): N_STRING images,
            each moved down the gradient of a cubic spline of the surface (in bin units, unsampled bins filled
            with a wall and the field smoothed by STRING_SMOOTH bins for the gradient only), the end images free so
            they settle into the two minima, re-spaced to equal arc length after every step, until no image moves
            more than STRING_TOL bins; -ln p along it is read from the surface itself (bilinear);
``saddle``  the highest point of the string; its height above the start and above the end are the two barriers of the
            step, in -ln p. It is marked (a double dagger in the figures) only where it is clear (``consensus``):
            inside the path and at least MIN_BARRIER above both basins on every method's surface that joins them,
            at one position (within MAX_SHIFT bins) across those surfaces (``clear_lnp``), and, once
            ``saddle_structures.py`` has run, a transition structure: its draws one population between the two
            states rather than a mixture of them (``clear`` then requires both).

A saddle of the model's landscape is the least improbable crossing between two states on the CV plane: structures the
model generates rarely, between two it generates often. It is not a dynamical transition state (the generative model
has no dynamics, and the plane is a projection); it locates the transition region and orders the structural events
along the path. The saddle is found on every method's surface, so its position and height can be compared across
samplers. Writes ``outputs/analysis/landscape_saddles/{target}.json``.

    python -m scripts.paper.landscape_saddles [--targets chignolin mek1 cryptic]
"""
from __future__ import annotations

import argparse
import heapq
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "outputs/analysis/landscape_saddles"
#: The states each case moves through, as in Figure 1E (mark keys of the paper panels).
#: Chignolin's states are the minima of its landscape, not the paper's "frayed" mark (the median of the OPES MetaD
#: walkers' last excursion, which lies on the slope of the left minimum): the fold, the frayed minimum at
#: (Asp3 N-Gly7 O, Asp3 N-Thr8 O) = (4.5, 6.9) A and the extended chain at (15.2, 17.6) A.
CASE_PATH = {"chignolin": ["b1", ("frayed", (4.5, 6.9)), ("extended", (15.2, 17.6))], "mek1": ["b1", "b2", "b3"], "cryptic": ["b1", "half", "open"],
             "kinase": ["A", "B", "C"], "p38_gg5": ["b1", "b2"], "p38_sb2_gg5": ["b1", "swap", "b2"],
             "1a9u": ["b1", "b2", "b3"], "p38_apo": ["b1", "b2"]}
SNAP = 6  # bins: a state is moved to the lowest bin this close, so the path starts at its minimum
SLACK = 0.5  # the path may use bins up to this much above the bottleneck level
TAU = 1.0  # valley weighting of the path, exp(F / TAU) per unit length
#: A saddle is *clear* only if, on every method's surface that joins the two states, it lies inside the path and at
#: least MIN_BARRIER above both basin minima (at least e^1.5, about 4.5 times less probable than either), and its
#: position agrees across those surfaces within MAX_SHIFT bins. Steps that fail are drawn as paths without a saddle.
MIN_BARRIER = 1.5
MAX_SHIFT = 3
N_STRING = 60
STRING_DT = 0.02  # bins^2 per unit of -ln p
STRING_SMOOTH = 0.7  # bins, for the gradient only
STRING_TOL = 1e-4
STRING_ITERS = 20000
STEPS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def grid(B: dict, f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    from scripts.progress_report import paper_target_panels as ptp

    bx, by = ptp.sc(B["cv_x"]), ptp.sc(B["cv_y"])
    ny, nx = f.shape
    xs = np.linspace(B["x"][0] * bx, B["x"][1] * bx, nx + 1)
    ys = np.linspace(B["y"][0] * by, B["y"][1] * by, ny + 1)
    return 0.5 * (xs[1:] + xs[:-1]), 0.5 * (ys[1:] + ys[:-1])


def mark_xy(t: str, B: dict, key) -> tuple[float, float]:
    """A mark of the paper panel in its axes' units (as ``fig1_realdata.plot``), or a point given directly."""
    from scripts.progress_report import paper_target_panels as ptp

    if not isinstance(key, str):
        return (float(key[1][0]), float(key[1][1]))

    at = next(m for m in ptp.PANELS[t]["marks"] if m["key"] == key)["at"]
    sx, sy = ptp.sc(B["cv_x"]), ptp.sc(B["cv_y"])
    if at[0] == "basin":
        c = B["basins"][at[1] - 1]["centre"]
        return (c[0] * sx, c[1] * sy)
    if at[0] == "region":
        c = B["cells"]["iid"]["regions"][at[1]]["median"]
        return (c[0] * sx, c[1] * sy)
    if at[0] == "stop":
        return tuple(ptp.notes(at[1])["stops"][at[2]]["map_point_A"])
    nn = ptp.notes(at[1])
    return (nn[at[2]], nn[at[3]])


def snap(f: np.ndarray, gx: np.ndarray, gy: np.ndarray, xy: tuple[float, float]) -> tuple[int, int] | None:
    j, i = int(np.abs(gy - xy[1]).argmin()), int(np.abs(gx - xy[0]).argmin())
    j0, j1, i0, i1 = max(j - SNAP, 0), min(j + SNAP + 1, f.shape[0]), max(i - SNAP, 0), min(i + SNAP + 1, f.shape[1])
    win = f[j0:j1, i0:i1]
    if not np.isfinite(win).any():
        return None
    a, b = np.unravel_index(np.nanargmin(win), win.shape)
    return (j0 + int(a), i0 + int(b))


def bottleneck(f: np.ndarray, s: tuple[int, int], g: tuple[int, int]) -> float:
    """Lowest level at which s and g are connected through finite bins (minimax path value)."""
    best = np.full(f.shape, np.inf)
    best[s] = f[s]
    pq = [(f[s], s)]
    while pq:
        v, (j, i) = heapq.heappop(pq)
        if (j, i) == g:
            return float(v)
        if v > best[j, i]:
            continue
        for dj, di in STEPS:
            a, b = j + dj, i + di
            if 0 <= a < f.shape[0] and 0 <= b < f.shape[1] and np.isfinite(f[a, b]):
                w = max(v, f[a, b])
                if w < best[a, b]:
                    best[a, b] = w
                    heapq.heappush(pq, (w, (a, b)))
    return float("inf")


def valley_path(f: np.ndarray, s: tuple[int, int], g: tuple[int, int], level: float) -> list[tuple[int, int]]:
    """Least sum(step * exp(F / TAU)) path from s to g through the bins at most level + SLACK."""
    ok = np.isfinite(f) & (f <= level + SLACK)
    cost = np.full(f.shape, np.inf)
    prev: dict = {}
    cost[s] = 0.0
    pq = [(0.0, s)]
    while pq:
        c, (j, i) = heapq.heappop(pq)
        if (j, i) == g:
            break
        if c > cost[j, i]:
            continue
        for dj, di in STEPS:
            a, b = j + dj, i + di
            if 0 <= a < f.shape[0] and 0 <= b < f.shape[1] and ok[a, b]:
                w = c + np.hypot(dj, di) * 0.5 * (np.exp(f[j, i] / TAU) + np.exp(f[a, b] / TAU))
                if w < cost[a, b]:
                    cost[a, b] = w
                    prev[(a, b)] = (j, i)
                    heapq.heappush(pq, (w, (a, b)))
    path, k = [g], g
    while k != s:
        k = prev[k]
        path.append(k)
    return path[::-1]


def _resample(phi: np.ndarray, n: int) -> np.ndarray:
    d = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(phi, axis=0).T))])
    u = np.linspace(0.0, d[-1], n)
    return np.column_stack([np.interp(u, d, phi[:, 0]), np.interp(u, d, phi[:, 1])])


def string(f: np.ndarray, path: list[tuple[int, int]]) -> tuple[np.ndarray, np.ndarray, int]:
    """Zero-temperature string from the grid path (bin indices (row, column)) on the surface ``f``: the images
    (row, column, fractional), -ln p along them (bilinear on f; NaN where a corner bin is unsampled) and the
    number of iterations."""
    from scipy.interpolate import RectBivariateSpline
    from scipy.ndimage import gaussian_filter, map_coordinates

    ok = np.isfinite(f)
    wall = np.where(ok, f, np.nanmax(f) + 5.0)
    spl = RectBivariateSpline(np.arange(f.shape[0]), np.arange(f.shape[1]), gaussian_filter(wall, STRING_SMOOTH))
    phi = _resample(np.array(path, dtype=float), N_STRING)
    hi = np.array(f.shape, dtype=float) - 1.0
    it = 0
    for it in range(1, STRING_ITERS + 1):
        g = np.column_stack([spl.ev(phi[:, 0], phi[:, 1], dx=1), spl.ev(phi[:, 0], phi[:, 1], dy=1)])
        step = -STRING_DT * g
        norm = np.hypot(*step.T)[:, None]
        step = np.where(norm > 0.5, step * 0.5 / np.maximum(norm, 1e-12), step)  # at most half a bin per step
        new = _resample(np.clip(phi + step, 0.0, hi), N_STRING)
        moved = float(np.max(np.hypot(*(new - phi).T)))
        phi = new
        if moved < STRING_TOL:
            break
    fv = map_coordinates(np.where(ok, f, np.nan), phi.T, order=1, mode="nearest")
    return phi, fv, it


def saddles_of(t: str, B: dict, f: np.ndarray) -> dict:
    gx, gy = grid(B, f)
    keys = CASE_PATH[t]
    name = {id(k): (k if isinstance(k, str) else k[0]) for k in keys}
    out = {"states": {}, "steps": []}
    pts = {}
    for k in keys:
        p = snap(f, gx, gy, mark_xy(t, B, k))
        if p is not None:
            pts[name[id(k)]] = p
            out["states"][name[id(k)]] = {"xy": [float(gx[p[1]]), float(gy[p[0]])], "f": float(f[p])}
    for a, b in zip([name[id(k)] for k in keys[:-1]], [name[id(k)] for k in keys[1:]]):
        if a not in pts or b not in pts:
            out["steps"].append({"from": a, "to": b, "connected": False})
            continue
        lev = bottleneck(f, pts[a], pts[b])
        if not np.isfinite(lev):
            out["steps"].append({"from": a, "to": b, "connected": False})
            continue
        grid_path = valley_path(f, pts[a], pts[b], lev)
        phi, fp, n_it = string(f, grid_path)
        if not np.isfinite(fp).all():
            # the string left the sampled region: no path on this surface
            out["steps"].append({"from": a, "to": b, "connected": False, "why": "string left the sampled bins"})
            continue
        k = int(fp.argmax())
        dx, dy = gx[1] - gx[0], gy[1] - gy[0]
        xy = np.column_stack([gx[0] + phi[:, 1] * dx, gy[0] + phi[:, 0] * dy])
        s_ = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(xy, axis=0).T))])
        out["steps"].append({
            "from": a, "to": b, "connected": True, "level": lev, "string_iterations": n_it,
            "grid_path": [[float(gx[q[1]]), float(gy[q[0]])] for q in grid_path],
            "path": xy.tolist(), "f": fp.tolist(), "s": (s_ / s_[-1]).tolist() if s_[-1] > 0 else s_.tolist(),
            "saddle": {"xy": xy[k].tolist(), "f": float(fp[k]), "s": float(s_[k] / s_[-1]) if s_[-1] > 0 else 0.0,
                       "inside": bool(0 < k < len(fp) - 1)},
            "barrier_forward": float(fp[k] - fp[0]), "barrier_back": float(fp[k] - fp[-1]),
        })
    return out


def consensus(doc: dict, bw: np.ndarray) -> list[dict]:
    """Per step, whether its saddle is clear (MIN_BARRIER on both sides on every joining surface, positions within
    MAX_SHIFT bins of their median), with the range of heights and barriers over the methods."""
    out = []
    first = next(iter(doc["methods"].values()))["steps"]
    for i, st0 in enumerate(first):
        rows = [(m, D["steps"][i]) for m, D in doc["methods"].items() if D["steps"][i]["connected"]]
        if not rows:
            out.append({"from": st0["from"], "to": st0["to"], "clear": False, "why": "not connected"})
            continue
        xy = np.array([s["saddle"]["xy"] for _m, s in rows])
        shift = np.max(np.abs((xy - np.median(xy, 0)) / bw), axis=1)
        low = min(min(s["barrier_forward"], s["barrier_back"]) if s["saddle"].get("inside", True) else 0.0
                  for _m, s in rows)
        why = []
        if low < MIN_BARRIER:
            why.append(f"lowest barrier {low:.2f} < {MIN_BARRIER}")
        if shift.max() > MAX_SHIFT:
            why.append(f"saddles {shift.max():.1f} bins apart")
        out.append({"from": st0["from"], "to": st0["to"], "clear": not why, "clear_lnp": not why, "why": "; ".join(why),
                    "n_methods": len(rows), "lowest_barrier": low, "max_shift_bins": float(shift.max()),
                    "saddle_f": [min(s["saddle"]["f"] for _m, s in rows), max(s["saddle"]["f"] for _m, s in rows)],
                    "barrier_forward": [min(s["barrier_forward"] for _m, s in rows),
                                        max(s["barrier_forward"] for _m, s in rows)],
                    "barrier_back": [min(s["barrier_back"] for _m, s in rows), max(s["barrier_back"] for _m, s in rows)],
                    "saddle_xy_median": np.median(xy, 0).tolist()})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--targets", nargs="*", default=["chignolin", "mek1", "cryptic"])
    args = ap.parse_args()
    from scripts.progress_report import paper_target_panels as ptp

    OUT.mkdir(parents=True, exist_ok=True)
    for t in args.targets:
        B = json.loads((ptp.BFES / f"{t}.json").read_text())
        doc = {"target": t, "cv_x": B["cv_x"], "cv_y": B["cv_y"], "panel_method": ptp.PANELS[t]["method"],
               "methods": {}}
        for m, c in B["cells"].items():
            if "f_hi" not in c:
                continue
            f = np.array([[np.nan if v is None else v for v in row] for row in c["f_hi"]], dtype=float)
            doc["methods"][m] = saddles_of(t, B, f)
            for st in doc["methods"][m]["steps"]:
                if st["connected"]:
                    print(f"{t:10s} {m:18s} {st['from']}->{st['to']}: saddle at {np.round(st['saddle']['xy'], 2)} "
                          f"-ln p {st['saddle']['f']:.2f} (barrier {st['barrier_forward']:.2f} / back "
                          f"{st['barrier_back']:.2f})", flush=True)
                else:
                    print(f"{t:10s} {m:18s} {st['from']}->{st['to']}: not connected on this surface", flush=True)
        f0 = np.array(B["cells"][doc["panel_method"]]["f_hi"], dtype=float)
        gx, gy = grid(B, f0)
        doc["consensus"] = consensus(doc, np.array([gx[1] - gx[0], gy[1] - gy[0]]))
        for c in doc["consensus"]:
            print(f"{t:10s} {c['from']}->{c['to']}: {'CLEAR saddle' if c['clear'] else 'no clear saddle (' + c['why'] + ')'}",
                  flush=True)
        (OUT / f"{t}.json").write_text(json.dumps(doc))


if __name__ == "__main__":
    main()
