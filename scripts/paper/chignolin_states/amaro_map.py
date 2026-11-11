"""AMARO energy over the chignolin CV plane and the cheapest routes on it (10 Nov 2026).

Median AMARO energy (kcal/mol above the native median of each cell) of the scored structures of the four biased cells
on a coarse grid of (Asp3N-Gly7O, Asp3N-Thr8O); the minimax (bottleneck) route between the native hairpin and the
misfolded hairpin on that map, against the energy met along the model's own string (native -> flat land -> state 2)
and its continuation to the misfold.

    PYTHONPATH=. nice pixi run python scripts/paper/chignolin_states/amaro_map.py
"""
import glob, heapq, json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parents[3] / "outputs/analysis/chignolin_state2_20261110"  # outputs
ENER = Path("outputs/analysis/energetics_freeze_20261020/chignolin")
X = np.arange(2.0, 20.01, 0.5); Y = np.arange(2.0, 22.01, 0.5)

xs, ys, es = [], [], []
for cell in sorted(glob.glob(str(ENER / "*"))):
    if cell.endswith("/iid"):
        continue
    sel = np.load(cell + "/selection.npz"); am = np.load(cell + "/amaro.npz")
    names = [str(n) for n in sel["cv_names"]]
    x = sel["cv"][:, names.index("d_asp3n_gly7o")].astype(float); y = sel["cv"][:, names.index("d_asp3n_thr8o")].astype(float)
    E = am["amaro_energy"] / 4.184
    E = E - np.nanmedian(E[y < 3.5])
    ok = np.isfinite(E)
    xs.append(x[ok]); ys.append(y[ok]); es.append(E[ok])
x, y, E = np.concatenate(xs), np.concatenate(ys), np.concatenate(es)
ix = np.digitize(x, X) - 1; iy = np.digitize(y, Y) - 1
nx, ny = len(X) - 1, len(Y) - 1
M = np.full((nx, ny), np.nan); N = np.zeros((nx, ny), int)
for i in range(nx):
    for j in range(ny):
        m = (ix == i) & (iy == j)
        N[i, j] = m.sum()
        if m.sum() >= 5:
            M[i, j] = np.median(E[m])
cell_of = lambda px, py: (int(np.digitize(px, X) - 1), int(np.digitize(py, Y) - 1))


def minimax(src, dst):
    """Route between two cells that minimises the highest median energy met (8-neighbour moves on scored cells)."""
    best = np.full(M.shape, np.inf); prev = {}
    best[src] = M[src]; heap = [(M[src], src)]
    while heap:
        b, u = heapq.heappop(heap)
        if u == dst:
            break
        if b > best[u]:
            continue
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                v = (u[0] + di, u[1] + dj)
                if (di or dj) and 0 <= v[0] < nx and 0 <= v[1] < ny and np.isfinite(M[v]):
                    c = max(b, M[v])
                    if c < best[v]:
                        best[v] = c; prev[v] = u; heapq.heappush(heap, (c, v))
    path = [dst]
    while path[-1] != src:
        path.append(prev[path[-1]])
    return float(best[dst]), path[::-1]


nat, mis, st2, flat = cell_of(6.36, 2.76), cell_of(3.04, 6.49), cell_of(4.93, 6.75), cell_of(6.58, 5.44)
out = {"n_structures": int(len(E)), "grid": 0.5, "cells_scored": int(np.isfinite(M).sum())}
for name, c in (("native", nat), ("flat land (i)", flat), ("state 2", st2), ("misfold", mis)):
    print(f"{name:14s} cell {c}  median {M[c]:6.1f} kcal/mol  n={N[c]}"); out[name] = {"median": float(M[c]), "n": int(N[c])}
for a, b, lab in ((nat, mis, "native -> misfold"), (nat, st2, "native -> state 2"), (st2, mis, "state 2 -> misfold")):
    top, path = minimax(a, b)
    pts = [(float(X[i] + 0.25), float(Y[j] + 0.25), float(M[i, j])) for i, j in path]
    far = max(pts, key=lambda p: p[0] + p[1]); peak = max(pts, key=lambda p: p[2])
    print(f"{lab}: bottleneck {top:6.1f} kcal/mol at ({peak[0]:.1f}, {peak[1]:.1f}); route reaches out to ({far[0]:.1f}, {far[1]:.1f}); {len(pts)} cells")
    print("    ", " ".join(f"({p[0]:.1f},{p[1]:.1f}:{p[2]:.0f})" for p in pts[:: max(1, len(pts) // 14)]))
    out[lab] = {"bottleneck": top, "peak_at": peak[:2], "farthest": far[:2], "route": pts}
# energy along the straight continuation state 2 -> misfold (y between 6 and 7.3), by x
print("continuation state 2 -> misfold, median by Asp3N-Gly7O (6.0 < Asp3N-Thr8O < 7.3):")
row = []
for lo in np.arange(2.5, 5.5, 0.25):
    m = (x >= lo) & (x < lo + 0.25) & (y > 6.0) & (y < 7.3)
    if m.sum() >= 5: row.append((lo + 0.125, float(np.median(E[m])), int(m.sum())))
print("    ", " ".join(f"{a:.2f}:{b:.0f}(n{c})" for a, b, c in row)); out["continuation"] = row
(HERE / "amaro_map.json").write_text(json.dumps(out, indent=1))
np.savez(HERE / "amaro_map.npz", X=X, Y=Y, M=M, N=N)
