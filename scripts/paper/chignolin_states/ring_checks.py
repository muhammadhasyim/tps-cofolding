"""Checks behind the chignolin ring-distance note (10 Nov 2026), on the per-sample tables of ``ring_coordinate.py``.

``amaro``       ring distance of every AMARO-scored structure (``selection.npz`` holds its row in the terminal ensemble),
                written to ``amaro_with_ring.npz`` (read by ``ring_figure.py``), and the energy by family.
``routes``      on three coordinates, the lowest-pass route from state 1 to the misfolded hairpin on each biased surface
                (which regions it crosses, where its last pass lies).
``structures``  structure statistics by region over all samples, and for the OPES cells (a walker is one chain over
                rounds) the entries into the basin of the misfolded hairpin: the last state visited before, the dwell.

    PYTHONPATH=src:. nice pixi run python scripts/paper/chignolin_states/ring_checks.py amaro routes structures
"""
import heapq
import sys
from collections import Counter

import numpy as np

from scripts.paper.chignolin_states import ring_3d as R3
from scripts.paper.chignolin_states.ring_coordinate import METHODS, OUT, REPO

BIASED = ("opes_metad", "opes_explore", "composite_metad", "composite_explore")
KJ = 4.184


def region(x, y, r) -> str | None:
    """The named regions (Asp3 N-Gly7 O, Asp3 N-Thr8 O, ring distance; A)."""
    if y < 3.5:
        return "native"
    if x < 3.5 and y > 4.5 and r > 7.5:
        return "misfold"
    if x > 9 and y > 9:
        return "open"
    if 4.0 <= x <= 5.6 and 6.0 <= y <= 7.5 and r < 6.5:
        return "state 2"
    if 5.8 <= x <= 7.2 and 4.0 <= y <= 6.2 and r < 6.5:
        return "flat land"
    return None


def amaro() -> None:
    rows = []
    for k, c in enumerate(BIASED):
        e = REPO / "outputs/analysis/energetics_freeze_20261020/chignolin" / c
        s = np.load(e / "selection.npz", allow_pickle=True)
        a = np.load(e / "amaro.npz", allow_pickle=True)["amaro_energy"]
        z = np.load(OUT / f"samples_{c}.npz")
        t = s["term_row"]
        assert np.abs(z["N3_O7"][t] - s["cv"][:, 0]).max() < 1e-3  # the same structures
        rows.append(np.column_stack([z["N3_O7"][t], z["N3_O8"][t], z["ring_dist"][t], a / KJ, z["n_clash"][t], z["O1_N9"][t],
                                     np.full(len(t), k)]))
    R = np.vstack(rows)
    x, y, r, U = R[:, 0], R[:, 1], R[:, 2], R[:, 3]
    ok = np.isfinite(U)
    U = U - np.median(U[ok & (y < 3.5) & (np.abs(x - 6.36) < 0.5)])  # relative to state 1
    np.savez(OUT / "amaro_with_ring.npz", x=x, y=y, ring=r, U_kcal=U, n_clash=R[:, 4], O1_N9=R[:, 5], cell=R[:, 6])
    for name, sel in (("state-2 box, rings packed", (x >= 4) & (x <= 5.6) & (y >= 6) & (y <= 7.5) & (r < 6.5)),
                      ("3.5-4.2 A, rings packed", (x >= 3.5) & (x < 4.2) & (y > 6) & (y < 7.3) & (r < 6.5)),
                      ("3.5-4.2 A, rings apart", (x >= 3.5) & (x < 4.2) & (y > 6) & (y < 7.3) & (r > 7.5)),
                      ("below 3.5 A, rings packed", (x < 3.5) & (y > 4.5) & (r < 6.5)),
                      ("below 3.5 A, rings apart", (x < 3.5) & (y > 4.5) & (r > 7.5))):
        sel &= ok
        q = np.percentile(U[sel], [25, 50, 75])
        print(f"AMARO {name:28s} n={int(sel.sum()):5d}  median {q[1]:6.1f} [{q[0]:.0f}, {q[2]:.0f}] kcal/mol above state 1", flush=True)


def lowest_path(F, src, dst) -> list | None:
    best = np.full(F.shape, np.inf)
    best[src] = F[src]
    prev, heap = {}, [(F[src], 0.0, src)]
    while heap:
        lev, _, q = heapq.heappop(heap)
        if q == dst:
            break
        if lev > best[q]:
            continue
        for d in R3.NEIGH:
            p = tuple(a + b for a, b in zip(q, d))
            if all(0 <= a < s for a, s in zip(p, F.shape)) and np.isfinite(F[p]) and max(lev, F[p]) < best[p]:
                best[p] = max(lev, F[p])
                prev[p] = q
                heapq.heappush(heap, (best[p], F[p], p))
    if dst not in prev:
        return None
    path = [dst]
    while path[-1] != src:
        path.append(prev[path[-1]])
    return path[::-1]


def routes() -> None:
    for m in BIASED:
        F = R3.surface(m)["F"]
        mins = {k: R3.descend(F, R3.voxel(p)) for k, p in R3.SEEDS.items()}
        path = lowest_path(F, mins["state 1"], mins["m"])
        seq = []
        for q in path:
            x, y, r = R3.centre(q)
            c = region(x, y, r) or ("elsewhere, rings apart" if r > 7.5 else "elsewhere, rings packed" if r < 6.5 else "elsewhere, rings parting")
            if (4.0 <= x <= 5.6 and 6.0 <= y <= 7.5) and c.startswith("elsewhere"):
                c = "state-2 region," + c.split(",")[1]
            if not seq or seq[-1] != c:
                seq.append(c)
        k = max(path[len(path) // 3:], key=lambda q: F[q])
        print(f"{m}: lowest route state 1 -> m, last pass at {R3.centre(k)} (-ln p {F[k]:.1f}): " + " -> ".join(seq), flush=True)


def structures() -> None:
    for m in METHODS:
        z = np.load(OUT / f"samples_{m}.npz")
        x, y, r = z["N3_O7"], z["N3_O8"], z["ring_dist"]
        reg = {"state 1": y < 3.5, "misfold": (x < 3.5) & (y > 4.5) & (r > 7.5),
               "state 2": (x >= 4) & (x <= 5.6) & (y >= 6) & (y <= 7.5) & (r < 6.5),
               "flat land": (x >= 5.8) & (x <= 7.2) & (y >= 4) & (y <= 6.2) & (r < 6.5), "open": (x > 9) & (y > 9)}
        for k, s in reg.items():
            if s.any():
                print(f"{m:18s} {k:10s} n={int(s.sum()):8d}  no clash {np.mean(z['n_clash'][s] == 0):.2f}  opposite faces "
                      f"{1 - z['same_side'][s].mean():.2f}  Gly1O-Trp9N {np.mean(z['O1_N9'][s] < 3.5):.2f}  left-handed Thr6 "
                      f"{np.mean(z['phi6'][s] > 0):.2f}  ring {np.median(r[s]):.1f} A", flush=True)
        if m not in ("opes_metad", "opes_explore"):
            continue
        nw = int(z["walker"].max()) + 1
        X, Y, R = (a.reshape(-1, nw) for a in (x, y, r))
        inm = (X < 3.5) & (Y > 4.5) & (R > 7.5)
        ent = np.argwhere(inm[1:] & ~inm[:-1])
        last = Counter()
        for t, w in ent:
            lab = "none"
            for tt in range(t, -1, -1):
                c = region(X[tt, w], Y[tt, w], R[tt, w])
                if c and c != "misfold":
                    lab = c
                    break
            last[lab] += 1
        dwell = []
        for w in range(nw):
            d = np.diff(np.concatenate([[0], inm[:, w].astype(int), [0]]))
            dwell += list(np.flatnonzero(d == -1) - np.flatnonzero(d == 1))
        print(f"{m:18s} entries into the misfold basin: {len(ent)} by {len(set(ent[:, 1]))} of {nw} walkers; last state before: "
              + ", ".join(f"{k} {v / len(ent):.0%}" for k, v in last.most_common()) + f"; mean visit {np.mean(dwell):.1f} rounds", flush=True)


if __name__ == "__main__":
    for stage in sys.argv[1:]:
        {"amaro": amaro, "routes": routes, "structures": structures}[stage]()
