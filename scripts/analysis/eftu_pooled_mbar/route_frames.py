"""Frame list for restrained-AMBER scoring along a case-figure route (``case_figure_draw``), for complexes whose
figure energetics panel still reads the frozen-heavy-atom AMBER table (``energetics_freeze_20261020``).

The pool is the energetics selection of every cell (``<ENER>/<target>/<method>/selection.npz``: terminal row, round,
walker, plotted CVs). For every point of the route string, up to ``--k`` nearest pool frames within ``--radius`` bins
(the figure's R_E) are taken; the union is written in the ``amber_strings_job`` frame-list format to
``<root>/frames/<target>.json``, so the same job scores it::

    python -m scripts.analysis.eftu_pooled_mbar.route_frames --target mek1
    python -m scripts.analysis.eftu_pooled_mbar.amber_strings_job --root outputs/analysis/route_amber_20261103 \
        --cond mek1 --shard 0 --n-shards 1
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.paper import case_figure_draw as C

ROOT = C.REPO / "outputs/analysis/route_amber_20261103"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--target", required=True)
    ap.add_argument("--k", type=int, default=12, help="frames per route point")
    ap.add_argument("--radius", type=float, default=C.R_E, help="bins")
    ap.add_argument("--root", type=Path, default=ROOT)
    a = ap.parse_args()

    from scripts.progress_report import paper_target_panels as ptp

    D = C.load(a.target)
    doc, S = D["doc"], D["S"]
    path = C.route_path(D)
    bx, by = S["xe"][1] - S["xe"][0], S["ye"][1] - S["ye"][0]
    cells, pool = {}, []
    for cell in sorted((C.ENER / a.target).glob("*")):
        if not (cell / "selection.npz").is_file():
            continue
        sel = np.load(cell / "selection.npz")
        names = [str(n) for n in sel["cv_names"]]
        if doc["cv_x"] not in names or doc["cv_y"] not in names:
            continue
        cells[cell.name] = json.loads((cell / "selection.json").read_text())["cell"]
        xy = np.column_stack([sel["cv"][:, names.index(doc["cv_x"])] * ptp.sc(doc["cv_x"]),
                              sel["cv"][:, names.index(doc["cv_y"])] * ptp.sc(doc["cv_y"])])
        for i in range(len(xy)):
            pool.append((cell.name, int(sel["term_row"][i]), int(sel["round"][i]), int(sel["walker"][i]), *xy[i]))
    P = np.array([[p[4], p[5]] for p in pool])
    chosen, per_point = {}, []
    for q in path["xy"]:
        if not np.isfinite(q).all():
            per_point.append(0)
            continue
        d = np.hypot((P[:, 0] - q[0]) / bx, (P[:, 1] - q[1]) / by)
        near = np.flatnonzero(d <= a.radius)
        near = near[np.argsort(d[near])][: a.k]
        per_point.append(len(near))
        for j in near:
            m, row, rnd, w = pool[j][:4]
            chosen[(m, row)] = {"method": m, "row": row, "round": rnd, "walker": w, "sources": ["route"]}
    frames = sorted(chosen.values(), key=lambda f: (f["method"], f["row"]))
    out = a.root / "frames" / f"{a.target}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"cond": a.target, "cv_x": doc["cv_x"], "cv_y": doc["cv_y"], "k_per_point": a.k,
                               "radius_bins": a.radius, "n_route_points": len(path["xy"]),
                               "frames_per_point": per_point, "cells": cells, "frames": frames}, indent=1))
    pp = np.array(per_point)
    print(f"{a.target}: {len(frames)} frames from {len(pool)} pooled; route points {len(pp)}, "
          f"with >=5 frames {int((pp >= 5).sum())}, none {int((pp == 0).sum())} -> {out}")


if __name__ == "__main__":
    main()
