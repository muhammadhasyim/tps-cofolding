"""Frames to score with the restrained AMBER protocol: the AMARO selection plus K frames per string image.

For every condition this lists (method, terminal row, round, walker) of

* every frame AMARO scored (``outputs/analysis/eftu_expanded_20261101/amaro/<cond>_selection.json``; its rows index
  the 1 Nov terminal files, which are prefixes of the pinned ones, rows ordered by round then walker), and
* for each image of every valid primary string in ``<root>/<cond>/*/pair_summary.json`` (default ``pairs_v5``) and of every
  shallow-state branch (``shallow_states/<cond>/<pair>.json``), the ``K`` pooled samples nearest the image in that pair's
  plane (within ``radius`` bins), highest pooled weight first,

de-duplicated, with every source that asked for the frame. Planes whose "states" are artefacts are skipped: the
unpermuted ``*_stored`` ligand RMSDs (atom-name permutations of equivalent phosphate oxygens) and integer contact
or coordination counts (count levels), as all three D1 analysts and the D2 adjudication found. Terminal rows come from the cell inputs
(``cells/<cond>__<method>__K10.npz``: replica-0 rows in dump order, which is the terminal order).

Usage::

    python -m scripts.analysis.eftu_pooled_mbar.amber_frames --cond apo [--k 8] [--radius 1.5] [--root pairs_v5]
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from scripts.analysis.eftu_pooled_mbar.cells import METHODS, OUT, ROOT
from scripts.analysis.eftu_pooled_mbar.run_pairs import pooled_cell

AMARO = ROOT / "outputs/analysis/eftu_expanded_20261101/amaro"


def terminal_rows(cond: str) -> dict[str, dict[tuple[int, int], int]]:
    """(round, walker) -> terminal row, per method."""
    out = {}
    for m in METHODS:
        z = np.load(OUT / "cells" / f"{cond}__{m}__K10.npz")
        out[m] = {(int(r), int(w)): i for i, (r, w) in enumerate(zip(z["step"], z["walker"]))}
    return out


def artefact_plane(cv_x: str, cv_y: str) -> bool:
    return any(c.endswith("_stored") or "contacts" in c or "coord_num" in c for c in (cv_x, cv_y))


def build(cond: str, k: int = 8, radius: float = 1.5, root: str = "pairs_v5") -> Path:
    rows = terminal_rows(cond)
    by_row: dict[tuple[str, int], set[str]] = defaultdict(set)
    sel = json.loads((AMARO / f"{cond}_selection.json").read_text())
    for m, r in sel["rows"]:
        by_row[(str(m), int(r))].add("amaro")
    cell = pooled_cell(cond)
    w = cell["weights_norm"]
    methods = cell["methods"]
    n_img = 0
    for f in sorted((OUT / root / cond).glob("*/pair_summary.json")):
        s = json.loads(f.read_text())
        cx, cy = s["cv_x"]["cv_id"], s["cv_y"]["cv_id"]
        if cx not in cell or cy not in cell or artefact_plane(cx, cy):
            continue
        z = np.load(f.parent / "surface_and_catalogs.npz")
        dx, dy = float(z["xe"][1] - z["xe"][0]), float(z["ye"][1] - z["ye"][0])
        x, y = cell[cx], cell[cy]
        side = OUT / "shallow_states" / cond / f"{f.parent.name}.json"
        branches = json.loads(side.read_text())["branches"] if side.is_file() else []
        for pp in [bp.get("primary_path") for bp in s["pathways"].get("basin_pairs", [])] + branches:
            if not isinstance(pp, dict) or not pp.get("valid"):
                continue
            for j, (px, py) in enumerate(pp["string_xy"]):
                n_img += 1
                d = np.hypot((x - px) / dx, (y - py) / dy)
                near = np.flatnonzero(d <= radius)
                if near.size == 0:
                    near = np.argsort(d)[:k]
                pick = near[np.argsort(-w[near])[:k]]
                tag = f"{f.parent.name}:{pp['path_id']}:{j}"
                for i in pick:
                    m = methods[int(cell["source_method"][i])]
                    by_row[(m, rows[m][(int(cell["step"][i]), int(cell["walker"][i]))])].add(tag)
    keys = sorted(by_row)
    inv = {m: {i: rw for rw, i in d.items()} for m, d in rows.items()}
    out = OUT / "amber_strings" / "frames"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{cond}.json"
    path.write_text(json.dumps({
        "cond": cond, "root": root, "k_per_image": k, "radius_bins": radius, "n_string_images": n_img,
        "cells": {m: json.loads((OUT / "cells" / f"{cond}__{m}__K10.json").read_text())["pin"]["cell"] for m in METHODS},
        "frames": [{"method": m, "row": r, "round": inv[m][r][0], "walker": inv[m][r][1],
                    "sources": sorted(by_row[(m, r)])} for m, r in keys],
    }))
    n_amaro = sum("amaro" in v for v in by_row.values())
    print(f"{cond}: {len(keys)} frames ({n_amaro} AMARO, {n_img} string images x {k})", flush=True)
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cond", required=True)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--radius", type=float, default=1.5)
    ap.add_argument("--root", default="pairs_v5")
    a = ap.parse_args()
    build(a.cond, a.k, a.radius, a.root)


if __name__ == "__main__":
    main()
