#!/usr/bin/env python
"""Chignolin folded and frayed structures for the basin-physics check.

The chignolin map has one basin, so the two states are split by the Asp3 N - Thr8 O hydrogen bond (the C strand
fraying, as in the paper's Figure 1E): folded below ``FRAY_A``, frayed above. Draws many dumped structures from the
basin with ``basin_structures.select_target`` (weights normalised per cell), assigns each to a state by its CV, and
writes ``outputs/analysis/energetics/physics/chignolin_states.json`` with the state populations read from the map.

    PYTHONPATH=src:. python -m scripts.energetics.chignolin_states
"""
from __future__ import annotations

import json
import zlib
from pathlib import Path

import numpy as np

from scripts.progress_report import basin_structures as bs

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "outputs/analysis/energetics/physics"
FRAY_A = 4.5


def main() -> None:
    bs.N_ENERGY = 800
    rs = [r for r in bs.load_run_sets() if r.key == "af3"][0]
    rng = np.random.default_rng([bs.SEED, zlib.crc32(b"chignolin")])
    got = bs.select_target(REPO, list(rs.ablation_roots) + list(bs.ARCHIVE_ROOTS), "chignolin", rng)
    b = got["basins"][0]
    nb = got["nb"]
    f = np.array([[np.nan if v is None else v for v in r] for r in got["f"]])
    ey = np.linspace(*got["y"], nb + 1)
    yc = 0.5 * (ey[1:] + ey[:-1])
    p = np.exp(-np.nan_to_num(f, nan=np.inf))
    folded_p = p[:, yc < FRAY_A].sum() / p.sum()
    states = {"folded": [], "frayed": []}
    for s in b["members"]:
        states["frayed" if s["cv"][1] >= FRAY_A else "folded"].append(s)
    doc = {"cv": [got["cv_x"], got["cv_y"]], "fray_A": FRAY_A, "pop": {"folded": float(folded_p), "frayed": float(1 - folded_p)},
           "states": states}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "chignolin_states.json").write_text(json.dumps(doc))
    print({k: len(v) for k, v in states.items()}, doc["pop"])


if __name__ == "__main__":
    main()
