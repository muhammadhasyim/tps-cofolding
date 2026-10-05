#!/usr/bin/env python
"""Job list for amber_energy.py from two-site cells: N saved structures of the untempered rung per cell.

    python scripts/twosite_energy_jobs.py outputs/analysis/twosite/energy_jobs.json outputs/twosite_wrap/p38_gg5/iid ... [--n 48]
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("cells", nargs="+", type=Path)
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--ligand", default="GG5")
    args = ap.parse_args()
    rng = np.random.default_rng(20261004)
    jobs = []
    for cell in args.cells:
        dirs = [p for p in sorted(cell.glob("checkpoints/step_*/structures")) if re.fullmatch(r"step_\d+", p.parent.name)]
        rows = []
        for d in dirs:
            z = np.load(d / "all_walkers.npz")
            rows += [(d, i, int(s), int(w)) for i, (s, r, w) in enumerate(zip(z["mc_step"], z["replica_idx"], z["walker_idx"])) if r == 0]
        tag = "/".join(cell.parts[-2:])
        for k in sorted(rng.choice(len(rows), size=min(args.n, len(rows)), replace=False)):
            d, i, s, w = rows[int(k)]
            jobs.append({"id": f"{tag}|{s}|{w}", "npz": str(d / "all_walkers.npz"), "row": i,
                         "cif": str(sorted(d.glob("r000_w*.cif"))[0]), "ligand": args.ligand})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(jobs))
    print(f"{len(jobs)} structures from {len(args.cells)} cells -> {args.out}")


if __name__ == "__main__":
    main()
