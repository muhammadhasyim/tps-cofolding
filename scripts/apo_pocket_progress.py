#!/usr/bin/env python
"""Where a ligand-free p38α run sits on the two pocket-opening CVs, per block of rounds (raw samples, Å).

    python scripts/apo_pocket_progress.py outputs/twosite_wrap/p38_apo/opes_metad [more cells] [--block 10]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

#: Å. rmsd_to_lipid_open is 0.5 with 4-FPP in the pocket and 1.2 with the pocket closed.
OPEN = 0.8


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cells", nargs="+", type=Path)
    ap.add_argument("--block", type=int, default=10)
    args = ap.parse_args()
    for cell in args.cells:
        dumps = sorted(cell.glob("checkpoints/step_*-*/all_replicas_cv_dump.json"))
        print(f"== {cell}: newest dump {dumps[-1].parent.name if dumps else None}")
        if not dumps:
            continue
        d = json.loads(dumps[-1].read_text())
        names = [str(n) for n in d.get("stored_cv_names") or d.get("dump_cvs")]
        i1, i2 = names.index("rmsd_to_lipid_open"), names.index("rmsd_to_atp_holo")
        rows = [s for s in d["samples"] if s.get("replica_idx", 0) == 0]
        step = np.array([s["mc_step"] for s in rows])
        cv = np.array([s["cv"] for s in rows], dtype=float) * 10.0  # nm -> Å
        ok = np.isfinite(cv[:, [i1, i2]]).all(1)
        step, lip, atp = step[ok], cv[ok, i1], cv[ok, i2]
        print(f"   rounds       n | lipid pocket: min    5%  median   95% | share open (< {OPEN} Å) | ATP site: 5%  median   95% | share < 1.5 Å")
        for lo in range(0, int(step.max()), args.block):
            m = (step > lo) & (step <= lo + args.block)
            if m.any():
                q = lambda v, p: float(np.quantile(v[m], p))  # noqa: E731
                print(f"   {lo + 1:4d}-{lo + args.block:<4d} {int(m.sum()):5d} | {lip[m].min():17.2f} {q(lip, .05):5.2f} {q(lip, .5):7.2f} {q(lip, .95):5.2f} | {100 * (lip[m] < OPEN).mean():19.1f}% | {q(atp, .05):12.2f} {q(atp, .5):7.2f} {q(atp, .95):5.2f} | {100 * (atp[m] < 1.5).mean():11.1f}%")


if __name__ == "__main__":
    main()
