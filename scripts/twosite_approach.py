#!/usr/bin/env python
"""How far has a biased two-site run moved the ligand? Per block of rounds: the spread of the RMSD to the
ATP-site pose and the closest approach to the lipid-pocket pose, from the newest CV dump of each cell.

    python scripts/twosite_approach.py outputs/twosite_wrap/p38_gg5/opes_metad [more cells] [--block 25]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cells", nargs="+", type=Path)
    ap.add_argument("--block", type=int, default=25)
    args = ap.parse_args()
    for cell in args.cells:
        dumps = sorted(cell.glob("checkpoints/step_*-*/all_replicas_cv_dump.json"))
        occ = json.loads((cell / "occupancy.json").read_text()) if (cell / "occupancy.json").is_file() else {}
        print(f"== {cell}: running round {occ.get('completed_round')}, newest dump {dumps[-1].parent.name if dumps else None}")
        if not dumps:
            continue
        d = json.loads(dumps[-1].read_text())
        names = [str(n) for n in d.get("stored_cv_names") or d.get("dump_cvs")]
        i1, i2 = names.index("ligand_rmsd_xtal"), names.index("ligand_rmsd_site2_xtal")
        allcv = np.array([s["cv"] for s in d["samples"]], dtype=float)
        fin = np.isfinite(allcv[:, [i1, i2]]).all(1)
        rungs = np.array([s.get("replica_idx", 0) for s in d["samples"]])[fin]
        if rungs.max() > 0:  # a tempered ladder: the hot rungs are where a pocket hop would start
            a1, a2 = allcv[fin, i1], allcv[fin, i2]
            k = int(a2.argmin())
            print(f"   all {int(rungs.max()) + 1} rungs: closest to the lipid-pocket pose {a2.min():.1f} Å (rung {int(rungs[k])}); "
                  f"largest RMSD to the ATP pose {a1.max():.1f} Å; samples off the ATP pose (> 3 Å): {100 * (a1 > 3).mean():.1f}%")
        rows = [s for s in d["samples"] if s.get("replica_idx", 0) == 0]
        step = np.array([s["mc_step"] for s in rows])
        cv = np.array([s["cv"] for s in rows], dtype=float)
        ok = np.isfinite(cv[:, [i1, i2]]).all(1)
        import sys

        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from scripts.analyze_twosite import artefact_rounds

        bad = artefact_rounds(step, cv[:, i1], cv[:, i2])
        if bad:
            print(f"   dropped {len(bad)} rounds whose recorded ATP-pose RMSD is an evaluation artefact: {sorted(bad)[:12]}")
        ok &= ~np.isin(step, list(bad))
        step, r1, r2 = step[ok], cv[ok, i1], cv[ok, i2]
        print("   rounds        n   RMSD to ATP pose: median  95%   max | share > 3 Å | closest to lipid-pocket pose")
        for lo in range(0, int(step.max()) + 1, args.block):
            m = (step > lo) & (step <= lo + args.block)
            if not m.any():
                continue
            print(f"   {lo + 1:4d}-{lo + args.block:<4d} {int(m.sum()):6d}   {np.median(r1[m]):22.2f} {np.quantile(r1[m], .95):5.2f} {r1[m].max():5.1f} | {100 * (r1[m] > 3).mean():10.1f}% | {r2[m].min():6.1f} Å")
        print(f"   overall closest approach to the lipid-pocket pose: {r2.min():.1f} Å; reached (< 3 Å): {int((r2 < 3).sum())} samples")


if __name__ == "__main__":
    main()
