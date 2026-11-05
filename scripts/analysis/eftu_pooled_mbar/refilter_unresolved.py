"""Rewrite ``explored_unresolved_basins.json`` of finished pairs with the sample-support floor of ``unresolved_minima``.

Recomputes from the stored ``uncertainty_components.npz`` and ``surface_and_catalogs.npz`` (no MBAR re-solve), after
checking that the stored arrays reproduce the existing file exactly without the floor. The previous file is kept as
``explored_unresolved_basins.nofloor.json``.

Usage::

    python -m scripts.analysis.eftu_pooled_mbar.refilter_unresolved --root pairs_v5
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from scripts.analysis.eftu_pooled_mbar.cells import CONDS, OUT
from scripts.analysis.eftu_pooled_mbar.run_pairs import UNRESOLVED_MIN_SAMPLES, unresolved_minima


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", default="pairs_v5")
    a = ap.parse_args()
    for c in CONDS:
        before = after = mismatch = 0
        for d in sorted((OUT / a.root / c).glob("*")):
            f = d / "explored_unresolved_basins.json"
            if not f.is_file():
                continue
            doc = json.loads(f.read_text())
            keep = d / "explored_unresolved_basins.nofloor.json"
            old = json.loads(keep.read_text()) if keep.is_file() else doc
            u = np.load(d / "uncertainty_components.npz")
            sup = np.load(d / "surface_and_catalogs.npz")["sup"]
            args = (u["F_unmasked"], u["total_err"], sup, u["raw_counts"] > 0, u["xe"], u["ye"], float(u["max_unc"]))
            if unresolved_minima(*args, stat_err=u["bootstrap_err"]) != old["basins"]:
                mismatch += 1
                print(f"  {c}/{d.name}: stored arrays do not reproduce the file; left unchanged")
                continue
            new = unresolved_minima(*args, stat_err=u["bootstrap_err"], counts=u["raw_counts"])
            if not keep.is_file():
                keep.write_text(json.dumps(old, indent=1))
            rule = old["rule"].replace("; population unresolved", f" and with >= {UNRESOLVED_MIN_SAMPLES} raw samples "
                                       "in its 5x5 neighbourhood; population unresolved")
            f.write_text(json.dumps({"rule": rule, "basins": new}, indent=1))
            before += len(old["basins"])
            after += len(new)
        print(f"{c}: explored-unresolved basins {before} -> {after} (min {UNRESOLVED_MIN_SAMPLES} samples); "
              f"{mismatch} pairs not reproduced")


if __name__ == "__main__":
    main()
