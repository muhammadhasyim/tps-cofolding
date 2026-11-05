"""Before/after counts per condition: basins, curvature-checked saddles, connected paths, explored-unresolved basins.

Compares the provisional atlas (``outputs/analysis/eftu_allpairs_20261101/pairs``, ESS-weighted −ln p) with a pooled
MBAR root (default ``pairs_v4``), over the pairs both share and over all pairs of each. Output:
``<root>_counts.json`` next to the root, and a table on stdout.

Usage::

    python -m scripts.analysis.eftu_pooled_mbar.counts [--root pairs_v4]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.analysis.eftu_pooled_mbar.cells import CONDS, OUT, ROOT

OLD = ROOT / "outputs/analysis/eftu_allpairs_20261101/pairs"


def tally(d: Path) -> dict | None:
    f = d / "pair_summary.json"
    if not f.is_file():
        return None
    s = json.loads(f.read_text())
    bp = (s.get("pathways") or {}).get("basin_pairs") or []
    valid = [b for b in bp if isinstance(b.get("primary_path"), dict) and b["primary_path"].get("valid")]
    with_ts = [b for b in valid if b["primary_path"].get("transition_states")]
    unres = d / "explored_unresolved_basins.json"
    return {"basins": len((s.get("basins") or {}).get("states") or []),
            "saddles": int((s.get("saddles") or {}).get("n_projected_saddles") or 0),
            "connected_paths": len(valid), "paths_with_saddle": len(with_ts),
            "paths_crest_only": len(valid) - len(with_ts),
            "explored_unresolved_basins": len(json.loads(unres.read_text())["basins"]) if unres.is_file() else 0,
            "status": s.get("status")}


def summed(rows: list[dict]) -> dict:
    keys = ("basins", "saddles", "connected_paths", "paths_with_saddle", "paths_crest_only", "explored_unresolved_basins")
    out = {k: sum(r[k] for r in rows) for k in keys}
    out["n_pairs"] = len(rows)
    out["pairs_with_2plus_basins"] = sum(r["basins"] >= 2 for r in rows)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", default="pairs_v4")
    a = ap.parse_args()
    new_root = OUT / a.root
    res = {}
    for c in CONDS:
        old = {p.name: t for p in sorted((OLD / c).glob("*")) if (t := tally(p))}
        new = {p.name: t for p in sorted((new_root / c).glob("*")) if (t := tally(p))}
        shared = sorted(set(old) & set(new))
        res[c] = {"old_all": summed(list(old.values())), "new_all": summed(list(new.values())),
                  "old_shared": summed([old[k] for k in shared]), "new_shared": summed([new[k] for k in shared]),
                  "new_only_pairs": sorted(set(new) - set(old)),
                  "per_pair_shared": {k: {"old": old[k], "new": new[k]} for k in shared}}
    path = OUT / f"{a.root}_counts.json"
    path.write_text(json.dumps(res, indent=1))
    hdr = ("basins", "saddles", "connected_paths", "paths_with_saddle", "explored_unresolved_basins")
    print(f"{'cond':8s} {'set':12s} {'pairs':>5s} " + " ".join(f"{h[:14]:>14s}" for h in hdr))
    for c, r in res.items():
        for k in ("old_shared", "new_shared", "new_all"):
            print(f"{c:8s} {k:12s} {r[k]['n_pairs']:5d} " + " ".join(f"{r[k][h]:14d}" for h in hdr))
    print(path)


if __name__ == "__main__":
    main()
