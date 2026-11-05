"""Plane labels that complete the ``pairs_v6`` catalogues, keeping its basins, saddles, strings and 1-unit merge floor.

Reads the ``basin_audit`` minima and writes ``<OUT>/labels_v7/<cond>/<pair>.json`` with two lists:

* ``added_unresolved``: minima the 9x9 rim test of ``unresolved_minima`` or the rejection reasons left without a label.
  Depth is the merge-tree persistence (a detached island has no finite rim, so its depth is null), at least
  ``max(1, 3 bootstrap_err)``, with >= 10 raw samples in the 5x5 neighbourhood and a closed rim. Population unresolved.
* ``shallow_wells``: resolved minima turned down only by the merge floor, with persistence >= ``max(0.5, 3 bootstrap_err)``
  and Kish ESS >= 50, whose samples sit in a state catalogued on another plane. That plane must separate them: at least half
  of their pooled weight lies in the core of its state T (watershed region within 1.5 units of T), and under 20 % of the
  weight near the lowest state of the well's own plane does. A shallow well is the known state seen on a plane that
  resolves it less well; it is not a new basin and adds no string or saddle.

Artefact planes are skipped. Writes ``<OUT>/labels_v7/summary.json``. Reads only.

    python -m scripts.analysis.eftu_pooled_mbar.labels_v7 --cond gdp
"""
from __future__ import annotations

import argparse
import json
import math

import numpy as np

from scripts.analysis.eftu_pooled_mbar.amber_frames import artefact_plane
from scripts.analysis.eftu_pooled_mbar.cells import CONDS, OUT
from scripts.analysis.eftu_pooled_mbar.run_pairs import pooled_cell

CORE_UNITS = 1.5
NEAR_BINS = 1.5
MIN_SHARE = 0.5
MAX_PARENT_SHARE = 0.2
MIN_SAMPLES = 10
MIN_ESS = 50.0
SHALLOW_FLOOR = 0.5


def added_unresolved_row(r: dict) -> dict | None:
    """The label of an audited minimum, or None if the rule leaves it out."""
    stat = r["stat_err"] or 0.0
    if r["cls"] not in ("rejected", "unseen") or r["why_class"] == "depth" or r["open"] or r["n5"] < MIN_SAMPLES - 1e-6:
        return None
    if r["persistence"] < max(1.0, 3.0 * stat):
        return None
    return {"xy": r["xy"], "F_unmasked": round(r["F"], 2), "stat_err": round(stat, 2),
            "depth": None if math.isinf(r["persistence"]) else round(r["persistence"], 2),
            "n_samples_5x5": int(round(r["n5"])), "label": "explored basin, population unresolved", "source": "basin_audit"}


def is_shallow_candidate(r: dict) -> bool:
    stat = r["stat_err"] or 0.0
    return (r["cls"] == "rejected" and r["why_class"] == "depth" and r["in_sup"] and r["ess"] >= MIN_ESS
            and not r["open"] and r["persistence"] >= max(SHALLOW_FLOOR, 3.0 * stat))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cond", nargs="*", default=list(CONDS))
    ap.add_argument("--root", default="pairs_v6")
    ap.add_argument("--audit", default="basin_audit")
    ap.add_argument("--out", default="labels_v7")
    a = ap.parse_args()
    minima = [json.loads(line) for line in (OUT / a.audit / "minima.jsonl").read_text().splitlines()]
    summary_path = OUT / a.out / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.is_file() else {}
    for c in a.cond:
        cell = pooled_cell(c)
        w = cell["weights_norm"]
        planes = {}
        for f in sorted((OUT / a.root / c).glob("*/pair_summary.json")):
            s = json.loads(f.read_text())
            cx, cy = s["cv_x"]["cv_id"], s["cv_y"]["cv_id"]
            if artefact_plane(cx, cy) or cx not in cell or cy not in cell:
                continue
            z = np.load(f.parent / "surface_and_catalogs.npz")
            u = np.load(f.parent / "uncertainty_components.npz")
            xe, ye, x, y = z["xe"], z["ye"], cell[cx], cell[cy]
            inside = np.isfinite(x) & np.isfinite(y) & (x >= xe[0]) & (x < xe[-1]) & (y >= ye[0]) & (y < ye[-1])
            ix = np.clip(np.searchsorted(xe, x, side="right") - 1, 0, len(xe) - 2)
            iy = np.clip(np.searchsorted(ye, y, side="right") - 1, 0, len(ye) - 2)
            F = np.asarray(u["F_unmasked"], dtype=np.float64)
            lab = np.asarray(z["watershed_labels"])
            core = np.zeros(F.shape, dtype=np.int16)
            for st in s["basins"]["states"]:
                core[(lab == st["id"]) & np.isfinite(F) & (F <= st["F"] + float(np.nanmin(F)) + CORE_UNITS)] = st["id"]
            planes[f.parent.name] = dict(ix=ix, iy=iy, inside=inside, core=np.where(inside, core[ix, iy], 0).astype(np.int16),
                                         states=s["basins"]["states"])

        def near(name: str, b) -> np.ndarray:
            p = planes[name]
            return np.flatnonzero(p["inside"] & (np.hypot(p["ix"] - b[0], p["iy"] - b[1]) <= NEAR_BINS))

        out_dir = OUT / a.out / c
        out_dir.mkdir(parents=True, exist_ok=True)
        counts = dict(n_planes=len(planes), added_unresolved=0, shallow_wells=0, shallow_without_separate_state=0,
                      planes_with_shallow=0, open_rim_left_out=0)
        for name, p in planes.items():
            rows = [r for r in minima if r["cond"] == c and r["pair"] == name]
            added = [lab for r in rows if (lab := added_unresolved_row(r)) is not None]
            counts["open_rim_left_out"] += sum(r["cls"] in ("rejected", "unseen") and r["open"] and r["n5"] >= MIN_SAMPLES
                                               and r["why_class"] != "depth" and r["persistence"] >= max(1.0, 3.0 * (r["stat_err"] or 0.0))
                                               for r in rows)
            shallow = []
            for r in filter(is_shallow_candidate, rows):
                lowest = min(p["states"], key=lambda st: st["F"])
                A, D = near(name, r["bin"]), near(name, lowest["bin"])
                wa, wd = max(w[A].sum(), 1e-300), max(w[D].sum(), 1e-300)
                matches = []
                for other, q in planes.items():
                    if other == name:
                        continue
                    va, vd = q["core"][A], q["core"][D]
                    for st in q["states"]:
                        share = float(w[A][va == st["id"]].sum() / wa)
                        parent = float(w[D][vd == st["id"]].sum() / wd)
                        if share >= MIN_SHARE and parent < MAX_PARENT_SHARE:
                            matches.append(dict(pair=other, state=st["label"], xy=st["xy"], F=st["F"], share=round(share, 3),
                                                parent_share=round(parent, 3)))
                if not matches:
                    counts["shallow_without_separate_state"] += 1
                    continue
                best = max(matches, key=lambda m: m["share"] - m["parent_share"])
                shallow.append({"xy": r["xy"], "F": round(r["F"], 2), "depth": round(r["persistence"], 2), "ess": int(r["ess"]),
                                "stat_err": round(r["stat_err"] or 0.0, 3), "same_state_as": best, "n_separating_planes": len({m["pair"] for m in matches})})
            (out_dir / f"{name}.json").write_text(json.dumps({"added_unresolved": added, "shallow_wells": shallow}, indent=1))
            counts["added_unresolved"] += len(added)
            counts["shallow_wells"] += len(shallow)
            counts["planes_with_shallow"] += bool(shallow)
        summary[c] = counts
        summary_path.write_text(json.dumps(summary, indent=1))
        print(c, counts, flush=True)


if __name__ == "__main__":
    main()
