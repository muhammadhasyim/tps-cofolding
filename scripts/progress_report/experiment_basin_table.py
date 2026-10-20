"""Part B2: each basin or region of the model against the crystal states, per method.

From the accumulators of ``experiment_ensembles``: the reweighted population of every label, the number of kept rows
in it, and the weighted q10, median and q90 of the C-alpha RMSD over the target's measured region to each crystal
state (superposed on the core; read from the stored histograms, 0.05 A bins, so quantiles are good to a bin).

    python -m scripts.progress_report.experiment_basin_table [--targets cryptic kinase]
Writes outputs/analysis/experiment_check/basin_table.json and prints the table.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[2]
ENS = _REPO / "outputs/analysis/experiment_check/ensembles"
OUT = _REPO / "outputs/analysis/experiment_check/basin_table.json"
METHODS = ["iid", "opes_metad", "opes_explore", "composite_metad", "composite_explore"]


def quantiles(h: np.ndarray, edges: np.ndarray, qs=(0.1, 0.5, 0.9)) -> list[float | None]:
    tot = h.sum()
    if tot <= 0:
        return [None] * len(qs)
    c = np.cumsum(h) / tot
    out = []
    for q in qs:
        i = int(np.searchsorted(c, q))
        i = min(i, len(h) - 1)
        lo = c[i - 1] if i > 0 else 0.0
        frac = (q - lo) / (c[i] - lo) if c[i] > lo else 0.5
        out.append(float(edges[i] + frac * (edges[i + 1] - edges[i])))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--targets", nargs="+", default=["cryptic", "kinase"])
    a = ap.parse_args()
    res = {}
    for t in a.targets:
        res[t] = {}
        for m in METHODS:
            f = ENS / f"{t}__{m}.npz"
            if not f.is_file():
                continue
            z = np.load(f)
            meta = json.loads(f.with_suffix(".json").read_text())
            labels = [str(x) for x in z["labels"]]
            edges = z["rmsd_bins"]
            states = [k[2:] for k in z.files if k.startswith("H_")]
            cell = {"estimator": meta["info"]["estimator"], "n_kept": meta["n_kept"], "kish_ess": meta["kish_ess"],
                    "labels": {}}
            for i, lab in enumerate(labels):
                rec = {"pop": meta["pop"][lab], "n_rows": meta["n_rows"][lab],
                       "dF_kT": float(-np.log(meta["pop"][lab])) if meta["pop"][lab] > 0 else None}
                for s in states:
                    rec[f"rmsd_{s}_q10_50_90_A"] = quantiles(z[f"H_{s}"][i], edges)
                cell["labels"][lab] = rec
            res[t][m] = cell
    OUT.write_text(json.dumps(res, indent=1))
    for t, cells in res.items():
        print(f"== {t}")
        for m, c in cells.items():
            for lab, r in c["labels"].items():
                if lab == "all":
                    continue
                qs = "  ".join(f"{k[5:9]} " + "/".join("-" if x is None else f"{x:.1f}" for x in v)
                               for k, v in r.items() if k.startswith("rmsd_"))
                df = "-" if r["dF_kT"] is None else f"{r['dF_kT']:.1f}"
                print(f"  {m:18s} {lab:18s} n={r['n_rows']:>7d} pop={r['pop']:.2e} dF={df:>5s}  {qs}")


if __name__ == "__main__":
    main()
