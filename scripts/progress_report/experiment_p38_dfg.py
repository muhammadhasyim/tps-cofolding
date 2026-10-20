"""How often does the model put p38alpha in a DFG-out-like state? Every i.i.d. structure of the four p38alpha systems,
read on the distance from the CZ of Phe169 to the C-alpha of Lys53 (UniProt numbering; model = UniProt - 3). DFG-in
crystals put it at 14-17 A and the DFG-out 1KV2 at 9 A; below ``DFG_OUT_A`` a structure counts as DFG-out-like.

The experimental counterpart is a bound: type II (DFG-out) inhibitors associate with nonactivated p38alpha over
30-fold more slowly than type I inhibitors, "apparently due to low abundance of the DFG-out conformation" (Sullivan et
al. 2005, doi 10.1021/bi051714v); with equal intrinsic association rates under conformational selection, the
DFG-out population is below 1/30.

    python -m scripts.progress_report.experiment_p38_dfg
Writes outputs/analysis/experiment_check/p38_dfg.json.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[2]
OUT = _REPO / "outputs/analysis/experiment_check/p38_dfg.json"
TARGETS = ("p38_apo", "p38_gg5", "p38_sb2_gg5", "1a9u")
OFFSET = 3
DFG_OUT_A = 12.0
CHUNK = 8192


def main() -> None:
    from scripts.progress_report.render_paper_insets import LIVE, Terminal

    res = {"definition": f"d(Phe169 CZ, Lys53 CA) < {DFG_OUT_A} A", "targets": {},
           "experiment": {"bound_p_out": 1 / 30, "dF_kT_lower": math.log(29), "doi": "10.1021/bi051714v"}}
    for t in TARGETS:
        T = Terminal(LIVE / f"{t}/iid")
        idx = T.atom_index()
        prot = next(c for (c, r, a) in idx if a == "CA")
        cz = idx[(prot, 169 - OFFSET, "CZ")]
        ca = idx[(prot, 53 - OFFSET, "CA")]
        n = len(T.round)
        d = np.empty(n)
        for a in range(0, n, CHUNK):
            rows = np.arange(a, min(a + CHUNK, n))
            X = T.coords(rows)
            d[rows] = np.linalg.norm(X[:, cz] - X[:, ca], axis=1)
        k = int((d < DFG_OUT_A).sum())
        res["targets"][t] = {"n": int(n), "n_dfg_out": k, "fraction": k / n,
                             "dF_kT": (math.log((n - k) / k) if k else None),
                             "dF_kT_lower_95": (math.log(n / 3.0) if k == 0 else None),
                             "d_A_min_q01_50": [float(d.min()), float(np.percentile(d, 1)), float(np.median(d))]}
        print(t, res["targets"][t])
    OUT.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
