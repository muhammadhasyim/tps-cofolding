"""Chignolin's landscape with the Tyr2-Trp9 ring distance as a coordinate (10 Nov 2026), by the paper's own state
analysis: the samples and weights of the five cells (``ring_coordinate.py``) on the plane (Asp3 N-Gly7 O, ring
distance), every method on its own surface, then the consensus (states that two methods hold, or the strict i.i.d.
reading), strings and transition states, exactly as ``landscape_states analyze`` does for the paper's planes.

The outputs go to their own folder (``outputs/analysis/chignolin_ring_20261110/landscape``), not to
``landscape_states``, under the target name ``chignolin_ring``.

    PYTHONPATH=src:. nice pixi run python scripts/paper/chignolin_states/ring_landscape.py cache analyze
"""
import sys

import numpy as np

from scripts.paper import landscape_consensus as LC
from scripts.paper import landscape_states_analysis as A
from scripts.paper.chignolin_states.ring_coordinate import METHODS, OUT as RING

LAND = RING / "landscape"
T = "chignolin_ring"
CVS = ("N3_O7", "ring_dist", "N3_O8", "O1_N9", "phi6", "phi7", "psi7", "same_side", "e2e_ca", "n_clash")
NAMES = ("d_asp3n_gly7o", "ring_dist", "d_asp3n_thr8o", "d_gly1o_trp9n", "phi6", "phi7", "psi7", "same_side", "e2e_ca", "n_clash")


def cache() -> None:
    (LAND / "cells").mkdir(parents=True, exist_ok=True)
    for m in METHODS:
        z = np.load(RING / f"samples_{m}.npz")
        ok = np.isfinite(z["lw"])  # the rows of the paper's cell cache (burn-in removed; rounds with coordinates)
        np.savez(LAND / "cells" / f"{T}__{m}.npz", cv=np.column_stack([z[k] for k in CVS])[ok].astype(np.float32),
                 lw=z["lw"][ok], step=z["step"][ok], walker=z["walker"][ok], names=np.array(NAMES), cv_x="d_asp3n_gly7o",
                 cv_y="ring_dist", estimator=str(z["estimator"]), cell=m)
        print(m, int(ok.sum()), "rows", flush=True)


def analyze() -> None:
    A.OUT = LC.OUT = LAND  # the analysis and the consensus read and write under this folder
    for view, pre in (("full", ""), ("core", "_core")):
        A.analyze(T, tag=f"{pre}_pooled", view=view)
        for m in METHODS:
            if m == "iid":
                A.analyze(T, only=("iid",), tag=f"{pre}_m_iid", min_ess=0.3, min_state_ess=3.0, view=view)
            else:
                A.analyze(T, only=(m,), tag=f"{pre}_m_{m}", view=view)
    LC.consensus(T, scope="_full")
    LC.consensus(T, scope="_core")
    LC.merge_scopes(T)


if __name__ == "__main__":
    for stage in sys.argv[1:]:
        {"cache": cache, "analyze": analyze}[stage]()
