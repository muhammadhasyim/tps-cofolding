#!/usr/bin/env python
"""States and transition states of the model's landscape -ln p, on the pooled surface of every sampling method.

Stages:

``cache``    every cell of a target (i.i.d., OPES MetaD/Explore, Composite MetaD/Explore, and for 1a9u the OPES runs
             without the occupancy freeze) with the paper's weights (``experiment_ensembles.load_cell``: uniform for
             i.i.d., pre-deposit SNIS or epoch MBAR for OPES, the untempered replica of a ladder, campaign burn-in),
             saved as ``cells/{target}__{method}.npz`` (CVs, log-weights, round, walker), so the slow MBAR replays run
             once.
``analyze``  the pooled surface and its states (see ``analyze`` below), the diagnostic figure and the table.

    python -m scripts.paper.landscape_states cache --targets mek1 kinase
    python -m scripts.paper.landscape_states analyze --targets mek1
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "outputs/analysis/landscape_states"
NOFREEZE = REPO / "outputs/ablation_5x11_af3_nofreeze"
TARGETS = ("chignolin", "mek1", "kinase", "cryptic", "1a9u", "p38_gg5", "p38_sb2_gg5", "p38_apo")
METHODS = ("iid", "opes_metad", "opes_explore", "composite_metad", "composite_explore")
EXTRA = {"1a9u": ("opes_metad_nofreeze", "opes_explore_nofreeze")}


def log(msg: str) -> None:
    print(time.strftime("[%H:%M:%S] ") + msg, flush=True)


def cache_cell(target: str, method: str) -> Path | None:
    from scripts.progress_report.experiment_ensembles import load_cell

    path = OUT / "cells" / f"{target}__{method}.npz"
    if path.is_file():
        snapshot = os.environ.get("TPS_FES_SNAPSHOT")
        if not snapshot:
            return path
        root = "ablation_5x11_af3_nofreeze" if method.endswith("_nofreeze") else "ablation_5x11_af3"
        base_method = method.removesuffix("_nofreeze")
        rec = json.loads(Path(snapshot).read_text())["cells"].get(str((REPO / "outputs" / root / target / base_method).resolve()))
        with np.load(path) as old:
            if rec and int(old["step"].max()) == rec["dump_step"]:
                return path
    base, cell = method, None
    if method.endswith("_nofreeze"):
        base, cell = method[: -len("_nofreeze")], NOFREEZE / target / method[: -len("_nofreeze")]
    t0 = time.time()
    d = load_cell(target, base, True, cell=cell)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, cv=d["cv"].astype(np.float32), lw=d["lw"], step=d["step"], walker=d["walker"],
             names=np.array(d["names"]), cv_x=d["T"]["cv_x"], cv_y=d["T"]["cv_y"],
             estimator=json.dumps(d["info"].get("estimator")), cell=str(d["cell"]))
    log(f"cached {target}/{method}: {len(d['lw'])} rows, estimator {d['info'].get('estimator')}, {time.time() - t0:.0f} s")
    return path


#: Runs N' Poses complexes: the exact-SuCOS cells (the only ones that store the paper's memorization score), read with the
#: progress page's loader (``rnp_fes._load``: training-pose SuCOS ``sucos_shape_pocket_qcov`` x ligand RMSD to crystal).
RNP_ROOT = Path("/scratch/mh7373/tps-cofolding/outputs/rnp_duality_af3_exact")
RNP_TARGETS = ("rnp_8a3a_kyr", "rnp_8c3u_t9c", "rnp_8cjg_uv3")


def cache_rnp(name: str) -> Path | None:
    from scripts.progress_report import rnp_fes

    cell = RNP_ROOT / name / "composite_metad"
    path = OUT / "cells" / f"{name}__composite_metad.npz"
    d = rnp_fes._load(cell, name)
    if d is None:
        log(f"FAILED {name}: no dump")
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    lw = np.log(d["w"])
    np.savez(path, cv=d["cv"].astype(np.float32), lw=lw, step=d["step"], walker=np.zeros(len(lw), dtype=np.int64),
             names=np.array([d["cv_x"], d["cv_y"]]), cv_x=d["cv_x"], cv_y=d["cv_y"],
             estimator=json.dumps("snis (rnp_fes)"), cell=str(cell))
    log(f"cached {name}/composite_metad: {len(lw)} rows, ESS {d['ess']:.0f}, last round {int(d['step'].max())}")
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["cache", "analyze"])
    ap.add_argument("--targets", nargs="+", default=list(TARGETS))
    a = ap.parse_args()
    for t in a.targets:
        if a.stage == "cache" and t in RNP_TARGETS:
            cache_rnp(t)
        elif a.stage == "cache":
            for m in METHODS + EXTRA.get(t, ()):
                if f"{m}_nofreeze" in EXTRA.get(t, ()):
                    continue  # the paper replaced the prematurely frozen OPES cells
                try:
                    cache_cell(t, m)
                except Exception as exc:  # noqa: BLE001 - a missing dump must not stop the others
                    log(f"FAILED {t}/{m}: {type(exc).__name__}: {exc}")
        else:
            from scripts.paper.landscape_states_analysis import analyze

            # two scales: the full extent (far-out states) and the core view (the bulk at the grid's full resolution,
            # where narrow basins would otherwise be smoothed away). On each: the pooled surface, then every method on
            # its own surface (the i.i.d. cell with the support of a single draw, since its rare regions hold few but
            # unbiased samples), then the consensus; finally the two scales are merged
            for view, pre in (("full", ""), ("core", "_core")):
                analyze(t, tag=f"{pre}_pooled", view=view)
                for p in sorted((OUT / "cells").glob(f"{t}__*.npz")):
                    if p.with_name(p.stem + "_nofreeze.npz").exists():
                        continue
                    m = p.stem.split("__", 1)[1]
                    if m == "iid":
                        analyze(t, only=("iid",), tag=f"{pre}_m_iid", min_ess=0.3, min_state_ess=3.0, view=view)
                    else:
                        analyze(t, only=(m,), tag=f"{pre}_m_{m}", view=view)
            from scripts.paper.landscape_consensus import consensus, merge_scopes

            consensus(t, scope="_full")
            consensus(t, scope="_core")
            merge_scopes(t)


if __name__ == "__main__":
    main()
