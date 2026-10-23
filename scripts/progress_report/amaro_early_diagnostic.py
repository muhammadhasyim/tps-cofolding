"""Early-round AMARO diagnostic of the composite (tempered) cells: NOT a production estimate.

The post-hoc AMARO pass (``scripts/eval_cvs_on_checkpoints.py``, ``<cell>/posthoc_cvs/step_*.npz``) scored the saved
structures of the first checkpoints only (rounds 250-1500). The production reading (``rung_fes.amaro_bands`` on the
page build) keeps only samples after each rung's 40% burn-in, which on cells now at 3,500-7,000 rounds drops every
one of them. This diagnostic reads the same files with no burn-in, so it describes the ladders in their first
rounds, while their biases were still being deposited. It does not change the production burn-in, the page, or the
paper's temperature figure.

Per cell and band of rungs (``rung_fes.N_BANDS``, rung 0 alone first): the configurational temperature
``T_conf = <|grad U|^2> / (k_B <laplacian U>)`` (``rung_fes._tconf``) of the scored structures

* ``bias_weighted``: each structure weighted by its rung's own recorded bias (``s_r V + V_mt``, path weight left out:
  the rung's tempered law, as in production), with a bootstrap over ``rung_fes.N_BLOCKS`` blocks of rounds;
* ``unweighted``: the structures as sampled (each band's biased ensemble).

Writes ``outputs/analysis/amaro_early_diagnostic/amaro_early.json``.

    PYTHONPATH=src:. python -m scripts.progress_report.amaro_early_diagnostic
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from scripts.progress_report import fes2d  # noqa: E402
from scripts.progress_report.rung_fes import SEED, amaro_bands, posthoc_amaro  # noqa: E402

OUT = _REPO / "outputs/analysis/amaro_early_diagnostic"
LIVE = _REPO / "outputs/ablation_5x11_af3"
#: Boltz-2 composite cells (the paper's); OpenFold3p/ConforNet cells belong to a separate study.
CELLS = [(t, m) for t in ("chignolin", "mek1", "1a9u", "kinase", "cryptic", "p38_apo", "p38_gg5", "p38_sb2_gg5")
         for m in ("composite_metad", "composite_explore")]


def rows_no_burnin(cell: Path, yaml_path: Path) -> dict | None:
    """``rung_fes.load_rows`` with no burn-in: every rung's samples and their bias-only log weights."""
    dump_path = fes2d._newest_cv_dump_json(cell) if cell.is_dir() else None
    if dump_path is None:
        return None
    p4 = fes2d._shoot_fes()
    dump = json.loads(dump_path.read_text(encoding="utf-8"))
    stored = [str(n) for n in (dump.get("stored_cv_names") or dump.get("dump_cvs") or [])]
    rows = fes2d.filter_replica_samples(dump.get("samples") or [])
    if not rows:
        return None
    logw = fes2d.reweight_log_weights_pooled(
        rows, burnin_fraction=0.0, kbt0=p4.KBT, policy="opes_global", tempering_mode=dump.get("tempering_mode"),
        bias_scale_by_replica=p4.bias_scale_by_replica(dump) or None)
    path_w = np.array([0.0 if r.log_path_weight is None else float(r.log_path_weight) for r in rows])
    lw = np.asarray(logw) - path_w
    ok = np.isfinite(lw)
    return {"names": stored, "lw": lw[ok], "cv_all": np.zeros((int(ok.sum()), 0)),
            "rid": np.array([r.replica_idx for r in rows], dtype=np.int64)[ok],
            "step": np.array([r.mc_step for r in rows], dtype=np.int64)[ok],
            "walker": np.array([r.walker_idx for r in rows], dtype=np.int64)[ok],
            "round": int(max(r.mc_step for r in rows)), "dump": str(dump_path)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.parse_args()
    out = {"what": "early-round diagnostic, no burn-in; not a production estimate (see module docstring)", "cells": {}}
    OUT.mkdir(parents=True, exist_ok=True)
    for t, m in CELLS:
        cell = LIVE / t / m
        files = sorted((cell / "posthoc_cvs").glob("step_*.npz"))
        if not files:
            out["cells"][f"{t}/{m}"] = {"posthoc": "none"}
            print(f"{t}/{m}: no post-hoc AMARO files", flush=True)
            continue
        d = rows_no_burnin(cell, fes2d.campaign_yaml_for(t, m))
        if d is None:
            continue
        n_rungs = int(d["rid"].max()) + 1
        extra = posthoc_amaro(cell, d)
        rec = {"cell_round": d["round"], "n_rungs": n_rungs, "posthoc_files": [f.name for f in files], "dump": d["dump"]}
        if extra is None:
            rec["note"] = "fewer than 30 scored structures matched a dump row"
        else:
            rec["rounds_scored"] = [int(extra["step"].min()), int(extra["step"].max())]
            rec["n_scored"] = int(len(extra["lw"]))
            rng = np.random.default_rng([SEED, len(t), len(m), n_rungs])
            for key, ex in (("bias_weighted", extra), ("unweighted", {**extra, "lw": np.zeros_like(extra["lw"])})):
                bands = amaro_bands(d, n_rungs, ex, rng) or []
                rec[key] = [{k: v for k, v in b.items() if k != "boot"} for b in bands]
            b0 = [b for b in rec["bias_weighted"] if b["rungs"] == [0, 0]]
            hot = rec["bias_weighted"][-1] if rec["bias_weighted"] else None
            if b0 and hot:
                rec["hot_over_rung0"] = round(hot["t"] / b0[0]["t"], 4)
        out["cells"][f"{t}/{m}"] = rec
        print(f"{t}/{m}: " + json.dumps({k: v for k, v in rec.items() if k not in ("dump", "posthoc_files")}), flush=True)
    (OUT / "amaro_early.json").write_text(json.dumps(out, indent=1))
    print(f"wrote {OUT / 'amaro_early.json'}")


if __name__ == "__main__":
    main()
