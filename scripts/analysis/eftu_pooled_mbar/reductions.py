"""Covariance of the pooled f_k and the two reductions of plan A6 item 2.

1. ``pooled/<cond>__K10__cov.npz``: the asymptotic covariance ``Theta`` of the pooled f_k
   (``mbar_free_energy_covariance`` on the stored float32 ``u_kn``) and the standard error of every difference.
2. i.i.d. only: MBAR on the i.i.d. rows alone (u = 0) must give uniform weights.
3. One OPES cell: MBAR on that cell's rows and states taken from the pooled ``u_kn`` must reproduce the per-cell
   weights of the repository estimator (``mbar_weights.opes_epoch_table`` + ``solve_selected_states``) on the same
   kept rows; reported as the largest |difference| of normalised log weights.

Output: ``diagnostics/<cond>__reductions.json``.

Usage::

    python -m scripts.analysis.eftu_pooled_mbar.reductions --cond apo [--opes-cell opes_metad]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.analysis.eftu_pooled_mbar.cells import BURNIN, OUT


def _norm(lw: np.ndarray) -> np.ndarray:
    m = lw.max()
    return lw - (m + np.log(np.exp(lw - m).sum()))


def main() -> None:
    from scripts.progress_report.convergence_basins import burnin_mask
    from scripts.progress_report.mbar_weights import opes_epoch_table
    from tps_cofolding.evaluation.tps.epoch_mbar import solve_selected_states
    from tps_cofolding.evaluation.tps.oneopes_fes import filter_replica_samples
    from tps_cofolding.physics.mbar import (
        mbar_free_energy_covariance,
        mbar_log_weights,
        solve_mbar_free_energies,
    )

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cond", required=True)
    ap.add_argument("--opes-cell", default="opes_metad")
    a = ap.parse_args()
    z = np.load(OUT / "pooled" / f"{a.cond}__K10.npz")
    u = np.load(OUT / "pooled" / f"{a.cond}__K10__u_kn.npy", mmap_mode="r")
    rec = json.loads((OUT / "pooled" / f"{a.cond}__K10.json").read_text())
    f_k, n_k, methods, method = z["f_k"], z["n_k"], [str(m) for m in z["methods"]], z["method"]
    state = z["state"]
    out: dict = {"cond": a.cond}

    # 1. covariance
    u64 = np.asarray(u, dtype=np.float64)
    theta = mbar_free_energy_covariance(u64, n_k, f_k)
    d = np.diagonal(theta)
    se = np.sqrt(np.clip(d[:, None] + d[None, :] - 2.0 * theta, 0.0, None))
    np.savez(OUT / "pooled" / f"{a.cond}__K10__cov.npz", theta=theta, se_diff=se, f_k=f_k, n_k=n_k)
    out["covariance"] = {"max_se_vs_iid": float(se[0].max()), "median_se_vs_iid": float(np.median(se[0][1:]))}

    # 2. i.i.d. only
    iid = method == methods.index("iid")
    lw_iid = _norm(mbar_log_weights(np.zeros((1, int(iid.sum()))), np.array([float(iid.sum())]), np.zeros(1)))
    out["iid_only"] = {"n": int(iid.sum()), "max_abs_dev_from_uniform": float(np.abs(lw_iid + np.log(iid.sum())).max())}

    # 3. one OPES cell: pooled u restricted vs the repository per-cell estimator
    mi = methods.index(a.opes_cell)
    sel = method == mi
    ks = np.unique(state[sel])
    sub = solve_mbar_free_energies(u64[np.ix_(ks, np.flatnonzero(sel))], np.array([(state[sel] == k).sum() for k in ks],
                                   dtype=np.float64), backend="numpy")
    lw_mine = _norm(mbar_log_weights(u64[np.ix_(ks, np.flatnonzero(sel))],
                                     np.array([(state[sel] == k).sum() for k in ks], dtype=np.float64),
                                     sub.free_energies, backend="numpy"))
    del u64
    cell_rec = json.loads((OUT / "cells" / f"{a.cond}__{a.opes_cell}__K10.json").read_text())
    gen = Path(cell_rec["pin"]["generation"])
    dump_path = gen / "all_replicas_cv_dump.json"
    dump = json.loads(dump_path.read_text())
    rows = [r for r in filter_replica_samples(dump.get("samples") or []) if int(r.replica_idx) == 0]
    del dump
    table, why = opes_epoch_table(rows, dump_path=dump_path, cell_dir=Path(cell_rec["pin"]["cell"]),
                                  bias_scale=np.ones(len(rows)), n_epochs=10)
    if table is None:
        out["single_opes_cell"] = {"cell": a.opes_cell, "error": why}
    else:
        step = np.fromiter((int(r.mc_step) for r in rows), dtype=np.int64, count=len(rows))
        walker = np.fromiter((int(r.walker_idx) for r in rows), dtype=np.int64, count=len(rows))
        keep = burnin_mask(step, np.zeros_like(step), int(step.max()), BURNIN)
        res = solve_selected_states(table.state_of_sample, table.u_rows, keep)
        lw_repo = _norm(np.asarray(res.log_weights, dtype=np.float64))
        key_repo = {(int(s), int(w)): i for i, (s, w) in enumerate(zip(step[keep], walker[keep]))}
        idx = np.array([key_repo.get((int(s), int(w)), -1) for s, w in zip(z["step"][sel], z["walker"][sel])])
        ok = idx >= 0
        diff = lw_mine[ok] - lw_repo[idx[ok]]
        out["single_opes_cell"] = {
            "cell": a.opes_cell, "n_pooled_rows": int(sel.sum()), "n_repo_kept": int(keep.sum()),
            "n_matched": int(ok.sum()), "repo_states": table.labels, "n_pooled_states": int(ks.size),
            "max_abs_diff_log_w": float(np.abs(diff - diff.mean()).max()),
            "mean_offset": float(diff.mean()),
        }
    out["pooled_converged"] = rec.get("converged", rec.get("mbar", {}).get("converged"))
    p = OUT / "diagnostics" / f"{a.cond}__reductions.json"
    p.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1), flush=True)


if __name__ == "__main__":
    main()
