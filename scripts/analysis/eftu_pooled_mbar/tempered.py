"""What the tempered replicas of a composite cell could add to the base-law estimate (plan A6 item 5).

1. Within-cell all-replica MBAR (every replica a state: its path weight log W_i from the recorded path sums plus
   its kernel and multithermal bias, final banks; ``composite_fes.rung_reduced_potentials``), weights for the
   unbiased law. Reported: the Kish ESS from replica 0 alone and from replicas 1..118, overall and inside each
   basin of the condition's reference plane; the share added by the tempered replicas.
2. The conditional lognormal model for replicas 1..3 (``h_i(s) = E_p[1/W_i | s] = exp(-m_i(s) + v_i(s)/2)``):
   on replica-0 samples (law p e^{-B(s)}, so paths given s follow p), per bias-CV bin the mean, variance and third
   cumulant of log W_i; the truncation error |k3|/6; and the conditional-independence check of log W_i against
   the plotted CVs given the bias bin (partial correlation and its largest within-bin |r|).

Final banks stand in for the moving biases (the within-cell numbers are an estimate of the ESS gain, not a
replacement estimator). Output: ``tempered/<cond>__<method>.json``.

Usage::

    python -m scripts.analysis.eftu_pooled_mbar.tempered --cell apo/composite_metad
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from scripts.analysis.eftu_pooled_mbar.cells import BURNIN, OUT
from scripts.analysis.eftu_pooled_mbar.run_pairs import DUMP_TO_ID

REF_PLANE = {"apo": "dom_1exm__sw1_1exm", "gdp": "dom_1exm__sw1_1exm", "gnp": "dom_1exm__sw1_1exm",
             "ternary": "dom_1exm__sw1_1exm", "aurodox": "dom_1exm__sw1_1exm"}


def kish(w: np.ndarray) -> float:
    return float(w.sum() ** 2 / max((w * w).sum(), 1e-300)) if w.size else 0.0


def main() -> None:
    from scripts.plot_ablation_5x11_system_fes import _shoot_fes
    from scripts.progress_report.composite_fes import rung_reduced_potentials
    from scripts.progress_report.convergence_basins import burnin_mask
    from tps_cofolding.evaluation.tps.mbar_states import joint_tempering_log_weight_from_sums_batch
    from tps_cofolding.evaluation.tps.oneopes_fes import filter_replica_samples
    from tps_cofolding.physics.mbar import mbar_log_weights, solve_mbar_free_energies

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cell", required=True)
    a = ap.parse_args()
    cond, method = a.cell.split("/")
    rec = json.loads((OUT / "cells" / f"{cond}__{method}__K10.json").read_text())
    gen = Path(rec["pin"]["generation"])
    dump = json.loads((gen / "all_replicas_cv_dump.json").read_text())
    names = [str(n) for n in (dump.get("stored_cv_names") or dump.get("dump_cvs") or [])]
    ladder = {int(r["replica_idx"]): r for r in (dump.get("replica_ladder") or [])}
    scale = np.array([float(ladder[k].get("bias_scale", 1.0) or 1.0) for k in sorted(ladder)])
    rows = filter_replica_samples(dump.get("samples") or [])
    scales_by = _shoot_fes().bias_scale_by_replica(dump)
    del dump
    rid = np.fromiter((int(r.replica_idx) for r in rows), dtype=np.int64, count=len(rows))
    step = np.fromiter((int(r.mc_step) for r in rows), dtype=np.int64, count=len(rows))
    keep = burnin_mask(step, rid, int(step.max()), BURNIN)
    rows = [r for r, k in zip(rows, keep) if k]
    rid, step = rid[keep], step[keep]
    cv = np.asarray([r.cv for r in rows], dtype=np.float64)
    t0 = time.time()
    u_kn, own_logw, _, _ = rung_reduced_potentials(gen / "rank_000" / "state.pt", rows, cv, rid, ladder, scale,
                                                   device="cpu")
    n_k = np.bincount(rid, minlength=u_kn.shape[0]).astype(np.float64)
    sol = solve_mbar_free_energies(u_kn, n_k, backend="numpy")
    lw = mbar_log_weights(u_kn, n_k, sol.free_energies, backend="numpy")
    w = np.exp(lw - lw.max())
    out = {"cell": a.cell, "generation": str(gen), "n_samples": int(rid.size), "n_replicas": int(u_kn.shape[0]),
           "mbar_converged": bool(sol.converged), "mbar_gradient_norm": float(sol.gradient_norm),
           "seconds": round(time.time() - t0, 1),
           "overall": {"ess_replica0": kish(w[rid == 0]), "ess_tempered": kish(w[rid > 0]), "ess_all": kish(w)}}
    out["overall"]["tempered_share_of_ess"] = out["overall"]["ess_tempered"] / max(out["overall"]["ess_all"], 1e-300)
    # basins of the reference plane (pooled atlas), on the dumped CVs every replica carries
    pid = REF_PLANE[cond]
    summ = json.loads((OUT / "pairs_v2" / cond / pid / "pair_summary.json").read_text())
    surf = np.load(OUT / "pairs_v2" / cond / pid / "surface_and_catalogs.npz")
    cx, cy = pid.split("__")
    raw = {v[0]: (k, v[1]) for k, v in DUMP_TO_ID.items()}
    x = cv[:, names.index(raw[cx][0])] * raw[cx][1]
    y = cv[:, names.index(raw[cy][0])] * raw[cy][1]
    dx, dy = float(surf["xe"][1] - surf["xe"][0]), float(surf["ye"][1] - surf["ye"][0])
    basins = []
    for b in summ["basins"]["states"]:
        inb = np.hypot((x - b["xy"][0]) / dx, (y - b["xy"][1]) / dy) <= 3.0
        e0, et = kish(w[inb & (rid == 0)]), kish(w[inb & (rid > 0)])
        ea = kish(w[inb])
        basins.append({"label": b["label"], "xy": b["xy"], "ess_replica0": e0, "ess_tempered": et, "ess_all": ea,
                       "tempered_share_of_ess": et / max(ea, 1e-300), "over_10_percent": et / max(ea, 1e-300) > 0.10})
    out["basins_ref_plane"] = {"pair": pid, "radius_bins": 3.0, "basins": basins}
    # conditional lognormal model for replicas 1..3 on replica-0 samples
    r0 = rid == 0
    s_bias = cv[r0][:, :2]
    qx = np.quantile(s_bias[:, 0], np.linspace(0, 1, 5))
    qy = np.quantile(s_bias[:, 1], np.linspace(0, 1, 5))
    bx = np.clip(np.searchsorted(qx, s_bias[:, 0], side="right") - 1, 0, 3)
    by = np.clip(np.searchsorted(qy, s_bias[:, 1], side="right") - 1, 0, 3)
    stats = {k: np.array([getattr(r, f) or 0.0 for r, z in zip(rows, r0) if z], dtype=np.float64)
             for k, f in (("e", "path_eps_quadratic"), ("l", "path_score_linear"), ("q", "path_score_quadratic"),
                          ("d", "path_noise_dof"))}
    plotted = {cid: cv[r0][:, names.index(rw)] * sc for rw, (cid, sc) in DUMP_TO_ID.items() if rw in names}
    lognormal = []
    for i in (1, 2, 3):
        g = float(ladder[i].get("gamma", 1.0))
        lwi = np.asarray(joint_tempering_log_weight_from_sums_batch(stats["e"], stats["l"], stats["q"], stats["d"],
                                                                    score_scale=g, noise_scale=1.0))
        per_bin, max_r = [], {}
        for ix in range(4):
            for iy in range(4):
                m = (bx == ix) & (by == iy)
                if m.sum() < 200:
                    continue
                v = lwi[m]
                k3 = float(np.mean((v - v.mean()) ** 3))
                per_bin.append({"bin": [ix, iy], "n": int(m.sum()), "mean": float(v.mean()), "var": float(v.var()),
                                "k3_over_6": abs(k3) / 6.0, "log_h": float(-v.mean() + v.var() / 2)})
                for cid, arr in plotted.items():
                    if cid in ("dom_1tui", "dom_1exm"):
                        continue
                    if np.std(arr[m]) > 0:
                        r = float(np.corrcoef(arr[m], v)[0, 1])
                        max_r[cid] = max(max_r.get(cid, 0.0), abs(r))
        lh = [b["log_h"] for b in per_bin]
        lognormal.append({"replica": i, "gamma": g, "n_bins": len(per_bin),
                          "max_k3_over_6": max(b["k3_over_6"] for b in per_bin),
                          "log_h_range_over_bins": float(max(lh) - min(lh)),
                          "max_within_bin_abs_corr_with_plotted_cv": max_r,
                          "passes_k3_rule": max(b["k3_over_6"] for b in per_bin) < 0.5,
                          "bins": per_bin})
    out["lognormal_replicas_1_3"] = lognormal
    out["note"] = ("final banks stand in for the moving biases; the tempered-share numbers estimate how much ESS the "
                   "tempered replicas would add for the base law, they are not the reported estimator")
    path = OUT / "tempered" / f"{cond}__{method}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("cell", "overall")}), flush=True)
    for b in basins:
        print(f"  {b['label']} {b['xy']}: tempered share of ESS {b['tempered_share_of_ess']:.3f}", flush=True)
    for L in lognormal:
        print(f"  replica {L['replica']}: max |k3|/6 {L['max_k3_over_6']:.3f}, log h range {L['log_h_range_over_bins']:.2f}, "
              f"max |r| {max(L['max_within_bin_abs_corr_with_plotted_cv'].values()) if L['max_within_bin_abs_corr_with_plotted_cv'] else None}",
              flush=True)


if __name__ == "__main__":
    main()
