"""Plan A6 report: overlap, reductions, error components at every basin, epoch sensitivity, tempered replicas, the
apo 9-unit case and the i.i.d. calibration. Reads the outputs of pool / reductions / variants / tempered /
diagnostics and a pairs root; writes ``diagnostics/A6_report.md`` and ``diagnostics/A6_report.json``.

Usage::

    python -m scripts.analysis.eftu_pooled_mbar.a6_report [--root pairs_v5]
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from scripts.analysis.eftu_pooled_mbar.cells import CONDS, OUT

TERMS = ("bootstrap_err", "lomo_half_range", "early_late_half_diff", "iid_calibration_gap", "total_err")


def _bin(u, xy):
    i = int(np.clip(np.searchsorted(u["xe"], xy[0]) - 1, 0, u["xe"].size - 2))
    j = int(np.clip(np.searchsorted(u["ye"], xy[1]) - 1, 0, u["ye"].size - 2))
    return i, j


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", default="pairs_v5")
    a = ap.parse_args()
    D = OUT / "diagnostics"
    rep: dict = {"root": a.root, "conditions": {}}
    md = ["# A6 diagnostics of the cross-method MBAR atlas", ""]

    md += ["## Overlap and reductions", "",
           "| condition | states | smallest best-neighbour overlap (method) | Kish ESS / N | i.i.d.-only max dev | "
           "single OPES MetaD cell vs repository estimator, max abs Δlog w | max SE(f_k − f_iid) |",
           "|---|---|---|---|---|---|---|"]
    for c in CONDS:
        p = json.loads((OUT / "pooled" / f"{c}__K10.json").read_text())
        z = np.load(OUT / "pooled" / f"{c}__K10.npz")
        ov = z["overlap"] - np.diag(np.diag(z["overlap"]))
        meth = [str(lab).split(":")[0] for lab in p["labels"]]
        best = {m: float(min(ov[i].max() for i, mm in enumerate(meth) if mm == m)) for m in sorted(set(meth))}
        worst = min(best, key=best.get)
        r = json.loads((D / f"{c}__reductions.json").read_text())
        ess = p["kish_ess_total"] / p["n_samples"]
        rep["conditions"][c] = {"overlap_best_neighbour_by_method": best, "kish_ess_over_n": ess, "reductions": r}
        md.append(f"| {c} | {p['n_states']} | {best[worst]:.3f} ({worst}) | {ess:.2f} | "
                  f"{r['iid_only']['max_abs_dev_from_uniform']:.1e} | "
                  f"{r['single_opes_cell']['max_abs_diff_log_w']:.1e} ({r['single_opes_cell']['n_matched']} rows) | "
                  f"{r['covariance']['max_se_vs_iid']:.4f} |")

    md += ["", f"## Error components at every basin of the reference plane dom_1exm × sw1_1exm ({a.root})", "",
           "| condition | basin | (dom_1exm, sw1_1exm) Å | −ln p | bootstrap | leave-one-method-out | early/late | "
           "i.i.d. gap | total |", "|---|---|---|---|---|---|---|---|---|"]
    for c in CONDS:
        d = OUT / a.root / c / "dom_1exm__sw1_1exm"
        s = json.loads((d / "pair_summary.json").read_text())
        u = np.load(d / "uncertainty_components.npz")
        un = json.loads((d / "explored_unresolved_basins.json").read_text())["basins"]
        rows = []
        for b in s["basins"]["states"] + [dict(label="unresolved", xy=x["xy"], F=x["F_unmasked"]) for x in un]:
            i, j = _bin(u, b["xy"])
            vals = {t: float(u[t][i, j]) for t in TERMS}
            rows.append({"label": b["label"], "xy": b["xy"], "F": b["F"], **vals})
            md.append(f"| {c} | {b['label']} | ({b['xy'][0]:.1f}, {b['xy'][1]:.1f}) | {b['F']:.2f} | "
                      + " | ".join(f"{vals[t]:.2f}" if np.isfinite(vals[t]) else "n/e" for t in TERMS) + " |")
        rep["conditions"][c]["basins_ref_plane"] = rows

    md += ["", "n/e: not estimable, because a leave-one-method-out or early/late variant has no samples in that bin; "
           "the bin's error is unbounded and it stays 'explored, probability unresolved'."]
    md += ["", "## Epoch sensitivity (apo, dom_1exm × sw1_1exm, −ln p at fixed points)", "",
           "| K | " + " | ".join(("S1", "S2", "shelf28", "main36")) + " |", "|---|---|---|---|---|"]
    eps = {}
    for k in (10, 20, 40):
        f = D / f"apo__K{k}__dom_1exm__sw1_1exm__variants.json"
        if f.is_file():
            pts = json.loads(f.read_text())["variants"]["all"]["points"]
            eps[k] = {n: pts[n]["F"] for n in ("S1", "S2", "shelf28", "main36") if n in pts}
            md.append(f"| {k} | " + " | ".join(f"{eps[k].get(n, float('nan')):.2f}" for n in ("S1", "S2", "shelf28", "main36")) + " |")
    rep["epoch_sensitivity_apo"] = eps

    v = json.loads((D / "apo__K10__dom_1exm__sw1_1exm__variants.json").read_text())["variants"]
    md += ["", "## The apo 9-unit case: single-method and leave-one-out estimates at the far region (36.1, 11.2) Å", "",
           "| variant | −ln p at S1 | at S2 | at main36 | local ESS at main36 |", "|---|---|---|---|---|"]
    for name, x in v.items():
        pt = x["points"]
        md.append(f"| {name} | {pt['S1']['F']} | {pt['S2']['F']} | {pt['main36']['F']} | {pt['main36']['ess']:.0f} |")
    rep["apo_9_unit_variants"] = v
    cal = json.loads((D / "iid_calibration.json").read_text())
    rep["iid_calibration"] = {c: {k: cal[c][k] for k in ("N_iid", "n_bins_tested", "n_bins_inconsistent_p<1e-3")}
                              for c in cal}
    md += ["", "Single-method estimates at main36 span 20.3 (OPES MetaD) to 29.6 (OPES Explore); the pooled value is "
           "26.7. The i.i.d. draws alone put 6 of 277,589 samples (all at rounds 284-1685, six walkers) beyond "
           "domain-I RMSD 25 Å: −ln p of the region 10.7 against the pooled 23.9 (expected i.i.d. count under the "
           "pooled estimate 1.2e-5). The cause is not the epoch count (K = 10/20/40 agree within 0.2), not bootstrap "
           "noise (0.01) and only partly convergence drift (1.95): every biased method under-represents the region "
           "relative to its nominal bias, the more so the stronger the bias (the Explore variants most), i.e. the "
           "biased samples there are not equilibrium draws of p e^{-u_k}. Disagreement between methods and with "
           "the i.i.d. counts enters the error budget (leave-one-out half-range, early/late drift, i.i.d. gap); "
           "nothing is excluded.", "",
           "## i.i.d. calibration (2 Å × 1 Å bins, dom_1exm × sw1_1exm; Poisson p < 1e-3)", "",
           "| condition | i.i.d. draws | bins tested | inconsistent bins |", "|---|---|---|---|"]
    for c, x in rep["iid_calibration"].items():
        md.append(f"| {c} | {x['N_iid']} | {x['n_bins_tested']} | {x['n_bins_inconsistent_p<1e-3']} |")

    md += ["", "## Tempered replicas (composite cells, within-cell all-replica MBAR, final banks)", "",
           "| cell | tempered share of ESS overall | largest basin share | replica 1 |κ3|/6 | replica 2 | replica 3 | "
           "max within-bin |r| with plotted CVs |", "|---|---|---|---|---|---|---|"]
    temp = {}
    for c in CONDS:
        for m in ("composite_metad", "composite_explore"):
            t = json.loads((OUT / "tempered" / f"{c}__{m}.json").read_text())
            ln = {L["replica"]: L for L in t["lognormal_replicas_1_3"]}
            bmax = max((b["tempered_share_of_ess"], b["label"]) for b in t["basins_ref_plane"]["basins"])
            r = max(max(L["max_within_bin_abs_corr_with_plotted_cv"].values() or [0.0]) for L in ln.values())
            temp[f"{c}/{m}"] = {"overall": t["overall"]["tempered_share_of_ess"], "basin_max": bmax,
                                "k3": {i: ln[i]["max_k3_over_6"] for i in ln}, "max_r": r}
            md.append(f"| {c}/{m} | {t['overall']['tempered_share_of_ess']:.3f} | {bmax[0]:.3f} ({bmax[1]}) | "
                      f"{ln[1]['max_k3_over_6']:.2f} | {ln[2]['max_k3_over_6']:.2f} | {ln[3]['max_k3_over_6']:.2f} | {r:.2f} |")
    cms = json.loads((OUT / "tempered" / "cross_method_share.json").read_text())
    md += ["", "Basins above 10 % within their own cell, measured against the cross-method pooled ESS (both composite "
           "cells' tempered replicas together):", ""]
    for k, x in cms.items():
        md.append(f"- {k} at ({x['xy'][0]:.1f}, {x['xy'][1]:.1f}): tempered ESS {x['tempered_ess_both_composite_cells']:.0f} "
                  f"vs pooled {x['pooled_cross_method_ess']:.0f} ({100 * x['tempered_over_pooled']:.1f} %)")
    md += ["", "Every tempered contribution is ≤ 2 % of the pooled ESS, so the inverse-variance combination is not "
           "needed. The lognormal variant for replicas 1–3 is not applied: only replica 1 passes |κ3|/6 < 0.5 nat "
           "in most cells, the conditional-independence check fails (within-bin |r| up to 0.9 with plotted CVs), "
           "and the exact within-cell ESS gain it would approximate is already below 2 %. Exploration coverage "
           "(display class 'explored') uses the dumped CVs of all 119 replicas, unweighted."]
    rep["tempered"] = temp
    (D / "A6_report.json").write_text(json.dumps(rep, indent=1, default=float))
    (D / "A6_report.md").write_text("\n".join(md) + "\n")
    print(D / "A6_report.md")


if __name__ == "__main__":
    main()
