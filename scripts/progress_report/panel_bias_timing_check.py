"""Bias before or after the draw, on the OPES MetaD surfaces of Fig. 3 (MAP2K1-FZC, Src kinase), on identical frames.

Each cell's samples are read once from its newest CV dump and restricted to the frames of the published panel: rounds
up to the round drawn (``ROUNDS``, from ``basin_structures/boltz_p38_figure_numbers.json`` of 20 Oct 01:55), the
campaign's burn-in cut at that round (each rung's first 40% in ``mc_step`` order). Every row then gets three log
weights towards the unbiased model distribution, all pooled over walkers and rounds with one normalisation:

* ``post``: ``log w_i = V_post(s_i) / kBT``, the bias the CV dump records, after the round's deposit;
* ``pre``:  ``log w_i = V_pre(s_i) / kBT``, the bank the walker's move was drawn under (the deposit journal's
  pre-update value of its round; ``mbar_weights.pre_deposit_rows``; rows with a frozen bias are untouched);
* ``mbar`` (``--mbar``): MBAR over the epoch states of the bias (``mbar_weights.opes_epoch_table``: the journal
  replayed into ``N_EPOCHS`` banks over the depositing phase plus the final bank; reduced potential
  ``u_k(x) = V_k(s(x)) / kBT``, state density ``p_0(x) exp(-u_k(x)) / Z_k``; a sample is credited to its epoch's
  bank; ``log w(x) = -log sum_k N_k exp(f_k - u_k(x))`` with ``f_k = -log Z_k`` solved self-consistently).

The sampled density of a single-rung OPES cell is ``p_0(x) exp(-V(s(x))/kBT)``, so SNIS undoes it with ``+V/kBT``
(``oneopes_fes.reweight_log_weights_for_samples``; ``explore_bias_kbt`` is stored in kBT at T0). Surfaces are drawn
as in ``basin_fes_by_method.surface`` (weighted 2-D histogram on HI_NB bins, Gaussian of HI_SIGMA bins, ``-log`` of
the density over its maximum); basins and ``Delta F_k = -log(p_k / p_1)`` on the pooled map of ``selection.json``;
the Src tour stops as in ``render_paper_insets.src_tour`` (the extreme points of the surface below TOUR_FMAX kBT).

Uncertainty: a bootstrap over contiguous blocks of rounds (blocks at the quantiles of the kept rows' rounds, as
``convergence_basins.block_boot``), paired across the weightings (the same blocks drawn for pre, post), repeated for
several block counts to show the sensitivity to the block length. Frames within a block are not treated as
independent.

    PYTHONPATH=src:. python -m scripts.progress_report.panel_bias_timing_check [--mbar] [--n-boot 200]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from scripts.progress_report.basin_fes_by_method import HI_FMAX, HI_NB, HI_SIGMA, SEL, cell_dir  # noqa: E402
from scripts.progress_report.convergence_basins import basin_of, burnin_mask  # noqa: E402

OUT = _REPO / "outputs/analysis/panel_bias_timing"
PUBLISHED = _REPO / "outputs/analysis/basin_fes"
METHOD = "opes_metad"
#: Rounds drawn in the published panels (boltz_p38_figure_numbers.json, written 2026-10-20T01:55:50).
ROUNDS = {"mek1": 5000, "kinase": 5561}
TOUR_FMAX = 9.0  # render_paper_insets.TOUR_FMAX
DRAWN_CAP = 12.0  # colour cap of both panels (kBT)
BLOCKS = (10, 20, 40)


def surface(cv2: np.ndarray, w: np.ndarray, T: dict) -> np.ndarray:
    """Fine-grid free energy [ix, iy] (kBT above its minimum, NaN where empty), as basin_fes_by_method.surface."""
    hh, _, _ = np.histogram2d(cv2[:, 0], cv2[:, 1], weights=w,
                              bins=[np.linspace(*T["x"], HI_NB + 1), np.linspace(*T["y"], HI_NB + 1)])
    ph = gaussian_filter(hh, HI_SIGMA, mode="constant")
    with np.errstate(divide="ignore", invalid="ignore"):
        fh = -np.log(ph / ph.max())
    fh[ph < ph.max() * np.exp(-HI_FMAX)] = np.nan
    return fh


def centres(T: dict) -> tuple[np.ndarray, np.ndarray]:
    xe, ye = np.linspace(*T["x"], HI_NB + 1), np.linspace(*T["y"], HI_NB + 1)
    return 0.5 * (xe[1:] + xe[:-1]), 0.5 * (ye[1:] + ye[:-1])


def stops(fh: np.ndarray, T: dict) -> dict:
    """Src tour stops (render_paper_insets.src_tour): top (A) and bottom (C) of the surface below TOUR_FMAX, minimum
    (B); map units and fine-bin indices [ix, iy]."""
    xc, yc = centres(T)
    ii, jj = np.nonzero(np.isfinite(fh) & (fh <= TOUR_FMAX))
    up, dn = int(np.argmax(yc[jj])), int(np.argmin(yc[jj]))
    im, jm = np.unravel_index(np.nanargmin(fh), fh.shape)
    return {"A": (int(ii[up]), int(jj[up])), "B": (int(im), int(jm)), "C": (int(ii[dn]), int(jj[dn]))}


def rows_of(t: str, T: dict) -> dict:
    """The cell's rows with post and pre SNIS log weights (no burn-in), aligned."""
    from scripts.plot_ablation_5x11_system_fes import _newest_cv_dump_json, _shoot_fes
    from scripts.progress_report import mbar_weights
    from scripts.progress_report.fes2d import campaign_yaml_for, fes_spec_from_campaign
    from tps_cofolding.evaluation.tps.oneopes_fes import filter_replica_samples, reweight_log_weights_pooled

    cell = cell_dir(t, METHOD, T.get("archived") or [])
    dump_path = _newest_cv_dump_json(cell)
    p4 = _shoot_fes()
    spec = fes_spec_from_campaign(campaign_yaml_for(t, METHOD))
    dump = json.loads(dump_path.read_text(encoding="utf-8"))
    names = [str(n) for n in (dump.get("stored_cv_names") or dump.get("dump_cvs") or [])]
    rows = filter_replica_samples(dump.get("samples") or [])
    scales = p4.bias_scale_by_replica(dump) or None
    kw = dict(burnin_fraction=0.0, kbt0=p4.KBT, policy=p4.SNIS_POLICY, tempering_mode=dump.get("tempering_mode"),
              bias_scale_by_replica=scales)
    post = np.asarray(reweight_log_weights_pooled(rows, **kw), dtype=np.float64)
    rows_pre, info = mbar_weights.pre_deposit_rows(rows, dump_path)
    pre = np.asarray(reweight_log_weights_pooled(rows_pre, **kw), dtype=np.float64)
    return {"cell": cell, "dump": dump, "dump_path": dump_path, "rows": rows, "names": names, "scales": scales,
            "burnin": float(spec.burnin), "kbt0": float(p4.KBT), "post": post, "pre": pre, "pre_info": info,
            "step": np.array([r.mc_step for r in rows], dtype=np.int64),
            "ridx": np.array([r.replica_idx for r in rows], dtype=np.int64),
            "frozen": np.array([r.frozen_bias_kbt is not None or r.frozen_total_bias_kbt is not None for r in rows]),
            "cv": np.array([r.cv for r in rows], dtype=np.float64)}


def norm(lw: np.ndarray) -> np.ndarray:
    w = np.exp(lw - lw.max())
    return w / w.sum()


def kish(w: np.ndarray) -> float:
    return float(w.sum() ** 2 / (w @ w))


def dF(w: np.ndarray, lab: np.ndarray, nbas: int) -> list[float]:
    p = np.array([w[lab == k].sum() for k in range(1, nbas + 1)])
    return [float(-math.log(v / p[0])) if v > 0 else float("inf") for v in p[1:]]


def q(v, p=(2.5, 16, 50, 84, 97.5)) -> list[float]:
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    return [round(float(x), 4) for x in np.percentile(v, p)] if v.size else []


def block_ids(step: np.ndarray, nb: int) -> np.ndarray:
    edges = np.quantile(step, np.linspace(0, 1, nb + 1))
    return np.clip(np.searchsorted(edges, step, side="right") - 1, 0, nb - 1)


def check(t: str, T: dict, n_boot: int, seed: int, with_mbar: bool) -> dict:
    t0 = time.time()
    d = rows_of(t, T)
    R = ROUNDS[t]
    live = d["step"] <= R
    keep = burnin_mask(d["step"], d["ridx"], R, d["burnin"]) & np.isfinite(d["post"]) & np.isfinite(d["pre"])
    ix, iy = d["names"].index(T["cv_x"]), d["names"].index(T["cv_y"])
    cv2 = d["cv"][keep][:, [ix, iy]]
    lw = {"post": d["post"][keep], "pre": d["pre"][keep]}
    diff = lw["post"] - lw["pre"]  # = (V_post - V_pre) / kBT per row
    out = {"target": t, "method": METHOD, "cell": str(d["cell"]), "dump": str(d["dump_path"]),
           "rounds_fixed": R, "rounds_in_dump": int(d["step"].max()), "n_rows_fixed": int(live.sum()),
           "n_kept": int(keep.sum()), "burnin": d["burnin"], "kbt0_kj_mol": d["kbt0"],
           "n_kept_frozen": int((keep & d["frozen"]).sum()),
           "pre_info": {k: v for k, v in d["pre_info"].items() if k != "journal"},
           "post_minus_pre_kbt_kept": {"max_abs": float(np.abs(diff).max()), "q": q(diff),
                                       "n_nonzero": int((diff != 0).sum())}}
    W = {k: norm(v) for k, v in lw.items()}
    out["kish_ess"] = {k: kish(v) for k, v in W.items()}
    F = {k: surface(cv2, v, T) for k, v in W.items()}
    # the published surface (post, built at 01:4x on 20 Oct) reproduced from these frames
    pub = json.loads((PUBLISHED / f"{t}.json").read_text())
    if pub["options"].get("bias_timing") == "post":
        fp = np.array([[np.nan if v is None else v for v in r] for r in pub["cells"][METHOD]["f_hi"]]).T
        both = np.isfinite(fp) & np.isfinite(F["post"])
        out["published_post_reproduced_max_abs_kbt"] = float(np.abs(fp[both] - F["post"][both]).max())
        out["published_post_finite_bins_match"] = bool((np.isfinite(fp) == np.isfinite(F["post"])).all())
    drawn = np.isfinite(F["post"]) & (F["post"] <= DRAWN_CAP) & np.isfinite(F["pre"])
    dfh = F["pre"] - F["post"]
    out["surface_pre_minus_post_kbt"] = {"bins_drawn": int(drawn.sum()), "max_abs": float(np.abs(dfh[drawn]).max()),
                                         "median_abs": float(np.median(np.abs(dfh[drawn]))),
                                         "n_abs_gt_0p5": int((np.abs(dfh[drawn]) > 0.5).sum())}
    lab = basin_of(d["cv"][keep], d["names"], T)[0]
    nbas = len(T["basins"])
    if nbas > 1:
        out["dF_kbt"] = {k: dF(v, lab, nbas) for k, v in W.items()}
    if t == "kinase":
        xc, yc = centres(T)
        st = {k: stops(v, T) for k, v in F.items()}
        out["tour_stops_A"] = {k: {s: [round(10 * xc[i], 3), round(10 * yc[j], 3)] for s, (i, j) in v.items()}
                               for k, v in st.items()}
        ref = st["post"]
        out["f_at_published_stops_rel_B_kbt"] = {k: {s: float(F[k][ref[s]] - F[k][ref["B"]]) for s in "AC"} for k in F}
    # paired bootstrap over blocks of rounds
    rng = np.random.default_rng(seed)
    step_k = d["step"][keep]
    boot = {}
    for nb in BLOCKS:
        blk = block_ids(step_k, nb)
        res: dict[str, list] = {}
        dbins = []
        for _ in range(n_boot):
            m = np.bincount(rng.integers(0, nb, nb), minlength=nb)[blk].astype(float)
            Fb = {}
            for k in ("post", "pre"):
                wb = W[k] * m
                wb /= wb.sum()
                if nbas > 1:
                    res.setdefault(f"dF2_{k}", []).append(dF(wb, lab, nbas)[0])
                if t == "kinase":
                    Fb[k] = surface(cv2, wb, T)
                    s = stops(Fb[k], T)
                    for sname in "AC":
                        res.setdefault(f"stop{sname}_y_A_{k}", []).append(10 * centres(T)[1][s[sname][1]])
                        res.setdefault(f"f{sname}_rel_B_{k}", []).append(float(Fb[k][ref[sname]] - Fb[k][ref["B"]]))
            if nbas > 1:
                res.setdefault("dF2_pre_minus_post", []).append(res["dF2_pre"][-1] - res["dF2_post"][-1])
            if t == "kinase":
                for sname in "AC":
                    res.setdefault(f"f{sname}_rel_B_pre_minus_post", []).append(
                        res[f"f{sname}_rel_B_pre"][-1] - res[f"f{sname}_rel_B_post"][-1])
                dbins.append((Fb["pre"] - Fb["post"])[drawn])
        entry = {k: q(v) for k, v in res.items()}
        if dbins:
            D = np.array(dbins)
            lo, hi = np.nanpercentile(D, 2.5, axis=0), np.nanpercentile(D, 97.5, axis=0)
            entry["drawn_bins_zero_outside_paired_95"] = int(((lo > 0) | (hi < 0)).sum())
            entry["drawn_bins_paired_95_halfwidth_median_kbt"] = float(np.nanmedian(0.5 * (hi - lo)))
        boot[str(nb)] = entry
    out["block_bootstrap"] = {"n_boot": n_boot, "blocks": list(BLOCKS), "quantiles": [2.5, 16, 50, 84, 97.5],
                              "by_n_blocks": boot}
    if with_mbar:
        from scripts.progress_report import mbar_weights

        idx = np.flatnonzero(live)
        sub = [d["rows"][i] for i in idx]
        cw = mbar_weights.alt_weights(sub, method=METHOD, dump=d["dump"], dump_path=d["dump_path"], cell_dir=d["cell"],
                                      keep=keep[idx], snis_raw=d["pre"][idx], estimator="mbar",
                                      normalization="pooled", bias_scale_by_replica=d["scales"],
                                      log=lambda s: print(s, flush=True))
        lwm = cw.log_w[keep[idx]]
        info = {k: v for k, v in cw.info.items() if k in ("mbar", "n_epochs", "epoch_rounds", "last_deposit_round",
                                                          "replay_check", "live_bank")}
        mres = {"estimator_used": cw.estimator_used, "info": json.loads(json.dumps(info, default=str))}
        if cw.estimator_used == "mbar" and np.isfinite(lwm).all():
            Wm = norm(lwm)
            Fm = surface(cv2, Wm, T)
            ok = drawn & np.isfinite(Fm)
            mres["kish_ess"] = kish(Wm)
            mres["surface_mbar_minus_pre_kbt"] = {"max_abs": float(np.abs((Fm - F["pre"])[ok]).max()),
                                                 "median_abs": float(np.median(np.abs((Fm - F["pre"])[ok]))),
                                                 "n_abs_gt_0p5": int((np.abs((Fm - F["pre"])[ok]) > 0.5).sum())}
            if nbas > 1:
                mres["dF_kbt"] = dF(Wm, lab, nbas)
            if t == "kinase":
                xc, yc = centres(T)
                sm = stops(Fm, T)
                mres["tour_stops_A"] = {s: [round(10 * xc[i], 3), round(10 * yc[j], 3)] for s, (i, j) in sm.items()}
                mres["f_at_published_stops_rel_B_kbt"] = {s: float(Fm[ref[s]] - Fm[ref["B"]]) for s in "AC"}
        out["epoch_mbar"] = mres
    out["seconds"] = round(time.time() - t0, 1)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--targets", nargs="*", default=list(ROUNDS))
    ap.add_argument("--n-boot", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20261020)
    ap.add_argument("--mbar", action="store_true", help="also epoch MBAR on the same frames")
    a = ap.parse_args()
    sel = json.loads(SEL.read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    res = {"weights": "log w_i = V(s_i)/kBT (pre: bank drawn under; post: recorded after the round's deposit); "
                      "pooled over walkers and rounds, one normalisation; burn-in 40% per rung at the fixed round",
           "targets": {}}
    for t in a.targets:
        res["targets"][t] = check(t, sel[t], a.n_boot, a.seed, a.mbar)
        print(json.dumps({k: v for k, v in res["targets"][t].items() if k != "block_bootstrap"}, indent=1, default=str),
              flush=True)
    name = "check_mbar.json" if a.mbar else "check.json"
    (OUT / name).write_text(json.dumps(res, indent=1, default=str))
    print(f"wrote {OUT / name}")


if __name__ == "__main__":
    main()
