#!/usr/bin/env python
"""Generate a pure-TikZ 4-panel pedagogical figure illustrating the multithermal bias
V^mt(u) on the paper's analytic double-well model using real computed data.

Output:
  third_party/boltz-tps-paper/anc/figures/fig_si_multithermal.tex
  outputs/analysis/si_pedagogy_20261129/multithermal_numbers.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
TOY = REPO / "scripts/paper/prx_figures/sampling/toy_diffusion"
OUT_DIR = REPO / "outputs/analysis/si_pedagogy_20261129"
PAPER_FIG = REPO / "third_party/boltz-tps-paper/anc/figures/fig_si_multithermal.tex"

sys.path.insert(0, str(TOY))
import core  # noqa: E402


def attractors(c: dict, t: np.ndarray) -> np.ndarray:
    a, v = c["a"], c["variance"]
    q = v + t * t
    x = np.full(len(t), a)
    for _ in range(400):
        x = a * np.tanh(a * x / q)
    x[q >= a * a] = 0.0
    return x


def kde_1d(samples: np.ndarray, grid: np.ndarray, h: float, weights: np.ndarray | None = None) -> np.ndarray:
    edges = np.linspace(grid[0] - 6 * h, grid[-1] + 6 * h, 4001)
    cnt, _ = np.histogram(samples, edges, weights=weights)
    mid = 0.5 * (edges[1:] + edges[:-1])
    dx = mid[1] - mid[0]
    rad = int(6 * h / dx)
    ker = np.exp(-0.5 * (np.arange(-rad, rad + 1) * dx / h) ** 2)
    dens = np.convolve(cnt, ker / ker.sum(), mode="same") / (cnt.sum() * dx)
    return np.interp(grid, mid, dens)


def v_mt_eval(u_val: np.ndarray, lams: np.ndarray, df: np.ndarray) -> np.ndarray:
    u_arr = np.atleast_1d(u_val)
    arg = -lams[:, None] * u_arr[None, :] + df[:, None]
    mx = np.max(arg, axis=0)
    return -(mx + np.log(np.mean(np.exp(arg - mx), axis=0)))


def fmt_coords(xs: np.ndarray, ys: np.ndarray, x_min: float, x_max: float, y_min: float, y_max: float,
               w: float, h: float, x0: float = 0.0, y0: float = 0.0) -> str:
    pts = []
    for x, y in zip(xs, ys):
        if not (np.isfinite(x) and np.isfinite(y)):
            continue
        px = x0 + (x - x_min) / (x_max - x_min) * w
        py = y0 + (y - y_min) / (y_max - y_min) * h
        pts.append(f"({px:.3f},{py:.3f})")
    return " ".join(pts)


def compute_all():
    c = json.loads((TOY / "config.json").read_text())
    s, t, nu = core.schedule(c)
    L = len(t)
    active = nu > 0
    active_idx = np.flatnonzero(active)
    gamma = 0.8
    m = gamma - 1.0
    a, v, eta = c["a"], c["variance"], c["eta"]
    lams = np.array([0.0, -0.25, -0.50, -0.75, -1.00])
    n_lam = len(lams)

    rng = np.random.default_rng(20261130)

    # 1. Reference i.i.d. ensembles (262,144 draws each)
    n_ref = 262144
    x_base_list, x_g08_list, u_g08_list = [], [], []
    for _ in range(n_ref // 32768):
        p0, _, _ = core.generate(rng.normal(0, s[0], 32768), rng.normal(size=(32768, L)),
                                 s, t, nu, eta, 0.0, a, v)
        x_base_list.append(p0[:, -1].copy())
        p8, e8, d8 = core.generate(rng.normal(0, s[0], 32768), rng.normal(size=(32768, L)),
                                   s, t, nu, eta, m, a, v)
        st8 = core.statistics(e8, d8, nu)
        x_g08_list.append(p8[:, -1].copy())
        u_g08_list.append((-core.log_weight(st8, gamma)).copy())
    x_base = np.concatenate(x_base_list)
    x_g08 = np.concatenate(x_g08_list)
    u_g08 = np.concatenate(u_g08_list)

    # 2. Converge exact df_q via self-consistent TPS+MT stages, then run 512,000-sample production
    n_walkers = 128
    p, e, d = core.generate(rng.normal(0, s[0], n_walkers), rng.normal(size=(n_walkers, L)),
                            s, t, nu, eta, m, a, v)
    u_cur = -core.log_weight(core.statistics(e, d, nu), gamma)
    df = np.array([-np.log(np.mean(np.exp(-lam * u_g08[:16384]))) for lam in lams])

    for _stage in range(4):
        us = []
        for _ in range(1000):
            k = int(rng.choice(active_idx))
            p_p, e_p, d_p = core.propose(p, e, d, rng.normal(size=(n_walkers, L)), k, 0.8, s, t, nu, eta, m, a, v)
            u_p = -core.log_weight(core.statistics(e_p, d_p, nu), gamma)
            v_c = v_mt_eval(u_cur, lams, df)
            v_p = v_mt_eval(u_p, lams, df)
            acc = rng.random(n_walkers) < np.exp(np.minimum(0.0, v_c - v_p))
            p[acc] = p_p[acc]
            e[acc] = e_p[acc]
            d[acc] = d_p[acc]
            u_cur[acc] = u_p[acc]
            us.append(u_cur.copy())
        us = np.concatenate(us)
        vs = v_mt_eval(us, lams, df)
        lw0 = vs - vs.max()
        log_denom = vs.max() + np.log(np.sum(np.exp(lw0)))
        new_df = []
        for lam in lams:
            lwq = vs - lam * us
            mq = lwq.max()
            log_num = mq + np.log(np.sum(np.exp(lwq - mq)))
            new_df.append(-(log_num - log_denom))
        df = np.array(new_df)

    # Production TPS+MT (4,000 rounds x 128 walkers = 512,000 samples)
    u_prod_list, x_prod_list = [], []
    cold_path = None
    hot_path = None
    best_hot_climb = -1e9
    acc_total = 0
    for rnd in range(4000):
        k = int(rng.choice(active_idx))
        p_p, e_p, d_p = core.propose(p, e, d, rng.normal(size=(n_walkers, L)), k, 0.8, s, t, nu, eta, m, a, v)
        u_p = -core.log_weight(core.statistics(e_p, d_p, nu), gamma)
        v_c = v_mt_eval(u_cur, lams, df)
        v_p = v_mt_eval(u_p, lams, df)
        acc = rng.random(n_walkers) < np.exp(np.minimum(0.0, v_c - v_p))
        acc_total += int(acc.sum())
        p[acc] = p_p[acc]
        e[acc] = e_p[acc]
        d[acc] = d_p[acc]
        u_cur[acc] = u_p[acc]
        u_prod_list.append(u_cur.copy())
        x_prod_list.append(p[:, -1].copy())

        # Capture clean representative cold (well) and hot (barrier) trajectories during production
        if rnd >= 500 and rnd % 20 == 0:
            u_step = np.zeros((n_walkers, L))
            u_step[:, active] = (m * (e[:, active] * d[:, active]) / nu[active]
                                 - 0.5 * m * m * (d[:, active] ** 2) / nu[active])
            u_cum = np.cumsum(u_step, axis=1)
            if cold_path is None:
                cand = np.flatnonzero((p[:, -1] > 1.85) & (p[:, -1] < 2.20)
                                      & (u_cur > -0.75) & (u_cur < 0.25)
                                      & (np.abs(u_cum[:, 60]) < 1.0)
                                      & (np.max(np.abs(p[:, 60:]), axis=1) < 3.4)
                                      & (u_cum[:, 60:].min(axis=1) > -1.0)
                                      & (u_cum[:, 60:].max(axis=1) < 1.2))
                if len(cand):
                    idx = int(cand[0])
                    cold_path = (p[idx].copy(), u_cum[idx].copy(), float(u_cur[idx]), float(p[idx, -1]))
            cand_h = np.flatnonzero((np.abs(p[:, -1]) < 0.25)
                                    & (u_cur > 3.8) & (u_cur < 5.6)
                                    & (np.max(np.abs(p[:, 60:]), axis=1) < 3.4)
                                    & (u_cum[:, 60:].min(axis=1) > -0.8)
                                    & (u_cum[:, 60:].max(axis=1) < 5.9))
            for idx in cand_h:
                climb = float(u_cur[idx] - u_cum[idx, 60])
                if climb > best_hot_climb:
                    best_hot_climb = climb
                    hot_path = (p[int(idx)].copy(), u_cum[int(idx)].copy(), float(u_cur[int(idx)]), float(p[int(idx), -1]))

    assert cold_path is not None and hot_path is not None, "Failed to capture representative trajectories"

    u_prod = np.concatenate(u_prod_list)
    x_prod = np.concatenate(x_prod_list)
    v_prod = v_mt_eval(u_prod, lams, df)

    # Exact component densities on u grid via reweighting TPS+MT chain (high ESS across entire u range!)
    u_grid = np.linspace(-2.5, 10.0, 126)
    w_to_0 = np.exp(v_prod - v_prod.max())
    w_to_0 /= w_to_0.sum()
    p0_u = kde_1d(u_g08, u_grid, h=0.22)
    pq_u = []
    for q_idx, lam in enumerate(lams):
        lwq = v_prod - lam * u_prod
        wq = np.exp(lwq - lwq.max())
        wq /= wq.sum()
        pq_u.append(kde_1d(u_prod, u_grid, h=0.24, weights=wq))
    pq_u = np.array(pq_u)
    pmt_u_theory = np.mean(pq_u, axis=0)

    # Empirical TPS+MT histogram (stepped bars / points)
    hist_edges = np.linspace(-2.2, 9.8, 31)
    hist_vals, _ = np.histogram(u_prod, bins=hist_edges, density=True)
    hist_mids = 0.5 * (hist_edges[:-1] + hist_edges[1:])

    # Component occupancies & means
    arg = -lams[:, None] * u_prod[None, :] + df[:, None]
    arg -= arg.max(axis=0, keepdims=True)
    resp = np.exp(arg)
    resp /= resp.sum(axis=0, keepdims=True)
    comp_occ = resp.mean(axis=1)
    comp_means = (resp * u_prod[None, :]).sum(axis=1) / resp.sum(axis=1)

    # Panel D: double-well free-energy landscapes F(x) = -ln p(x) shifted so min(F) = 0
    x_grid = np.linspace(-4.2, 4.2, 101)
    h_x = 0.12
    f_base = -np.log(np.maximum(kde_1d(x_base, x_grid, h_x), 1e-12))
    f_g08 = -np.log(np.maximum(kde_1d(x_g08, x_grid, h_x), 1e-12))
    f_mt = -np.log(np.maximum(kde_1d(x_prod, x_grid, h_x), 1e-12))

    # Exact reweighting from TPS+MT -> base model (gamma=1.0): w = exp(V_mt(u) - u)
    lw_base = v_prod - u_prod
    w_base = np.exp(lw_base - lw_base.max())
    w_base /= w_base.sum()
    x_pts = np.linspace(-3.6, 3.6, 25)
    f_rew_pts = -np.log(np.maximum(kde_1d(x_prod, x_pts, h_x, weights=w_base), 1e-12))

    # Align all four F(x) profiles to 0 at well minimum (average at x = +/- 2)
    for arr in (f_base, f_g08, f_mt):
        arr -= np.min(arr)
    # Shift reweighted points by the well minimum of full reweighted KDE
    f_rew_full = -np.log(np.maximum(kde_1d(x_prod, x_grid, h_x, weights=w_base), 1e-12))
    f_rew_pts -= np.min(f_rew_full)

    # Summary numbers
    barr_base = float(np.mean(np.abs(x_base) < 0.4))
    barr_g08 = float(np.mean(np.abs(x_g08) < 0.4))
    barr_mt = float(np.mean(np.abs(x_prod) < 0.4))
    barr_rew_g08 = float(np.sum(w_to_0 * (np.abs(x_prod) < 0.4)))
    barr_rew_base = float(np.sum(w_base * (np.abs(x_prod) < 0.4)))
    well_base = float(np.std(x_base[x_base > 0]))
    well_g08 = float(np.std(x_g08[x_g08 > 0]))
    well_mt = float(np.std(x_prod[x_prod > 0]))

    numbers = {
        "gamma": gamma,
        "lambdas": lams.tolist(),
        "df_q": np.round(df, 4).tolist(),
        "component_occupancy": np.round(comp_occ, 4).tolist(),
        "component_u_means": np.round(comp_means, 3).tolist(),
        "u_g08_mean": round(float(u_g08.mean()), 3),
        "u_g08_std": round(float(u_g08.std()), 3),
        "u_mt_mean": round(float(u_prod.mean()), 3),
        "u_mt_std": round(float(u_prod.std()), 3),
        "u_mt_q95": round(float(np.quantile(u_prod, 0.95)), 3),
        "tps_acceptance": round(acc_total / (4000 * n_walkers), 3),
        "barrier_base": round(barr_base, 5),
        "barrier_g08": round(barr_g08, 5),
        "barrier_mt": round(barr_mt, 5),
        "barrier_ratio_mt_vs_base": round(barr_mt / barr_base, 2),
        "barrier_ratio_mt_vs_g08": round(barr_mt / barr_g08, 2),
        "barrier_rew_g08": round(barr_rew_g08, 5),
        "barrier_rew_base": round(barr_rew_base, 5),
        "well_std_base": round(well_base, 4),
        "well_std_g08": round(well_g08, 4),
        "well_std_mt": round(well_mt, 4),
        "cold_path_xL": round(cold_path[3], 2),
        "cold_path_u": round(cold_path[2], 2),
        "hot_path_xL": round(hot_path[3], 2),
        "hot_path_u": round(hot_path[2], 2),
        "v_mt_cold": round(float(v_mt_eval(cold_path[2], lams, df)[0]), 2),
        "v_mt_hot": round(float(v_mt_eval(hot_path[2], lams, df)[0]), 2),
        "delta_v_mt_hot_minus_cold": round(float(v_mt_eval(hot_path[2], lams, df)[0]
                                                 - v_mt_eval(cold_path[2], lams, df)[0]), 2),
    }

    return {
        "c": c, "s": s, "t": t, "nu": nu, "L": L, "lams": lams, "df": df,
        "cold_path": cold_path, "hot_path": hot_path,
        "u_grid": u_grid, "p0_u": p0_u, "pq_u": pq_u, "pmt_u_theory": pmt_u_theory,
        "hist_mids": hist_mids, "hist_vals": hist_vals,
        "x_grid": x_grid, "f_base": f_base, "f_g08": f_g08, "f_mt": f_mt,
        "x_pts": x_pts, "f_rew_pts": f_rew_pts,
        "numbers": numbers,
    }


def build_tikz(data: dict) -> str:
    c, t, nu, L = data["c"], data["t"], data["nu"], data["L"]
    lams, df = data["lams"], data["df"]
    cold_x, cold_u, u_cold, x_cold = data["cold_path"]
    hot_x, hot_u, u_hot, x_hot = data["hot_path"]
    u_grid = data["u_grid"]
    p0_u, pq_u, pmt_u = data["p0_u"], data["pq_u"], data["pmt_u_theory"]
    hist_mids, hist_vals = data["hist_mids"], data["hist_vals"]
    x_grid, f_base, f_g08, f_mt = data["x_grid"], data["f_base"], data["f_g08"], data["f_mt"]
    x_pts, f_rew_pts = data["x_pts"], data["f_rew_pts"]
    num = data["numbers"]

    # Layout in cm: total width ~15.8 cm, height ~11.6 cm
    w = 6.20
    xA, xB = 1.20, 9.20
    yTop, hTop = 6.75, 4.55
    yBot, hBot = 0.95, 4.30

    lines = []
    lines.append(r"% Auto-generated by scripts/paper/si_figures/multithermal_tikz.py")
    lines.append(r"% Pure TikZ 4-panel illustration of the multithermal bias on the analytic double well.")
    lines.append(r"\begin{figure*}[t]")
    lines.append(r"\centering")
    lines.append(r"\begin{tikzpicture}[x=1cm,y=1cm,>=Stealth]")
    # Palette matching the SI teaching figures
    lines.append(r"  \definecolor{mtInk}{HTML}{222222}")
    lines.append(r"  \definecolor{mtGrey}{HTML}{8A8A8A}")
    lines.append(r"  \definecolor{mtTail}{HTML}{EFEFEF}")
    lines.append(r"  \definecolor{mtL1}{HTML}{1F4E8C}")
    lines.append(r"  \definecolor{mtL2}{HTML}{2F6F9F}")
    lines.append(r"  \definecolor{mtL3}{HTML}{5B2A86}")
    lines.append(r"  \definecolor{mtL4}{HTML}{B57A00}")
    lines.append(r"  \definecolor{mtL5}{HTML}{D9730D}")
    lines.append(r"  \definecolor{mtRew}{HTML}{1F9D63}")
    lines.append(r"  \tikzset{")
    lines.append(r"    ax/.style={draw=mtInk, line width=0.65pt},")
    lines.append(r"    tick/.style={draw=mtInk, line width=0.55pt},")
    lines.append(r"    tlab/.style={font=\footnotesize, text=mtInk},")
    lines.append(r"    alab/.style={font=\small, text=mtInk},")
    lines.append(r"    pan/.style={font=\large\bfseries, text=mtInk, anchor=south west},")
    lines.append(r"    note/.style={font=\footnotesize, text=mtInk},")
    lines.append(r"    halo/.style={font=\footnotesize, text=mtInk, fill=white, fill opacity=0.90, text opacity=1, inner sep=1.2pt},")
    lines.append(r"  }")

    # =========================================================================
    # PANEL A: Denoising path x_k (upper) -> cumulative path variable u_i(k) (lower)
    # =========================================================================
    k_min, k_max = 0.30, 1.00
    hA_low = 1.85
    gapA = 0.25
    hA_up = hTop - hA_low - gapA  # 2.45
    yA_low = yTop
    yA_up = yTop + hA_low + gapA

    xa = attractors(c, t)
    split = int(np.flatnonzero(xa > 0)[0])
    last_noisy = int(np.flatnonzero(nu > 0)[-1])
    k_frac = np.arange(L) / L
    k_path = np.arange(L + 1) / L
    mask_k = k_frac >= k_min
    mask_p = k_path >= k_min
    idx_p = np.flatnonzero(mask_p)[::2]
    if idx_p[-1] != L:
        idx_p = np.append(idx_p, L)
    idx_k = np.flatnonzero(mask_k)[::2]
    if idx_k[-1] != L - 1:
        idx_k = np.append(idx_k, L - 1)

    x_lo, x_hi = -3.8, 3.8
    uA_lo, uA_hi = -1.2, 6.4
    tail_x = xA + ((last_noisy + 1) / L - k_min) / (k_max - k_min) * w

    lines.append(f"  % --- Panel A ---")
    lines.append(f"  \\node[pan] at ({xA - 0.90:.3f},{yTop + hTop + 0.10:.3f}) {{A}};")
    # Shaded noiseless tail in both upper and lower sub-axes
    lines.append(f"  \\fill[mtTail] ({tail_x:.3f},{yA_up:.3f}) rectangle ({xA + w:.3f},{yA_up + hA_up:.3f});")
    lines.append(f"  \\fill[mtTail] ({tail_x:.3f},{yA_low:.3f}) rectangle ({xA + w:.3f},{yA_low + hA_low:.3f});")
    # Score attractors (dashed grey)
    k_pre = k_frac[(k_frac >= k_min) & (np.arange(L) <= split)]
    lines.append(f"  \\draw[mtGrey, dashed, line width=0.6pt] plot coordinates {{{fmt_coords(k_pre, np.zeros_like(k_pre), k_min, k_max, x_lo, x_hi, w, hA_up, xA, yA_up)}}};")
    k_post = k_frac[split::2]
    xa_post = xa[split::2]
    for sgn in (1.0, -1.0):
        lines.append(f"  \\draw[mtGrey, dashed, line width=0.6pt] plot coordinates {{{fmt_coords(k_post, sgn * xa_post, k_min, k_max, x_lo, x_hi, w, hA_up, xA, yA_up)}}};")
    # Zero line in lower sub-axis
    y_u0 = yA_low + (0.0 - uA_lo) / (uA_hi - uA_lo) * hA_low
    lines.append(f"  \\draw[mtGrey, densely dotted, line width=0.55pt] ({xA:.3f},{y_u0:.3f}) -- ({xA + w:.3f},{y_u0:.3f});")
    # Cold and hot paths in upper sub-axis (clipped)
    lines.append(f"  \\begin{{scope}} \\clip ({xA:.3f},{yA_up:.3f}) rectangle ({xA + w:.3f},{yA_up + hA_up:.3f});")
    lines.append(f"    \\draw[mtL1, line width=1.15pt] plot coordinates {{{fmt_coords(k_path[idx_p], cold_x[idx_p], k_min, k_max, x_lo, x_hi, w, hA_up, xA, yA_up)}}};")
    lines.append(f"    \\draw[mtL5, line width=1.15pt] plot coordinates {{{fmt_coords(k_path[idx_p], hot_x[idx_p], k_min, k_max, x_lo, x_hi, w, hA_up, xA, yA_up)}}};")
    lines.append(f"  \\end{{scope}}")
    # Terminal dots in upper sub-axis
    y_xc = yA_up + (x_cold - x_lo) / (x_hi - x_lo) * hA_up
    y_xh = yA_up + (x_hot - x_lo) / (x_hi - x_lo) * hA_up
    lines.append(f"  \\fill[mtL1] ({xA + w:.3f},{y_xc:.3f}) circle (1.7pt);")
    lines.append(f"  \\fill[mtL5] ({xA + w:.3f},{y_xh:.3f}) circle (1.7pt);")
    # Labels inside upper sub-axis (clear of noiseless tag at bottom-right)
    lines.append(f"  \\node[note, mtL1, anchor=south east] at ({xA + w - 0.12:.3f},{y_xc + 0.12:.3f}) {{well path}};")
    lines.append(f"  \\node[note, mtL5, anchor=south east] at ({xA + w - 0.12:.3f},{y_xh + 0.10:.3f}) {{barrier path}};")
    lines.append(f"  \\node[font=\\scriptsize, text=mtGrey, anchor=south] at ({0.5 * (tail_x + xA + w):.3f},{yA_up + 0.06:.3f}) {{noiseless tail}};")

    # Cumulative u_i(k) traces in lower sub-axis
    lines.append(f"  \\begin{{scope}} \\clip ({xA:.3f},{yA_low:.3f}) rectangle ({xA + w:.3f},{yA_low + hA_low:.3f});")
    lines.append(f"    \\draw[mtL1, line width=1.15pt] plot coordinates {{{fmt_coords(k_frac[idx_k], cold_u[idx_k], k_min, k_max, uA_lo, uA_hi, w, hA_low, xA, yA_low)}}};")
    lines.append(f"    \\draw[mtL5, line width=1.15pt] plot coordinates {{{fmt_coords(k_frac[idx_k], hot_u[idx_k], k_min, k_max, uA_lo, uA_hi, w, hA_low, xA, yA_low)}}};")
    lines.append(f"  \\end{{scope}}")
    y_uc = yA_low + (u_cold - uA_lo) / (uA_hi - uA_lo) * hA_low
    y_uh = yA_low + (u_hot - uA_lo) / (uA_hi - uA_lo) * hA_low
    lines.append(f"  \\fill[mtL1] ({xA + w:.3f},{y_uc:.3f}) circle (1.7pt);")
    lines.append(f"  \\fill[mtL5] ({xA + w:.3f},{y_uh:.3f}) circle (1.7pt);")
    lines.append(f"  \\node[note, mtL5, anchor=south east] at ({xA + w - 0.10:.3f},{y_uh + 0.04:.3f}) {{$u_{{\\mathrm{{hot}}}}={u_hot:.2f}$}};")
    lines.append(f"  \\node[note, mtL1, anchor=south east] at ({xA + w - 0.10:.3f},{y_uc + 0.08:.3f}) {{$u_{{\\mathrm{{cold}}}}={u_cold:.2f}$}};")

    # Axes & ticks for Panel A
    lines.append(f"  \\draw[ax] ({xA:.3f},{yA_up + hA_up:.3f}) -- ({xA:.3f},{yA_up:.3f}) -- ({xA + w:.3f},{yA_up:.3f});")
    lines.append(f"  \\draw[ax] ({xA:.3f},{yA_low + hA_low:.3f}) -- ({xA:.3f},{yA_low:.3f}) -- ({xA + w:.3f},{yA_low:.3f});")
    for yv in (-2, 0, 2):
        py = yA_up + (yv - x_lo) / (x_hi - x_lo) * hA_up
        lines.append(f"  \\draw[tick] ({xA:.3f},{py:.3f}) -- ({xA - 0.09:.3f},{py:.3f}) node[tlab, anchor=east] {{${yv}$}};")
    for yv in (0, 2, 4, 6):
        py = yA_low + (yv - uA_lo) / (uA_hi - uA_lo) * hA_low
        lines.append(f"  \\draw[tick] ({xA:.3f},{py:.3f}) -- ({xA - 0.09:.3f},{py:.3f}) node[tlab, anchor=east] {{${yv}$}};")
    for kv, kl in ((0.4, "0.4"), (0.6, "0.6"), (0.8, "0.8"), (1.0, "1")):
        px = xA + (kv - k_min) / (k_max - k_min) * w
        lines.append(f"  \\draw[tick] ({px:.3f},{yA_low:.3f}) -- ({px:.3f},{yA_low - 0.09:.3f}) node[tlab, anchor=north, yshift=-1pt] {{{kl}}};")
        lines.append(f"  \\draw[tick] ({px:.3f},{yA_up:.3f}) -- ({px:.3f},{yA_up - 0.06:.3f});")
    lines.append(f"  \\node[alab, rotate=90] at ({xA - 0.74:.3f},{yA_up + 0.5 * hA_up:.3f}) {{$x_k$}};")
    lines.append(f"  \\node[alab, rotate=90] at ({xA - 0.74:.3f},{yA_low + 0.5 * hA_low:.3f}) {{$u_i(k)$}};")
    lines.append(f"  \\node[alab] at ({xA + 0.5 * w:.3f},{yA_low - 0.78:.3f}) {{denoising progress $k/L$}};")

    # =========================================================================
    # PANEL B: V^mt(u) as log-sum-exp lower envelope of shifted tilted lines
    # =========================================================================
    u_lo, u_hi = -2.0, 9.0
    v_lo, v_hi = -5.4, 2.7
    lnN = np.log(len(lams))
    ramp_cols = ["mtL1", "mtL2", "mtL3", "mtL4", "mtL5"]
    u_b = np.linspace(u_lo, u_hi, 111)
    v_b = v_mt_eval(u_b, lams, df)

    lines.append(f"  % --- Panel B ---")
    lines.append(f"  \\node[pan] at ({xB - 0.90:.3f},{yTop + hTop + 0.10:.3f}) {{B}};")
    lines.append(f"  \\begin{{scope}} \\clip ({xB:.3f},{yTop:.3f}) rectangle ({xB + w:.3f},{yTop + hTop:.3f});")
    for q_idx, (lam, dfq, col) in enumerate(zip(lams, df, ramp_cols)):
        y1 = lam * u_lo - dfq + lnN
        y2 = lam * u_hi - dfq + lnN
        lines.append(f"    \\draw[{col}, dashed, line width=0.75pt, opacity=0.85] plot coordinates {{{fmt_coords(np.array([u_lo, u_hi]), np.array([y1, y2]), u_lo, u_hi, v_lo, v_hi, w, hTop, xB, yTop)}}};")
    lines.append(f"    \\draw[mtL3, line width=1.65pt] plot coordinates {{{fmt_coords(u_b, v_b, u_lo, u_hi, v_lo, v_hi, w, hTop, xB, yTop)}}};")
    lines.append(f"  \\end{{scope}}")

    # Mark u_cold and u_hot on V^mt(u) with Metropolis boost annotation
    vc = float(v_mt_eval(u_cold, lams, df)[0])
    vh = float(v_mt_eval(u_hot, lams, df)[0])
    px_uc = xB + (u_cold - u_lo) / (u_hi - u_lo) * w
    py_vc = yTop + (vc - v_lo) / (v_hi - v_lo) * hTop
    px_uh = xB + (u_hot - u_lo) / (u_hi - u_lo) * w
    py_vh = yTop + (vh - v_lo) / (v_hi - v_lo) * hTop
    lines.append(f"  \\draw[mtL1, densely dotted, line width=0.6pt] ({px_uc:.3f},{yTop:.3f}) -- ({px_uc:.3f},{py_vc:.3f});")
    lines.append(f"  \\draw[mtL5, densely dotted, line width=0.6pt] ({px_uh:.3f},{yTop:.3f}) -- ({px_uh:.3f},{py_vh:.3f});")
    lines.append(f"  \\draw[mtGrey, densely dotted, line width=0.55pt] ({px_uc:.3f},{py_vc:.3f}) -- ({px_uh:.3f},{py_vc:.3f});")
    lines.append(f"  \\draw[mtInk, ->, line width=0.85pt] ({px_uh:.3f},{py_vc - 0.05:.3f}) -- ({px_uh:.3f},{py_vh + 0.09:.3f});")
    lines.append(f"  \\fill[mtL1] ({px_uc:.3f},{py_vc:.3f}) circle (1.9pt);")
    lines.append(f"  \\fill[mtL5] ({px_uh:.3f},{py_vh:.3f}) circle (1.9pt);")
    # Clean, collision-free labels in Panel B
    lines.append(f"  \\node[halo, text=mtL1, anchor=south east] at ({xB + w - 0.08:.3f},{yTop + (lnN - v_lo) / (v_hi - v_lo) * hTop + 0.08:.3f}) {{$\\lambda_1=0$ (slope $0$)}};")
    lines.append(f"  \\node[halo, text=mtInk, anchor=west] at ({px_uh + 0.14:.3f},{0.5 * (py_vc + py_vh) - 0.02:.3f}) {{$\\Delta V^{{\\mathrm{{mt}}}}={vh - vc:.2f}$}};")
    lines.append(f"  \\node[halo, text=mtL5, anchor=north east] at ({xB + w - 0.25:.3f},{yTop + (-7.5 - df[-1] + lnN - v_lo) / (v_hi - v_lo) * hTop + 0.30:.3f}) {{$\\lambda_5=-1$}};")
    v_at_25 = float(v_mt_eval(2.5, lams, df)[0])
    px_25 = xB + (2.5 - u_lo) / (u_hi - u_lo) * w
    py_25 = yTop + (v_at_25 - v_lo) / (v_hi - v_lo) * hTop
    lines.append(f"  \\node[halo, text=mtL3, anchor=north west] at ({px_uc + 0.22:.3f},{yTop + 0.95:.3f}) {{$V^{{\\mathrm{{mt}}}}(u)$ envelope}};")
    lines.append(f"  \\draw[mtL3, ->, line width=0.65pt] ({px_25 - 0.15:.3f},{yTop + 1.00:.3f}) -- ({px_25:.3f},{py_25 - 0.14:.3f});")

    # Axes & ticks for Panel B
    lines.append(f"  \\draw[ax] ({xB:.3f},{yTop + hTop:.3f}) -- ({xB:.3f},{yTop:.3f}) -- ({xB + w:.3f},{yTop:.3f});")
    for uv in (-2, 0, 2, 4, 6, 8):
        px = xB + (uv - u_lo) / (u_hi - u_lo) * w
        lines.append(f"  \\draw[tick] ({px:.3f},{yTop:.3f}) -- ({px:.3f},{yTop - 0.09:.3f}) node[tlab, anchor=north, yshift=-1pt] {{${uv}$}};")
    for vv in (-4, -2, 0, 2):
        py = yTop + (vv - v_lo) / (v_hi - v_lo) * hTop
        lines.append(f"  \\draw[tick] ({xB:.3f},{py:.3f}) -- ({xB - 0.09:.3f},{py:.3f}) node[tlab, anchor=east] {{${vv}$}};")
    lines.append(f"  \\node[alab, rotate=90] at ({xB - 0.74:.3f},{yTop + 0.5 * hTop:.3f}) {{bias $V^{{\\mathrm{{mt}}}}(u)$}};")
    lines.append(f"  \\node[alab] at ({xB + 0.5 * w:.3f},{yTop - 0.78:.3f}) {{path variable $u_i=-\\ell_i$ (nats)}};")

    # =========================================================================
    # PANEL C: Expanded ensemble p_mt(u) = (1/5) sum_q p_q(u) vs TPS histogram
    # =========================================================================
    p_lo, p_hi = 0.0, 0.30
    mask_u = (u_grid >= u_lo) & (u_grid <= u_hi)
    ug = u_grid[mask_u]

    lines.append(f"  % --- Panel C ---")
    lines.append(f"  \\node[pan] at ({xA - 0.90:.3f},{yBot + hBot + 0.10:.3f}) {{C}};")
    lines.append(f"  \\begin{{scope}} \\clip ({xA:.3f},{yBot:.3f}) rectangle ({xA + w:.3f},{yBot + hBot:.3f});")
    for q_idx, col in enumerate(ramp_cols):
        comp_y = pq_u[q_idx, mask_u] / len(lams)
        coords = fmt_coords(ug, comp_y, u_lo, u_hi, p_lo, p_hi, w, hBot, xA, yBot)
        px_l = xA + (ug[0] - u_lo) / (u_hi - u_lo) * w
        px_r = xA + (ug[-1] - u_lo) / (u_hi - u_lo) * w
        lines.append(f"    \\fill[{col}, opacity=0.20] ({px_l:.3f},{yBot:.3f}) -- plot coordinates {{{coords}}} -- ({px_r:.3f},{yBot:.3f}) -- cycle;")
        lines.append(f"    \\draw[{col}, line width=0.70pt, opacity=0.90] plot coordinates {{{coords}}};")
    lines.append(f"    \\draw[mtInk, dashed, line width=1.10pt] plot coordinates {{{fmt_coords(ug, p0_u[mask_u], u_lo, u_hi, p_lo, p_hi, w, hBot, xA, yBot)}}};")
    lines.append(f"    \\draw[mtL3, line width=1.55pt] plot coordinates {{{fmt_coords(ug, pmt_u[mask_u], u_lo, u_hi, p_lo, p_hi, w, hBot, xA, yBot)}}};")
    for xm, ym in zip(hist_mids, hist_vals):
        if u_lo <= xm <= u_hi and ym > 0.002:
            px = xA + (xm - u_lo) / (u_hi - u_lo) * w
            py = yBot + (ym - p_lo) / (p_hi - p_lo) * hBot
            lines.append(f"    \\draw[mtInk, fill=white, line width=0.65pt] ({px:.3f},{py:.3f}) circle (1.45pt);")
    lines.append(f"  \\end{{scope}}")

    # Compact legend in top-right of Panel C
    lxC, lyC = xA + 2.92, yBot + hBot - 0.22
    lines.append(f"  \\draw[mtInk, dashed, line width=1.0pt] ({lxC:.3f},{lyC:.3f}) -- ++(0.45,0) node[note, anchor=west] {{$p_0(u)$ ($\\gamma=0.8$)}};")
    lines.append(f"  \\draw[mtL3, line width=1.4pt] ({lxC:.3f},{lyC - 0.45:.3f}) -- ++(0.45,0) node[note, anchor=west] {{$p_{{\\mathrm{{mt}}}}(u)=\\frac{{1}}{{5}}\\sum_q p_q$}};")
    lines.append(f"  \\draw[mtInk, fill=white, line width=0.65pt] ({lxC + 0.225:.3f},{lyC - 0.90:.3f}) circle (1.45pt) ++(0.225,0) node[note, anchor=west] {{TPS with $V^{{\\mathrm{{mt}}}}$}};")
    lines.append(f"  \\node[font=\\scriptsize, text=mtL1, anchor=south] at ({xA + (0.75 - u_lo) / (u_hi - u_lo) * w:.3f},{yBot + 0.85:.3f}) {{$q=1$}};")
    lines.append(f"  \\node[font=\\scriptsize, text=mtL5, anchor=south] at ({xA + (5.8 - u_lo) / (u_hi - u_lo) * w:.3f},{yBot + 0.22:.3f}) {{$q=5$}};")

    # Axes & ticks for Panel C
    lines.append(f"  \\draw[ax] ({xA:.3f},{yBot + hBot:.3f}) -- ({xA:.3f},{yBot:.3f}) -- ({xA + w:.3f},{yBot:.3f});")
    for uv in (-2, 0, 2, 4, 6, 8):
        px = xA + (uv - u_lo) / (u_hi - u_lo) * w
        lines.append(f"  \\draw[tick] ({px:.3f},{yBot:.3f}) -- ({px:.3f},{yBot - 0.09:.3f}) node[tlab, anchor=north, yshift=-1pt] {{${uv}$}};")
    for pv, pl in ((0.0, "0"), (0.1, "0.1"), (0.2, "0.2"), (0.3, "0.3")):
        py = yBot + (pv - p_lo) / (p_hi - p_lo) * hBot
        lines.append(f"  \\draw[tick] ({xA:.3f},{py:.3f}) -- ({xA - 0.09:.3f},{py:.3f}) node[tlab, anchor=east] {{{pl}}};")
    lines.append(f"  \\node[alab, rotate=90] at ({xA - 0.88:.3f},{yBot + 0.5 * hBot:.3f}) {{density $p(u)$}};")
    lines.append(f"  \\node[alab] at ({xA + 0.5 * w:.3f},{yBot - 0.78:.3f}) {{path variable $u_i=-\\ell_i$ (nats)}};")

    # =========================================================================
    # PANEL D: Double-well landscape F(x_L) & exact reweighting recovery
    # =========================================================================
    xd_lo, xd_hi = -4.0, 4.0
    fd_lo, fd_hi = -0.3, 9.2
    mask_x = (x_grid >= xd_lo) & (x_grid <= xd_hi)
    xg = x_grid[mask_x]

    lines.append(f"  % --- Panel D ---")
    lines.append(f"  \\node[pan] at ({xB - 0.90:.3f},{yBot + hBot + 0.10:.3f}) {{D}};")
    lines.append(f"  \\begin{{scope}} \\clip ({xB:.3f},{yBot:.3f}) rectangle ({xB + w:.3f},{yBot + hBot:.3f});")
    lines.append(f"    \\draw[mtInk, dashed, line width=1.15pt] plot coordinates {{{fmt_coords(xg, f_base[mask_x], xd_lo, xd_hi, fd_lo, fd_hi, w, hBot, xB, yBot)}}};")
    lines.append(f"    \\draw[mtL2, line width=1.25pt] plot coordinates {{{fmt_coords(xg, f_g08[mask_x], xd_lo, xd_hi, fd_lo, fd_hi, w, hBot, xB, yBot)}}};")
    lines.append(f"    \\draw[mtL5, line width=1.45pt] plot coordinates {{{fmt_coords(xg, f_mt[mask_x], xd_lo, xd_hi, fd_lo, fd_hi, w, hBot, xB, yBot)}}};")
    for xp, fp in zip(x_pts, f_rew_pts):
        if xd_lo <= xp <= xd_hi and fd_lo <= fp <= fd_hi:
            px = xB + (xp - xd_lo) / (xd_hi - xd_lo) * w
            py = yBot + (fp - fd_lo) / (fd_hi - fd_lo) * hBot
            lines.append(f"    \\draw[mtRew, fill=white, line width=0.80pt] ({px:.3f},{py:.3f}) circle (1.65pt);")
    lines.append(f"  \\end{{scope}}")

    # Barrier drop arrow at x=0, label cleanly in open central space below peak
    f0_base = float(np.interp(0.0, x_grid, f_base))
    f0_mt = float(np.interp(0.0, x_grid, f_mt))
    px_0 = xB + (0.0 - xd_lo) / (xd_hi - xd_lo) * w
    py_fb = yBot + (f0_base - fd_lo) / (fd_hi - fd_lo) * hBot
    py_fm = yBot + (f0_mt - fd_lo) / (fd_hi - fd_lo) * hBot
    lines.append(f"  \\draw[mtL5, ->, line width=0.90pt] ({px_0:.3f},{py_fb - 0.06:.3f}) -- ({px_0:.3f},{py_fm + 0.08:.3f});")
    lines.append(f"  \\node[halo, text=mtL5, anchor=north] at ({px_0:.3f},{py_fm - 0.25:.3f}) {{${num['barrier_ratio_mt_vs_base']:.1f}\\times$ barrier}};")

    # Clean 2-column legend in the open upper region above the barrier peak (F > 6.5)
    lxD1, lxD2, lyD = xB + 0.60, xB + 3.32, yBot + hBot - 0.18
    lines.append(f"  \\draw[mtInk, dashed, line width=1.05pt] ({lxD1:.3f},{lyD:.3f}) -- ++(0.36,0) node[note, anchor=west] {{base ($\\gamma=1$)}};")
    lines.append(f"  \\draw[mtL2, line width=1.15pt] ({lxD2:.3f},{lyD:.3f}) -- ++(0.36,0) node[note, anchor=west] {{$\\gamma=0.8$ alone}};")
    lines.append(f"  \\draw[mtL5, line width=1.35pt] ({lxD1:.3f},{lyD - 0.46:.3f}) -- ++(0.36,0) node[note, anchor=west] {{$\\gamma=0.8+V^{{\\mathrm{{mt}}}}$}};")
    lines.append(f"  \\draw[mtRew, fill=white, line width=0.80pt] ({lxD2 + 0.18:.3f},{lyD - 0.46:.3f}) circle (1.65pt) ++(0.18,0) node[note, anchor=west] {{reweighted}};")

    # Axes & ticks for Panel D
    lines.append(f"  \\draw[ax] ({xB:.3f},{yBot + hBot:.3f}) -- ({xB:.3f},{yBot:.3f}) -- ({xB + w:.3f},{yBot:.3f});")
    for xv in (-4, -2, 0, 2, 4):
        px = xB + (xv - xd_lo) / (xd_hi - xd_lo) * w
        lines.append(f"  \\draw[tick] ({px:.3f},{yBot:.3f}) -- ({px:.3f},{yBot - 0.09:.3f}) node[tlab, anchor=north, yshift=-1pt] {{${xv}$}};")
    for fv in (0, 2, 4, 6, 8):
        py = yBot + (fv - fd_lo) / (fd_hi - fd_lo) * hBot
        lines.append(f"  \\draw[tick] ({xB:.3f},{py:.3f}) -- ({xB - 0.09:.3f},{py:.3f}) node[tlab, anchor=east] {{${fv}$}};")
    lines.append(f"  \\node[alab, rotate=90] at ({xB - 0.74:.3f},{yBot + 0.5 * hBot:.3f}) {{landscape $-\\ln p(x_L)$}};")
    lines.append(f"  \\node[alab] at ({xB + 0.5 * w:.3f},{yBot - 0.78:.3f}) {{terminal position $x_L$}};")

    lines.append(r"\end{tikzpicture}")
    lines.append(
        r"\caption{Mechanism of the multithermal path-weight bias $V^{\mathrm{mt}}(u)$ on the analytic double well "
        r"(single replica at $\gamma=0.8$, $N_\lambda=5$ exponents $\lambda_q\in\{0,-0.25,-0.5,-0.75,-1\}$, "
        r"with no CV bias and no replica exchange). "
        r"(A)~Two denoising paths (top) and their cumulative path variable "
        r"$u_i(k)=\sum_{j\le k}[m_i L_j-\frac{1}{2}m_i^2 G_j]$ (bottom). "
        r"A path that follows the score into a well ends near $x_L="
        + f"{x_cold:.2f}"
        + r"$ with $u_{\mathrm{cold}}="
        + f"{u_cold:.2f}"
        + r"$, whereas a path whose noises oppose the score across the basin split lands on the barrier "
        r"($x_L="
        + f"{x_hot:.2f}"
        + r"$) with $u_{\mathrm{hot}}="
        + f"{u_hot:.2f}"
        + r"$. "
        r"(B)~Construction of $V^{\mathrm{mt}}(u)$ (\cref{si:s1:mt}) as the smooth lower envelope (purple) of the "
        r"five calibrated linear potentials $\lambda_q u-\Delta f_q+\ln N_\lambda$ (dashed, blue to orange); "
        r"proposing the barrier path over the well path lowers the bias by $\Delta V^{\mathrm{mt}}="
        + f"{vh - vc:.2f}"
        + r"$, giving a Metropolis acceptance boost of $e^{-\Delta V^{\mathrm{mt}}}="
        + f"{np.exp(vc - vh):.1f}"
        + r"$. "
        r"(C)~Resulting expanded path-weight distribution: weighting $p_0(u)$ (dashed) by $e^{-V^{\mathrm{mt}}(u)}$ "
        r"forms an equal-weight mixture of five virtual sub-ensembles $\frac{1}{5}p_q(u)$ (shaded, $20\%$ occupancy each, "
        r"spanning $\mathbb{E}_q[u]="
        + f"{num['component_u_means'][0]:.2f}"
        + r"$ to $"
        + f"{num['component_u_means'][-1]:.2f}"
        + r"$), matching the empirical distribution of $512{,}000$ TPS samples "
        r"under $V^{\mathrm{mt}}$ (open circles). "
        r"(D)~Consequence on the terminal double-well landscape: biasing $u$ alone raises barrier occupancy ($|x_L|<0.4$) "
        r"from $"
        + f"{num['barrier_base'] * 100:.2f}"
        + r"\%$ (base, dashed) and $"
        + f"{num['barrier_g08'] * 100:.2f}"
        + r"\%$ ($\gamma=0.8$ alone, blue) to $"
        + f"{num['barrier_mt'] * 100:.2f}"
        + r"\%$ ($" + f"{num['barrier_ratio_mt_vs_base']:.1f}" + r"\times$ base, orange) while broadening the wells; "
        r"reweighting by $e^{V^{\mathrm{mt}}(u)-u}$ (green circles) recovers the base landscape.}"
    )
    lines.append(r"\label{fig:si-multithermal}")
    lines.append(r"\end{figure*}")
    return "\n".join(lines) + "\n"


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = compute_all()
    tex = build_tikz(data)
    PAPER_FIG.write_text(tex)
    (OUT_DIR / "multithermal_numbers.json").write_text(json.dumps(data["numbers"], indent=2) + "\n")
    print("Wrote", PAPER_FIG)
    print(json.dumps(data["numbers"], indent=2))


if __name__ == "__main__":
    main()
