#!/usr/bin/env python3
"""Unified-shooting rerun of the analytic 1D double-well calculations (Figure 1 & SI).

Upgrades the shooting move of ``core.py`` to the unified protocol without altering the archived v1 files:
1. Independent per-walker shooting indices ``k_w`` with ``p_zero = 0.02`` at ``k_w = 0`` and uniform weight across
   the remaining noisy steps ``{1, ..., n_active - 1}``.
2. When ``k_w == 0``, refreshes the initial seed ``x_{w,0}' = rho * x_{w,0} + sqrt(1 - rho^2) * s_0 * z_{0,w}``
   alongside all step innovations ``j >= 0``, making every single walker unconditionally ergodic on ``(x_0, eps)``.
3. Evaluates ``validation`` (``results.json``, ``tempering_statistics.json``), ``longer_comparison``
   (``longer_comparison_results.json``, ``figure1_numbers.json``), and ``replica_ladder_opes``
   (``replica_ladder_opes_results.json``, ``figure1_ladder_numbers.json``) directly against the unconditional base
   sampler reference (with independent ``x_0`` draws across all 80 walkers in the 10-replica exchange test).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from core import (
    HAVE_NUMBA,
    Bank,
    _tanh,
    exchange_log_ratio,
    generate,
    njit,
    schedule,
    statistics,
)
from longer_comparison import BIAS_ROUNDS, WINDOW, analyze_longer, dump, first_barrier_passage
from replica_ladder import analyze_ladder, plain, plan, verify_harmonic, write_json
from replica_ladder_opes import figure_numbers as ladder_figure_numbers
from validation import (
    bootstrap_stats,
    independent,
    save_json,
    serial,
    tempering_statistics,
    verify,
    weighted_summary,
)
from scipy.special import ndtr

HERE = Path(__file__).resolve().parent


def _propose_unified_loops(paths, eps, directions, z, z0, ks, rho, s, t, nu, eta, m, a=2.0, v=0.5):
    out = paths.copy()
    eout = eps.copy()
    dout = directions.copy()
    c_perp = np.sqrt(1.0 - rho * rho)
    for r in range(len(paths)):
        k = int(ks[r])
        prev = 0.0
        if k == 0:
            out[r, 0] = rho * paths[r, 0] + c_perp * s[0] * z0[r]
        else:
            y_prev = paths[r, k - 1] + eps[r, k - 1]
            q_prev = v + t[k - 1] * t[k - 1]
            prev = (-y_prev + a * np.tanh(a * y_prev / q_prev)) / q_prev
        for j in range(k, len(t)):
            d = nu[j] * prev
            e = 0.0
            if nu[j] > 0.0:
                oldxi = (eps[r, j] - m * directions[r, j]) / np.sqrt(nu[j])
                xi = rho * oldxi + c_perp * z[r, j]
                e = m * d + np.sqrt(nu[j]) * xi
            y = out[r, j] + e
            q = v + t[j] * t[j]
            u = (-y + a * np.tanh(a * y / q)) / q
            out[r, j + 1] = y + eta * (t[j] - s[j + 1]) * t[j] * u
            eout[r, j] = e
            dout[r, j] = d
            prev = u
    return out, eout, dout


def _propose_unified_numpy(paths, eps, directions, z, z0, ks, rho, s, t, nu, eta, m, a=2.0, v=0.5):
    out = paths.copy()
    eout = eps.copy()
    dout = directions.copy()
    c_perp = np.sqrt(1.0 - rho * rho)
    for r in range(len(paths)):
        k = int(ks[r])
        prev = 0.0
        if k == 0:
            out[r, 0] = rho * paths[r, 0] + c_perp * s[0] * z0[r]
        else:
            y_prev = paths[r, k - 1] + eps[r, k - 1]
            q_prev = v + t[k - 1] * t[k - 1]
            prev = (-y_prev + a * float(_tanh(a * y_prev / q_prev))) / q_prev
        for j in range(k, len(t)):
            d = nu[j] * prev
            e = 0.0
            if nu[j] > 0.0:
                oldxi = (eps[r, j] - m * directions[r, j]) / np.sqrt(nu[j])
                xi = rho * oldxi + c_perp * z[r, j]
                e = m * d + np.sqrt(nu[j]) * xi
            y = out[r, j] + e
            q = v + t[j] * t[j]
            u = (-y + a * float(_tanh(a * y / q))) / q
            out[r, j + 1] = y + eta * (t[j] - s[j + 1]) * t[j] * u
            eout[r, j] = e
            dout[r, j] = d
            prev = u
    return out, eout, dout


propose_unified = njit(cache=True)(_propose_unified_loops) if HAVE_NUMBA else _propose_unified_numpy


def sample_shoot_indices(rng: np.random.Generator, n_active: int, shape: tuple[int, ...], p_zero: float = 0.02) -> np.ndarray:
    if n_active <= 1:
        return np.zeros(shape, dtype=np.int64)
    is_zero = rng.random(shape) < p_zero
    rest = rng.integers(1, n_active, size=shape, dtype=np.int64)
    return np.where(is_zero, 0, rest)


def run_unified_validation(c: dict, p_zero: float = 0.02, progress: bool = True):
    rng = np.random.default_rng(c["seed"] + 1)
    s, t, nu = schedule(c)
    W = c["walkers"]
    L = len(t)
    n_act = int(np.count_nonzero(nu))
    total = c["adapt_rounds"] + c["equilibration_rounds"] + c["production_rounds"]
    x0 = rng.normal(0.0, s[0], W)
    p, e, d = generate(x0, rng.normal(size=(W, L)), s, t, nu, c["eta"], 0.0)
    bank = Bank(c)
    grid = bank.grid
    V = np.zeros((c["adapt_rounds"] + 1, len(grid)))
    P = V.copy()
    alpha = np.zeros((total, W))
    accepted = np.zeros((total, W), dtype=bool)
    prebias = np.zeros((total, W))
    delta = np.zeros((total, W))
    shoot = np.zeros((total, W), dtype=int)
    terminals = np.zeros((total, W))
    uniform = np.zeros((total, W))
    x0_refreshes = 0
    for r in range(total):
        ks = sample_shoot_indices(rng, n_act, (W,), p_zero=p_zero)
        shoot[r] = ks
        z = rng.normal(size=(W, L))
        z0 = rng.normal(size=W)
        pp, ep, dp = propose_unified(p, e, d, z, z0, ks, c["pcn_correlation"], s, t, nu, c["eta"], 0.0)
        oldV = bank.bias(p[:, -1])
        newV = bank.bias(pp[:, -1])
        if r == 0:
            oldV[:] = 0.0
            newV[:] = 0.0
        dv = newV - oldV
        ap = np.exp(np.minimum(0.0, -dv))
        u = rng.random(W)
        acc = u < ap
        x0_refreshes += int(np.sum(acc & (ks == 0)))
        p[acc] = pp[acc]
        e[acc] = ep[acc]
        d[acc] = dp[acc]
        alpha[r] = ap
        accepted[r] = acc
        prebias[r] = 0.0 if r == 0 else bank.bias(p[:, -1])
        delta[r] = dv
        uniform[r] = u
        terminals[r] = p[:, -1]
        if r < c["adapt_rounds"]:
            bank.deposit(p[:, -1], prebias[r], r)
            V[r + 1] = bank.V
            P[r + 1] = bank.P
        if progress and r % 2048 == 0:
            print(f"[unified validation] OPES round {r}/{total} (x0_refreshes={x0_refreshes})", flush=True)

    rrng = np.random.default_rng(c["seed"] + 3)
    n_ind = c["independent_samples"]
    base_ref, _ = independent(c, rrng, n_ind)
    hot_ref, hot_lw = independent(c, rrng, n_ind, gamma=c["gammas"][-1])
    refs = {"base": base_ref, "hot": hot_ref, "hot_logw": hot_lw, "n200_s20": base_ref}
    for steps, top in [(400, 20), (200, 40), (400, 40)]:
        refs[f"n{steps}_s{top}"] = independent(c, rrng, n_ind, steps=steps, smax=top)[0]
    init32 = rrng.normal(0.0, s[0], 32)
    z32 = rrng.normal(size=(32, L))
    refs["paired_paths"] = np.array([generate(init32, z32, s, t, nu, c["eta"], g - 1.0)[0] for g in c["gammas"]])

    arng = np.random.default_rng(c["seed"] + 4)
    start = c["adapt_rounds"] + c["equilibration_rounds"]
    x_prod = terminals[start:]
    w_prod = np.exp(prebias[start:])
    eval_grid = np.linspace(-5.0, 5.0, 401)
    target = 0.5 * ndtr((eval_grid - c["a"]) / np.sqrt(c["variance"])) + 0.5 * ndtr((eval_grid + c["a"]) / np.sqrt(c["variance"]))
    ref_summaries = {
        "analytic": np.r_[0.5, c["a"] ** 2 + c["variance"], target],
        "unconditional": weighted_summary(base_ref, np.ones_like(base_ref), eval_grid),
    }
    B = c["bootstrap_replicates"]
    baseboot = bootstrap_stats(base_ref, np.ones_like(base_ref), eval_grid, 128, B, arng)
    rows = {}
    datasets = [
        ("independent", base_ref, np.ones_like(base_ref), "analytic", 128),
        ("opes_raw", x_prod, np.ones_like(x_prod), "unconditional", 256),
        ("opes_reweighted", x_prod, w_prod, "unconditional", 256),
        ("tempered_raw", hot_ref, np.ones_like(hot_ref), "unconditional", 128),
        ("tempered_reweighted", hot_ref, np.exp(hot_lw - np.max(hot_lw)), "unconditional", 128),
    ]
    for name, xx, ww, ref_name, blk in datasets:
        est = weighted_summary(xx, ww, eval_grid)
        boot = bootstrap_stats(xx, ww, eval_grid, blk, B, arng)
        rb = ref_summaries[ref_name][None, :] if ref_name == "analytic" else baseboot
        dif = np.max(np.abs(boot[:, 2:] - rb[:, 2:]), axis=1)
        rows[name] = dict(
            basin=est[0],
            second_moment=est[1],
            basin_se=float(boot[:, 0].std(ddof=1)),
            second_moment_se=float(boot[:, 1].std(ddof=1)),
            cdf_distance=float(np.max(np.abs(est[2:] - ref_summaries[ref_name][2:]))),
            cdf_bootstrap_interval=np.quantile(dif, [0.025, 0.975]),
            reference=ref_name,
            block=blk,
            weight_ess=float(ww.sum() ** 2 / (ww * ww).sum()),
        )
    bootchecks = {str(b): bootstrap_stats(x_prod, w_prod, eval_grid, b, B, arng)[:, :2].std(axis=0, ddof=1) for b in c["block_lengths"]}
    sensitivity = []
    for key in ["n200_s20", "n400_s20", "n200_s40", "n400_s40"]:
        xx = refs[key]
        est = weighted_summary(xx, np.ones_like(xx), eval_grid)
        boot = bootstrap_stats(xx, np.ones_like(xx), eval_grid, 128, B, arng)
        sensitivity.append(dict(setting=key, basin=est[0], second_moment=est[1], second_moment_se=boot[:, 1].std(ddof=1), cdf_to_target=np.max(np.abs(est[2:] - target))))
    rw = np.exp(hot_lw)
    summary = dict(
        protocol="unified_shooting",
        shoot_p_zero=p_zero,
        independent_shoot_index=True,
        accepted_x0_refreshes=x0_refreshes,
        rows=rows,
        block_sensitivity=bootchecks,
        sensitivity=sensitivity,
        mean_path_weight=float(rw.mean()),
        mean_path_weight_se=float(rw.std(ddof=1) / np.sqrt(len(rw))),
        initial_draws=x0,
        final_initial_draws=p[:, 0].copy(),
        opes_acceptance=float(accepted[start:].mean()),
        freeze_round=c["adapt_rounds"],
        production_start=start,
        production_rounds=len(x_prod),
        kernel_count=len(bank.centers),
        tests=verify(c),
    )
    return serial(summary), serial(tempering_statistics(c, refs))


def figure1_numbers_unified(c: dict, runs: dict) -> dict:
    R = c["longer_rounds"]
    w = c["tps_opes_illustration"]["walker_index"]
    tps = runs["tps"]
    op = runs["gamma-inf"]
    s = tps["sigma"]
    L = len(s) - 1
    a, v = c["a"], c["variance"]
    split = int(np.nonzero(s ** 2 < a * a - v)[0][0])
    tt = np.arange(*WINDOW)
    x = tps["terminal"][tt, w]
    change = np.r_[False, np.sign(x[1:]) != np.sign(x[:-1])]
    whole = tps["terminal"][:, w]
    switch = np.r_[False, np.sign(whole[1:]) != np.sign(whole[:-1])]
    shoot_w = tps["shoot"][:, w]
    panel_a = dict(
        walker=w,
        rounds_half_open=list(WINDOW),
        split_step=split,
        split_progress=split / L,
        terminal=x.tolist(),
        shoot_index=shoot_w[tt].tolist(),
        basin_changes_in_window=int(change.sum()),
        basin_changes_with_shoot_before_split=float((shoot_w[switch] < split).mean()),
        shoot_before_split=float((shoot_w < split).mean()),
    )
    early_stop = min(c["trace_early_rounds"], R - c["longer_late_rounds"])
    late_start = R - c["longer_late_rounds"]
    rr = first_barrier_passage(op["terminal"][:, w], op["accepted"][:, w], early_stop)
    extent = max(np.max(np.abs(run["terminal"][:, w])) for run in (tps, op))
    limit = max(4.5, np.ceil(2 * extent) / 2)
    bins = np.arange(-limit, limit + 0.25, 0.5)
    panels = {}
    for name, run in [("tps", tps), ("opes", op)]:
        early = run["terminal"][:early_stop, w]
        late = run["terminal"][late_start:, w]
        panels[name] = dict(
            selected_terminal=run["terminal"][rr, w].tolist(),
            selected_alpha=run["alpha"][rr, w].tolist(),
            early_barrier_count=int(np.sum(abs(early) < 0.4)),
            late_barrier_count=int(np.sum(abs(late) < 0.4)),
            early_histogram=np.histogram(early, bins=bins)[0].tolist(),
            late_histogram=np.histogram(late, bins=bins)[0].tolist(),
            all_rounds_barrier_count=int(np.sum(abs(run["terminal"]) < 0.4)),
            all_rounds_samples=int(run["terminal"].size),
        )
    grid = op["bias_grid"]
    coarse = slice(None, None, 10)
    bias_rounds = [0, min(128, early_stop), early_stop, R]
    panels["opes"]["bias"] = dict(
        grid=grid[coarse].tolist(),
        rounds=bias_rounds,
        V=[op["bias"][r][coarse].tolist() for r in bias_rounds],
    )
    return dict(
        panel_A=panel_a,
        panels_B_C=dict(
            walker_index=w,
            rounds=rr.tolist(),
            shoot_indices=op["shoot"][rr, w].tolist(),
            trace_windows_half_open=[[0, early_stop], [late_start, R]],
            histogram_bins=bins.tolist(),
            barrier_interval=[-0.4, 0.4],
            illustration=op["illustration"],
            **panels,
        ),
    )


def run_unified_longer(c: dict, p_zero: float = 0.02, progress: bool = True):
    R = c["longer_rounds"]
    W = c["walkers"]
    s, t, nu = schedule(c)
    L = len(t)
    n_act = int(np.count_nonzero(nu))
    rng = np.random.default_rng(c["seed"] + 1)
    x0 = rng.normal(0.0, s[0], W)
    initial, initial_e, initial_d = generate(x0, rng.normal(size=(W, L)), s, t, nu, c["eta"], 0.0)
    keep_bias = set(BIAS_ROUNDS) | set(range(0, R + 1, 8192)) | {R}
    cfg_inf = dict(c, adapt_rounds=R, opes_gamma="inf", opes_barrier=12.0, comparison_late_rounds=c["longer_late_rounds"])
    st = dict(
        name="gamma-inf",
        cfg=cfg_inf,
        bank=Bank(cfg_inf),
        p=initial.copy(),
        e=initial_e.copy(),
        d=initial_d.copy(),
        bias={0: np.zeros(c["grid_points"])},
        terminal=np.zeros((R, W)),
        alpha=np.zeros((R, W)),
        accepted=np.zeros((R, W), bool),
        delta=np.zeros((R, W)),
        prebias=np.zeros((R, W)),
        snapshots={},
    )
    p, e, d = initial.copy(), initial_e.copy(), initial_d.copy()
    terminal = np.empty((R, W))
    shoot = np.empty((R, W), dtype=np.int64)
    uniform = np.empty((R, W))
    checkpoints = {1024, 32768, 65536, 98304, R}
    for r in range(R):
        ks = sample_shoot_indices(rng, n_act, (W,), p_zero=p_zero)
        shoot[r] = ks
        z = rng.normal(size=(W, L))
        z0 = rng.normal(size=W)
        u = rng.random(W)
        uniform[r] = u
        p, e, d = propose_unified(p, e, d, z, z0, ks, c["pcn_correlation"], s, t, nu, c["eta"], 0.0)
        terminal[r] = p[:, -1]

        bank = st["bank"]
        pp, ep, dp = propose_unified(st["p"], st["e"], st["d"], z, z0, ks, c["pcn_correlation"], s, t, nu, c["eta"], 0.0)
        oldV = bank.bias(st["p"][:, -1])
        newV = bank.bias(pp[:, -1])
        if r == 0:
            oldV[:] = 0.0
            newV[:] = 0.0
        delta_v = newV - oldV
        alpha_v = np.exp(np.minimum(0.0, -delta_v))
        acc = u < alpha_v
        st["p"][acc] = pp[acc]
        st["e"][acc] = ep[acc]
        st["d"][acc] = dp[acc]
        st["terminal"][r] = st["p"][:, -1]
        st["alpha"][r] = alpha_v
        st["accepted"][r] = acc
        st["delta"][r] = delta_v
        pre = bank.bias(st["p"][:, -1]) if r else np.zeros(W)
        st["prebias"][r] = pre
        bank.deposit(st["p"][:, -1], pre, r)
        if r + 1 in keep_bias:
            st["bias"][r + 1] = bank.V.copy()
        if r + 1 in checkpoints:
            st["snapshots"][str(r + 1)] = dict(
                bank.snapshot(), count=bank.count, mean=bank.mean, m2=bank.m2, lo=bank.lo, hi=bank.hi,
            )
        if progress and (r + 1) % 8192 == 0:
            print(f"[unified longer] {r + 1}/{R} rounds", flush=True)

    runs = {
        "tps": dict(
            x0=x0, initial=initial, initial_innovations=initial_e, terminal=terminal,
            shoot=shoot, uniform=uniform, sigma=s, alpha=np.ones((R, W)), accepted=np.ones((R, W), bool),
        ),
    }
    w = c["tps_opes_illustration"]["walker_index"]
    start = R - c["longer_late_rounds"]
    rr = []
    for target, tol in [(-2.0, 0.15), (-0.3, 0.12), (0.3, 0.12), (2.0, 0.15)]:
        valid = np.flatnonzero(st["accepted"][:, w] & (shoot[:, w] >= 70) & (abs(st["terminal"][:, w] - target) < tol))
        rr.append(int(valid[valid >= start][0]))
        start = rr[-1] + 1
    runs["gamma-inf"] = dict(
        x0=x0, initial=initial, initial_innovations=initial_e, terminal=st["terminal"],
        alpha=st["alpha"], accepted=st["accepted"], delta=st["delta"], prebias=st["prebias"],
        shoot=shoot, uniform=uniform, sigma=s, bias_grid=st["bank"].grid, bias=st["bias"],
        bank_checkpoints=st["snapshots"], cfg=st["cfg"],
        illustration=dict(
            walker_index=w, start_round=0, stop_round=R, selected_rounds=rr, bias_rounds=[0, 1024, 32768, R],
            selection_rule="Starting in the final quarter, first accepted states in chronological order within 0.15 of -2, 0.12 of -0.3, 0.12 of 0.3, and 0.15 of 2; require shoot index >=70.",
        ),
    )

    # Unconditional 1,048,576-path reference from N(0, s_0^2)!
    N_ref = c["longer_reference_samples"]
    ref_rng = np.random.default_rng(c["seed"] + 81)
    ref_term = np.empty(N_ref)
    for idx0 in range(0, N_ref, 8192):
        n = min(8192, N_ref - idx0)
        init_batch = ref_rng.normal(0.0, s[0], n)
        p_ref, _, _ = generate(init_batch, ref_rng.normal(size=(n, L)), s, t, nu, c["eta"], 0.0)
        ref_term[idx0 : idx0 + n] = p_ref[:, -1]
    ref_data = dict(terminal=ref_term, x0=x0, seed=c["seed"] + 81)
    summary = analyze_longer(c, runs, ref_data)
    summary["protocol"] = "unified_shooting"
    summary["shoot_p_zero"] = p_zero
    summary["independent_shoot_index"] = True
    return runs, summary, figure1_numbers_unified(c, runs)


def run_unified_opes_ladder(c: dict, p_zero: float = 0.02, progress: bool = True):
    cfg = c["replica_ladder"]
    harmonic = verify_harmonic(c)
    pl = plan(c)
    gs = np.array(pl["gammas"])
    G = len(gs)
    W = c["walkers"]
    R = cfg["rounds"]
    A = cfg["bias_rounds"]
    s, t, nu = schedule(c)
    L = len(t)
    active = nu > 0
    n_act = int(np.count_nonzero(active))
    rng = np.random.default_rng(c["seed"] + cfg["seed_offset"] + 1)
    arng = np.random.default_rng(c["seed"] + cfg["seed_offset"] + 5)
    srng = np.random.default_rng(c["seed"] + cfg["seed_offset"] + 2)
    # Unified protocol: independent initial x_0 ~ N(0, s_0^2) for every one of the G * W = 80 walkers!
    x0_all = rng.normal(0.0, s[0], size=(G, W))
    parts = [generate(x0_all[i], rng.normal(size=(W, L)), s, t, nu, c["eta"], g - 1.0) for i, g in enumerate(gs)]
    p, e, d = [np.stack([v[j] for v in parts]) for j in range(3)]
    labels = np.arange(G * W).reshape(G, W)
    bc = dict(c, opes_gamma=cfg["opes_gamma"], opes_barrier=cfg["opes_barrier"])
    banks = [Bank(bc) for _ in gs]
    for r in range(A):
        ks = sample_shoot_indices(arng, n_act, (G, W), p_zero=p_zero)
        z = arng.normal(size=(G, W, L))
        z0 = arng.normal(size=(G, W))
        u = arng.random((G, W))
        for i, g in enumerate(gs):
            pp, ep, dp = propose_unified(p[i], e[i], d[i], z[i], z0[i], ks[i], c["pcn_correlation"], s, t, nu, c["eta"], g - 1.0)
            dv = banks[i].bias(pp[:, -1]) - banks[i].bias(p[i, :, -1]) if r else np.zeros(W)
            alpha = np.exp(np.minimum(0.0, -dv))
            accept = u[i] < alpha
            p[i, accept] = pp[accept]
            e[i, accept] = ep[accept]
            d[i, accept] = dp[accept]
            pre = banks[i].bias(p[i, :, -1]) if r else np.zeros(W)
            banks[i].deposit(p[i, :, -1], pre, r)
        if progress and (r + 1) % 1024 == 0:
            print(f"[unified ladder] bias round {r + 1}/{A}", flush=True)

    frozen = dict(grid=banks[0].grid, V=np.array([b.V for b in banks]), gamma=bc["opes_gamma"], barrier=bc["opes_barrier"])
    bp, be, bd = p[0].copy(), e[0].copy(), d[0].copy()
    terminal = np.empty((R, G, W))
    base = np.empty((R, W))
    localterm = np.empty_like(terminal)
    local_alpha = np.empty_like(terminal)
    local_accepted = np.zeros_like(terminal, dtype=bool)
    uniform = np.empty_like(terminal)
    control_alpha = np.empty_like(base)
    control_accepted = np.zeros_like(base, dtype=bool)
    labs = np.empty((R + 1, G, W), dtype="int16")
    labs[0] = labels
    permutation = np.empty((R, G, W), dtype="int16")
    shoot = np.empty((R, G, W), dtype="int16")
    swaps = np.full((R, (G // 2) * W, 8), np.nan)
    counts = np.zeros(R, dtype="int16")
    maxanti = 0.0
    replay_error = 0.0
    checked = {0, 1, 127, R - 1}

    for r in range(R):
        ks = sample_shoot_indices(rng, n_act, (G, W), p_zero=p_zero)
        shoot[r] = ks.astype("int16")
        z = rng.normal(size=(G, W, L))
        z0 = rng.normal(size=(G, W))
        u = rng.random((G, W))
        uniform[r] = u

        pp, ep, dp = propose_unified(bp, be, bd, z[0], z0[0], ks[0], c["pcn_correlation"], s, t, nu, c["eta"], 0.0)
        alpha = np.exp(np.minimum(0.0, banks[0].bias(bp[:, -1]) - banks[0].bias(pp[:, -1])))
        accept = u[0] < alpha
        control_alpha[r] = alpha
        control_accepted[r] = accept
        bp[accept] = pp[accept]
        be[accept] = ep[accept]
        bd[accept] = dp[accept]
        base[r] = bp[:, -1]

        for i, g in enumerate(gs):
            pp, ep, dp = propose_unified(p[i], e[i], d[i], z[i], z0[i], ks[i], c["pcn_correlation"], s, t, nu, c["eta"], g - 1.0)
            alpha = np.exp(np.minimum(0.0, banks[i].bias(p[i, :, -1]) - banks[i].bias(pp[:, -1])))
            accept = u[i] < alpha
            local_alpha[r, i] = alpha
            local_accepted[r, i] = accept
            p[i, accept] = pp[accept]
            e[i, accept] = ep[accept]
            d[i, accept] = dp[accept]
        localterm[r] = p[:, :, -1]
        stat = statistics(e, d, nu)
        source = np.arange(G * W).reshape(G, W)
        n = 0
        for i in range(r % 2, G - 1, 2):
            j = i + 1
            for wi, wj in zip(srng.permutation(W), srng.permutation(W)):
                a_val, b_val = p[i, wi, -1], p[j, wj, -1]
                terms = [banks[i].bias(a_val), banks[i].bias(b_val), banks[j].bias(a_val), banks[j].bias(b_val)]
                lr = float(exchange_log_ratio(stat[i, wi], stat[j, wj], gs[i], gs[j], *terms))
                anti = lr + float(exchange_log_ratio(stat[j, wj], stat[i, wi], gs[i], gs[j], terms[1], terms[0], terms[3], terms[2]))
                maxanti = max(maxanti, abs(anti))
                alpha_s = float(np.exp(min(0.0, lr)))
                v_u = float(srng.random())
                acc_s = v_u < alpha_s
                swaps[r, n] = [i, wi, wj, lr, alpha_s, v_u, acc_s, labels[i, wi]]
                n += 1
                if acc_s:
                    for arr in [p, e, d, stat, labels, source]:
                        tmp = arr[i, wi].copy()
                        arr[i, wi] = arr[j, wj]
                        arr[j, wj] = tmp
        counts[r] = n
        permutation[r] = source
        labs[r + 1] = labels
        terminal[r] = p[:, :, -1]
        if r in checked:
            for i, g in enumerate(gs):
                zz = np.zeros((W, L))
                zz[:, active] = (e[i, :, active].T - (g - 1.0) * d[i, :, active].T) / np.sqrt(nu[active])
                replay, _, _ = generate(p[i, :, 0], zz, s, t, nu, c["eta"], g - 1.0)
                replay_error = max(replay_error, float(np.max(abs(replay - p[i]))))
                np.testing.assert_allclose(replay, p[i], atol=2e-11, rtol=1e-11)
        if progress and (r + 1) % 4096 == 0:
            print(f"[unified ladder] frozen exchange round {r + 1}/{R}", flush=True)

    records = dict(
        terminal=terminal, control_terminal=base, local_terminal=localterm,
        labels=labs, source_for_destination=permutation, shoot=shoot, swaps=swaps, swap_counts=counts,
        gammas=gs, local_alpha=local_alpha, local_accepted=local_accepted, local_uniform=uniform,
        control_alpha=control_alpha, control_accepted=control_accepted,
    )
    # Unconditional 1,048,576-path reference from N(0, s_0^2), weighted by exp(-V_0)!
    rrng = np.random.default_rng(c["seed"] + cfg["seed_offset"] + 3)
    ref = []
    for _ in range(cfg["reference_samples"] // 8192):
        pp, _, _ = generate(rrng.normal(0.0, s[0], 8192), rrng.normal(size=(8192, L)), s, t, nu, c["eta"], 0.0)
        ref.append(pp[:, -1])
    ref = np.concatenate(ref)
    ref_logw = -banks[0].bias(ref)
    summary = analyze_ladder(c, records, pl, ref, reference_logweights=ref_logw, frozen_bias=frozen)
    summary["protocol"] = "unified_shooting"
    summary["shoot_p_zero"] = p_zero
    summary["independent_shoot_index"] = True
    summary["harmonic_check"] = plain(harmonic)
    summary["verification"] = plain(dict(
        swap_ratio_antisymmetry_error=maxanti,
        destination_replay_max_error=replay_error,
        unconditional_independent_x0=True,
    ))
    return dict(records=records, summary=summary, frozen_bias=frozen, reference=ref, reference_logweights=ref_logw)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=Path("build_unified"))
    ap.add_argument("--config", type=Path, default=HERE / "config.json")
    ap.add_argument("--p-zero", type=float, default=0.02)
    args = ap.parse_args()

    c = json.loads(args.config.read_text(encoding="utf-8"))
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    val_res, temp_stats = run_unified_validation(c, p_zero=args.p_zero)
    save_json(out / "results.json", val_res)
    save_json(out / "tempering_statistics.json", temp_stats)

    _, longer_summary, fig1_nums = run_unified_longer(c, p_zero=args.p_zero)
    dump(out / "longer_comparison_results.json", longer_summary)
    dump(out / "figure1_numbers.json", fig1_nums)

    ladder_res = run_unified_opes_ladder(c, p_zero=args.p_zero)
    write_json(out / "replica_ladder_opes_results.json", ladder_res["summary"])
    write_json(out / "figure1_ladder_numbers.json", ladder_figure_numbers(c, ladder_res))

    print(f"All unified 1D double-well calculations completed in {time.time() - t0:.1f} s -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
