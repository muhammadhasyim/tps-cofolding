"""Src kinase OPES MetaD (Fig. 3 panel): epoch-MBAR overlap, conditioning and sensitivity to the number of epochs, on
the fixed frames of the published panel.

Frames: the cell's rows up to round ``R_FIX`` (asserted ``N_ROWS``), the campaign's burn-in cut at that round (each
rung's first 40% in ``mc_step`` order; asserted ``N_KEPT`` kept), exactly as ``panel_bias_timing_check``.

States. The bias never froze, so every kept sample was drawn under its own round's bank. An epoch layout of ``n``
epochs (``epoch_mbar.epoch_layout``, evenly spaced in rounds over the depositing phase, representative = the bank
seen at the epoch's middle round, snapped to a journaled round) replaces each sample's drawn-under bank by its epoch's
representative bank: the *representative-bias approximation*. Its per-sample error is measured directly,
``delta_n = u_rep(n)(x_n) - u_drawn(x_n)`` (kBT), with ``u_drawn`` the journal's pre-deposit bias of the sample's
round (``mbar_weights.pre_deposit_rows``). Reduced potentials ``u_k(x) = V_k(s(x)) / kBT`` (sign: state ``k`` samples
``p_0(x) exp(-u_k(x)) / Z_k``), MBAR ``f_k = -log Z_k`` (gauge ``f_0 = 0``), base-state weights
``log w_n = -log sum_k N_k exp(f_k - u_k(x_n))``, pooled over walkers and rounds.

Stages (``--stage``):

* ``a``  load the frames, replay the deposit journal once (verified row by row as in ``epoch_mbar.replay_journal``,
  and the final bank against the live one) with snapshots at every representative round of every layout, evaluate
  each sampled state's bank on the kept samples, and save them: ``frames.npz``, ``u/u_round_<r>.npy``,
  ``layouts.json``. Expensive (one journal replay, one bank evaluation per sampled state).
* ``b``  per layout: MBAR, overlap matrix ``O_ij = N_j sum_n W_ni W_nj`` (``physics.mbar.mbar_overlap_matrix``),
  its eigenvalues (``1 - lambda_2`` is the spectral gap), connectedness of the state graph at overlap thresholds, the
  conditioning of ``I - O`` on its non-null subspace, the analytic (independent-sample) SE of the f_k, the
  representative-bias mismatch, and the surface with the Src tour stops, against bias-before-draw SNIS. Cheap.
* ``c``  bootstrap over contiguous blocks of rounds (the kept rows' round quantiles), MBAR re-solved for every
  replicate (normaliser estimation included), paired with bias-before-draw SNIS on the same replicate. ``--time-only``
  runs two replicates per layout and reports the time.

    PYTHONPATH=src:. python -m scripts.progress_report.src_epoch_mbar --stage a|b|c [--boot 100 --blocks 10]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from scripts.progress_report.basin_fes_by_method import SEL  # noqa: E402
from scripts.progress_report.convergence_basins import burnin_mask  # noqa: E402
from scripts.progress_report.panel_bias_timing_check import (  # noqa: E402
    DRAWN_CAP, block_ids, centres, kish, norm, q, rows_of, stops, surface)

OUT = _REPO / "outputs/analysis/src_epoch_mbar"
TARGET = "kinase"
R_FIX, N_ROWS, N_KEPT = 5561, 628_393, 377_035
LAYOUTS = (5, 10, 20)
THRESHOLDS = (0.01, 0.03, 0.1)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def stage_a() -> None:
    from scripts.progress_report import mbar_weights
    from tps_cofolding.evaluation.tps.epoch_mbar import (assign_epoch_states, epoch_layout, evaluate_bank_kbt,
                                                         load_journal_records, replay_journal)

    T = json.loads(SEL.read_text())[TARGET]
    t0 = time.time()
    d = rows_of(TARGET, T)
    live = d["step"] <= R_FIX
    keep = burnin_mask(d["step"], d["ridx"], R_FIX, d["burnin"]) & np.isfinite(d["post"]) & np.isfinite(d["pre"])
    assert int(live.sum()) == N_ROWS, live.sum()
    assert int(keep.sum()) == N_KEPT, keep.sum()
    kidx = np.flatnonzero(keep)
    _, extra = mbar_weights._extra_terms(d["rows"])
    extra = np.asarray(extra, dtype=float)[kidx] if extra is not None else np.zeros(kidx.size)
    scale = np.array([float((d["scales"] or {}).get(int(k), 1.0)) for k in d["ridx"][kidx]])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "u").mkdir(exist_ok=True)
    np.savez(OUT / "frames.npz", kept_row=kidx, step=d["step"][kidx], cv=d["cv"][kidx], lw_pre=d["pre"][kidx],
             lw_post=d["post"][kidx], extra=extra, scale=scale, names=np.array(d["names"]))
    log(f"frames: {N_ROWS} rows to round {R_FIX}, {N_KEPT} kept ({time.time() - t0:.0f}s); "
        f"extra terms max |.| {np.abs(extra).max():.3g}, bias scales {np.unique(scale)}")
    ck = Path(d["dump_path"]).parent
    live_bank, source = mbar_weights._live_bank(ck, d["cell"])
    records = load_journal_records(ck / "rank_000" / "deposit_journal.jsonl", max_step=R_FIX, replica_idx=0)
    jsteps = sorted({int(r.mc_step) for r in records})
    last_dep = jsteps[-1] if live_bank.update_until is None else min(jsteps[-1], int(live_bank.update_until))
    layouts = {n: epoch_layout(jsteps[0], last_dep, n, available_steps=jsteps) for n in LAYOUTS}
    snaps = sorted({int(r) for _, reps in layouts.values() for r in reps})
    log(f"journal: {len(records)} records, rounds {jsteps[0]}..{jsteps[-1]}, last deposit {last_dep}, "
        f"live bank from {source}; {len(snaps)} snapshot rounds")
    t1 = time.time()
    rep = replay_journal(records, live_bank, snapshot_steps=snaps)
    log(f"replay: {rep.n_checked} rows checked, max |dV| {rep.max_abs_err_kbt:.2e} kT ({time.time() - t1:.0f}s)")
    cvk = d["cv"][kidx]
    rng = np.random.default_rng(0)
    pick = np.sort(rng.choice(kidx.size, size=20_000, replace=False))
    fin_err = float(np.abs(evaluate_bank_kbt(rep.final, cvk[pick]) - evaluate_bank_kbt(live_bank, cvk[pick])).max())
    log(f"final replayed bank vs live: max |dV| {fin_err:.2e} kT on 20000 kept CVs")
    step_k = d["step"][kidx]
    info = {"r_fix": R_FIX, "n_rows": N_ROWS, "n_kept": N_KEPT, "live_bank": source, "n_records": rep.n_records,
            "n_checked": rep.n_checked, "journal_max_abs_err_kbt": rep.max_abs_err_kbt,
            "final_vs_live_max_abs_err_kbt": fin_err, "last_deposit_round": last_dep, "layouts": {}}
    for n, (starts, reps) in layouts.items():
        sos = assign_epoch_states(step_k, starts, last_dep)
        sampled = np.unique(sos)
        assert sampled.max() < len(reps), "no kept sample should fall after the last deposit"
        info["layouts"][str(n)] = {"starts": starts.tolist(), "reps": reps.tolist(),
                                   "sampled_states": sampled.tolist(),
                                   "n_k": [int((sos == k).sum()) for k in sampled]}
        for k in sampled:
            r = int(reps[k])
            f = OUT / "u" / f"u_round_{r}.npy"
            if not f.is_file():
                t2 = time.time()
                np.save(f, evaluate_bank_kbt(rep.banks[r], cvk))
                log(f"  bank of round {r} on {kidx.size} samples ({rep.banks[r].n_kernels} kernels, "
                    f"{time.time() - t2:.0f}s)")
    (OUT / "layouts.json").write_text(json.dumps(info, indent=1))
    log(f"stage a done ({time.time() - t0:.0f}s)")


def _layout_u(info: dict, n: int, F: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[int]]:
    from tps_cofolding.evaluation.tps.epoch_mbar import assign_epoch_states

    L = info["layouts"][str(n)]
    sos = assign_epoch_states(F["step"], np.asarray(L["starts"]), info["last_deposit_round"])
    sampled = L["sampled_states"]
    reps = [int(L["reps"][k]) for k in sampled]
    u = np.stack([F["scale"] * np.load(OUT / "u" / f"u_round_{r}.npy") + F["extra"] for r in reps])
    state = np.searchsorted(np.asarray(sampled), sos)  # row of u_kn of each sample's own state
    n_k = np.bincount(state, minlength=len(sampled)).astype(float)
    return u, n_k, state, reps


def _components(O: np.ndarray, thr: float) -> int:
    S = 0.5 * (O + O.T) >= thr
    seen, comps = set(), 0
    for i in range(len(O)):
        if i in seen:
            continue
        comps += 1
        todo = [i]
        while todo:
            j = todo.pop()
            if j in seen:
                continue
            seen.add(j)
            todo.extend(int(k) for k in np.flatnonzero(S[j]) if k not in seen)
    return comps


def stage_b() -> None:
    from tps_cofolding.physics.mbar import (mbar_free_energy_uncertainties, mbar_log_weights, mbar_overlap_matrix,
                                            solve_mbar_free_energies)

    T = json.loads(SEL.read_text())[TARGET]
    info = json.loads((OUT / "layouts.json").read_text())
    F = dict(np.load(OUT / "frames.npz"))
    names = [str(x) for x in F["names"]]
    cv2 = F["cv"][:, [names.index(T["cv_x"]), names.index(T["cv_y"])]]
    Fpre, Fpost = surface(cv2, norm(F["lw_pre"]), T), surface(cv2, norm(F["lw_post"]), T)
    ref = stops(Fpost, T)  # the published stops (post weights, these frames)
    drawn = np.isfinite(Fpost) & (Fpost <= DRAWN_CAP)
    xc, yc = centres(T)
    res = {"frames": {k: info[k] for k in ("r_fix", "n_rows", "n_kept")},
           "replay": {k: info[k] for k in ("n_records", "n_checked", "journal_max_abs_err_kbt",
                                           "final_vs_live_max_abs_err_kbt", "live_bank")},
           "pre_snis": {"kish_ess": kish(norm(F["lw_pre"])),
                        "f_at_stops_rel_B": {s: float(Fpre[ref[s]] - Fpre[ref["B"]]) for s in "AC"}},
           "layouts": {}}
    surfaces = {}
    for n in LAYOUTS:
        t0 = time.time()
        u, n_k, state, reps = _layout_u(info, n, F)
        sol = solve_mbar_free_energies(u, n_k, backend="numpy")
        f = sol.free_energies
        lw = mbar_log_weights(u, n_k, f, backend="numpy")
        O = mbar_overlap_matrix(u, n_k, f)
        ev = np.sort(np.linalg.eigvals(O).real)[::-1]
        nonnull = 1.0 - ev[1:]
        se = mbar_free_energy_uncertainties(u, n_k, f)
        # the drawn-under reduced potential is the bias-before-draw SNIS log weight (a V_pre / kBT + extra terms)
        delta = u[state, np.arange(u.shape[1])] - F["lw_pre"]
        W = norm(lw)
        Fm = surface(cv2, W, T)
        surfaces[n] = Fm
        ok = drawn & np.isfinite(Fm) & np.isfinite(Fpre)
        sm = stops(Fm, T)
        res["layouts"][str(n)] = {
            "reps_sampled": reps, "n_k": n_k.astype(int).tolist(), "f_k": [round(float(v), 5) for v in f],
            "converged": bool(sol.converged), "gradient_norm": float(sol.gradient_norm),
            "n_iterations": int(sol.n_iterations), "kish_ess": kish(W),
            "overlap_matrix": [[round(float(v), 5) for v in row] for row in O],
            "overlap_eigenvalues": [round(float(v), 6) for v in ev],
            "spectral_gap_1_minus_lambda2": float(nonnull[0]) if nonnull.size else None,
            "cond_I_minus_O_nonnull": float(nonnull.max() / nonnull.min()) if nonnull.size else None,
            "adjacent_overlap_min": float(min(min(O[i, i + 1], O[i + 1, i]) for i in range(len(O) - 1)))
            if len(O) > 1 else None,
            "components_at": {str(t): _components(O, t) for t in THRESHOLDS},
            "se_f_last_minus_first_independent_kbt": float(se[0, -1]),
            "mismatch_rep_minus_drawn_kbt": {"q2.5_16_50_84_97.5": q(delta), "abs_median": float(np.median(np.abs(delta))),
                                             "abs_q99": float(np.percentile(np.abs(delta), 99)),
                                             "abs_max": float(np.abs(delta).max()),
                                             "by_state_abs_max": [float(np.abs(delta[state == k]).max())
                                                                  for k in range(len(reps))]},
            "surface_vs_pre_snis_kbt": {"max_abs": float(np.abs((Fm - Fpre)[ok]).max()),
                                        "median_abs": float(np.median(np.abs((Fm - Fpre)[ok]))),
                                        "n_abs_gt_0p1": int((np.abs((Fm - Fpre)[ok]) > 0.1).sum()),
                                        "n_abs_gt_0p5": int((np.abs((Fm - Fpre)[ok]) > 0.5).sum()), "bins": int(ok.sum())},
            "f_at_stops_rel_B": {s: float(Fm[ref[s]] - Fm[ref["B"]]) for s in "AC"},
            "stops_A": {s: [round(10 * xc[i], 3), round(10 * yc[j], 3)] for s, (i, j) in sm.items()},
            "seconds": round(time.time() - t0, 1)}
        log(f"layout {n}: states {len(reps)}, f_k {np.round(f, 4).tolist()}, gap {res['layouts'][str(n)]['spectral_gap_1_minus_lambda2']}, "
            f"mismatch |d| median {np.median(np.abs(delta)):.4f} max {np.abs(delta).max():.3f} kT ({time.time() - t0:.0f}s)")
    for a, b in ((5, 10), (10, 20), (5, 20)):
        ok = drawn & np.isfinite(surfaces[a]) & np.isfinite(surfaces[b])
        d = np.abs(surfaces[a] - surfaces[b])[ok]
        res[f"surface_{a}_vs_{b}_epochs_kbt"] = {"max_abs": float(d.max()), "median_abs": float(np.median(d))}
    (OUT / "stage_b.json").write_text(json.dumps(res, indent=1))
    log(f"wrote {OUT / 'stage_b.json'}")


def stage_c(n_boot: int, n_blocks: int, time_only: bool, seed: int) -> None:
    from tps_cofolding.physics.mbar import mbar_log_weights, solve_mbar_free_energies

    T = json.loads(SEL.read_text())[TARGET]
    info = json.loads((OUT / "layouts.json").read_text())
    F = dict(np.load(OUT / "frames.npz"))
    names = [str(x) for x in F["names"]]
    cv2 = F["cv"][:, [names.index(T["cv_x"]), names.index(T["cv_y"])]]
    ref = stops(surface(cv2, norm(F["lw_post"]), T), T)
    blk = block_ids(F["step"], n_blocks)
    members = [np.flatnonzero(blk == b) for b in range(n_blocks)]
    rng = np.random.default_rng(seed)
    picks = [rng.integers(0, n_blocks, n_blocks) for _ in range(2 if time_only else n_boot)]
    out = {"n_blocks": n_blocks, "n_boot": len(picks), "seed": seed, "time_only": time_only, "layouts": {}}
    for n in LAYOUTS:
        u, n_k, state, reps = _layout_u(info, n, F)
        rows: dict[str, list] = {}
        t0 = time.time()
        for p in picks:
            idx = np.concatenate([members[b] for b in p])
            ub = u[:, idx]
            nk = np.bincount(state[idx], minlength=len(reps)).astype(float)
            live_states = nk > 0
            ub, nk = ub[live_states], nk[live_states]
            sol = solve_mbar_free_energies(ub, nk, backend="numpy")
            lw = mbar_log_weights(ub, nk, sol.free_energies, backend="numpy")
            Fm = surface(cv2[idx], norm(lw), T)
            Fp = surface(cv2[idx], norm(F["lw_pre"][idx]), T)
            for s in "AC":
                rows.setdefault(f"f{s}_rel_B_mbar", []).append(float(Fm[ref[s]] - Fm[ref["B"]]))
                rows.setdefault(f"f{s}_rel_B_pre", []).append(float(Fp[ref[s]] - Fp[ref["B"]]))
                rows.setdefault(f"f{s}_rel_B_mbar_minus_pre", []).append(rows[f"f{s}_rel_B_mbar"][-1] - rows[f"f{s}_rel_B_pre"][-1])
            rows.setdefault("f_last_minus_first", []).append(float(sol.free_energies[-1] - sol.free_energies[0]))
            rows.setdefault("converged", []).append(bool(sol.converged))
        sec = (time.time() - t0) / len(picks)
        out["layouts"][str(n)] = {"seconds_per_replicate": round(sec, 2),
                                  "all_converged": bool(all(rows["converged"])),
                                  **{k: q(v) for k, v in rows.items() if k != "converged"}}
        log(f"layout {n}: {len(picks)} replicates, {sec:.1f}s each")
    name = "stage_c_timing.json" if time_only else f"stage_c_blocks{n_blocks}.json"
    (OUT / name).write_text(json.dumps(out, indent=1))
    log(f"wrote {OUT / name}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--stage", choices=("a", "b", "c"), required=True)
    ap.add_argument("--boot", type=int, default=100)
    ap.add_argument("--blocks", type=int, default=10)
    ap.add_argument("--time-only", action="store_true")
    ap.add_argument("--seed", type=int, default=20261020)
    a = ap.parse_args()
    if a.stage == "a":
        stage_a()
    elif a.stage == "b":
        stage_b()
    else:
        stage_c(a.boot, a.blocks, a.time_only, a.seed)


if __name__ == "__main__":
    main()
