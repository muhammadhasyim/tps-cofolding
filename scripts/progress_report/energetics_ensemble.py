#!/usr/bin/env python
"""Energetics of the sampled ensembles of the frozen matrix: reweighted energy histograms, clash tails and the
configurational temperature.

Stages (each per cell; outputs under ``outputs/analysis/energetics_freeze_20261020/<target>/<method>/``):

``select``  The cell's kept replica-0 rows with the paper's weights (``experiment_ensembles.load_cell``), joined to
            the coordinates of its terminal ensemble (``join``; the map CVs must agree), labelled by basin of the
            pooled map (``convergence_basins.basin_of``). About ``--n`` rows are drawn by Poisson sampling with
            inclusion probability ``q_i = min(1, N pi_i)``, ``pi_i`` half uniform over the kept rows (tails, the far
            regions a biased cell visits) and half proportional to the importance weight (precision of reweighted
            means), raised so that every basin expects at least ``--basin-floor`` rows. Every estimate weighs a drawn
            row by ``w_i / q_i`` (Horvitz-Thompson), so it is an estimate over the cell's whole reweighted ensemble.
``amaro``   AMARO (``physics/cv/amaro_energy.py``; protein heavy atoms, ligands masked) on the drawn rows: energy,
            |grad U|^2, Hutchinson Laplacian and virial, in chunks, resumable.
``report``  Weighted histograms, clash tails and kT_conf = <|grad U|^2>/<lap U> per cell and basin, with a bootstrap
            over blocks of rounds.

    PYTHONPATH=src:. python -m scripts.progress_report.energetics_ensemble select --target kinase --method iid
    PYTHONPATH=src:. python -m scripts.progress_report.energetics_ensemble amaro --target kinase --method iid --device cuda:0
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[2]
OUT = _REPO / "outputs/analysis/energetics_freeze_20261020"
NOFREEZE = _REPO / "outputs/ablation_5x11_af3_nofreeze"
AMARO_COLS = ("amaro_energy", "amaro_force_sq", "amaro_laplacian", "amaro_virial")
N_BLOCKS = 10


def cell_of(target: str, method: str) -> tuple[str, Path | None]:
    """(method used by the paper's loaders, cell override): ``<m>_nofreeze`` reads the 1a9u runs without the freeze."""
    if method.endswith("_nofreeze"):
        base = method[: -len("_nofreeze")]
        return base, NOFREEZE / target / base
    return method, None


def out_dir(target: str, method: str) -> Path:
    return OUT / target / method


# ------------------------------------------------------------------------------------------------ select
def inclusion(w: np.ndarray, lab: np.ndarray, n_target: int, floor: int) -> np.ndarray:
    """Inclusion probabilities: half uniform, half proportional to ``w``, capped at 1, with a floor per basin."""
    n = w.size
    pi = 0.5 / n + 0.5 * w / w.sum()
    q = np.minimum(1.0, n_target * pi)
    for _ in range(20):  # redistribute what the cap removed
        free = q < 1.0
        miss = n_target - q.sum()
        if miss <= 1e-6 or not free.any():
            break
        q[free] = np.minimum(1.0, q[free] * (1.0 + miss / q[free].sum()))
    for b in np.unique(lab[lab > 0]):
        sel = lab == b
        want = min(float(floor), float(sel.sum()))
        for _ in range(20):
            have = q[sel].sum()
            if have >= want - 1e-6:
                break
            q[sel] = np.minimum(1.0, q[sel] * want / have)
    return q


def select(target: str, method: str, n_target: int, floor: int, mbar: bool, seed: int) -> None:
    from scripts.progress_report.convergence_basins import basin_of
    from scripts.progress_report.experiment_ensembles import join, load_cell
    from scripts.progress_report.render_paper_insets import Terminal

    m, cell = cell_of(target, method)
    t0 = time.time()
    d = load_cell(target, m, mbar, cell=cell)
    term = Terminal(d["cell"])
    di, ti = join(d, term)
    T = d["T"]
    dmax = {}
    for nm in (T["cv_x"], T["cv_y"]):
        if nm in term.names:
            dmax[nm] = float(np.nanmax(np.abs(d["cv"][di, d["names"].index(nm)] - term.col(nm)[ti])))
    lab, _flat = basin_of(d["cv"][di], d["names"], T)
    lw = d["lw"][di]
    w = np.exp(lw - lw.max())
    q = inclusion(w, lab, n_target, floor)
    rng = np.random.default_rng(seed)
    pick = np.flatnonzero(rng.random(q.size) < q)
    pick = pick[np.argsort(ti[pick])]  # terminal-file order: sequential reads of the memmap
    ew = w[pick] / q[pick]
    ew /= ew.sum()
    o = out_dir(target, method)
    o.mkdir(parents=True, exist_ok=True)
    np.savez(o / "selection.npz", term_row=ti[pick], round=d["step"][di][pick], walker=d["walker"][di][pick],
             lw=lw[pick], q=q[pick], w_est=ew, basin=lab[pick], cv=d["cv"][di][pick].astype(np.float32),
             cv_names=np.array(d["names"]))
    # the full-cell basin populations, for the check that the subsample reproduces them
    pops_full = {int(b): float(w[lab == b].sum() / w.sum()) for b in np.unique(lab)}
    pops_sub = {int(b): float(ew[lab[pick] == b].sum()) for b in np.unique(lab[pick])}
    meta = {"target": target, "method": method, "cell": str(d["cell"]), "template": str(term.template),
            "estimator": d["info"].get("estimator"), "frozen_all_kept": d["info"].get("frozen_all_kept"),
            "n_kept": int(len(d["lw"])), "n_joined": int(di.size), "terminal_rows": int(len(term.round)),
            "terminal_last_round": int(term.round.max()), "kept_last_round": int(d["step"].max()),
            "join_cv_maxdiff": dmax, "n_drawn": int(pick.size), "n_target": n_target, "basin_floor": floor,
            "kish_ess_full": float(w.sum() ** 2 / (w @ w)), "kish_ess_drawn": float(1.0 / (ew @ ew)),
            "basin_pop_full": pops_full, "basin_pop_drawn": pops_sub,
            "basin_n_drawn": {int(b): int((lab[pick] == b).sum()) for b in np.unique(lab[pick])},
            "seconds": round(time.time() - t0, 1)}
    (o / "selection.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: meta[k] for k in ("target", "method", "estimator", "n_kept", "n_joined", "terminal_last_round",
                                           "kept_last_round", "join_cv_maxdiff", "n_drawn", "basin_n_drawn",
                                           "basin_pop_full", "basin_pop_drawn", "seconds")}), flush=True)


# ------------------------------------------------------------------------------------------------ amaro
def amaro(target: str, method: str, device: str, chunk: int, max_atoms: int, probes: int, lap_n: int) -> None:
    """Energy, |grad U|^2 and virial on every drawn row; the Hutchinson Laplacian on ``lap_n`` of them (a uniform
    draw among the drawn rows, flagged ``lap_mask``), which is where kT_conf is read."""
    import torch

    from scripts.eval_cvs_on_checkpoints import _snapshot_table
    from scripts.progress_report.render_paper_insets import Terminal
    from tps_cofolding.physics.cv import amaro_energy as ae

    o = out_dir(target, method)
    meta = json.loads((o / "selection.json").read_text())
    sel = np.load(o / "selection.npz")
    rows = sel["term_row"]
    cell = Path(meta["cell"])
    term = Terminal(cell)
    table, n_live = _snapshot_table(cell)
    z, mask = ae.amaro_bead_types(table)
    dev = torch.device(device)
    ev = ae.AmaroEvaluator(z, mask, device=dev, model=ae.load_amaro_model(device=dev), hutchinson_probes=probes,
                           max_atoms_per_call=max_atoms, seed=0)
    path = o / "amaro.npz"
    if path.is_file():
        done = dict(np.load(path))
    else:
        done = {c: np.full(rows.size, np.nan) for c in AMARO_COLS}
        lap_mask = np.zeros(rows.size, dtype=bool)
        lap_mask[np.random.default_rng(1).choice(rows.size, size=min(lap_n, rows.size), replace=False)] = True
        done["lap_mask"] = lap_mask
    first = ["amaro_energy", "amaro_force_sq", "amaro_virial"]
    for cols, todo in ((first, np.arange(rows.size)), (["amaro_laplacian"], np.flatnonzero(done["lap_mask"]))):
        todo = todo[np.isnan(done[cols[0]][todo])]
        t0 = time.time()
        for k in range(0, todo.size, chunk):
            idx = todo[k:k + chunk]
            x = term.coords(rows[idx]).astype(np.float32)
            if x.shape[1] != n_live:
                raise RuntimeError(f"{cell}: terminal width {x.shape[1]} != snapshot width {n_live}")
            vals = ev.evaluate(torch.as_tensor(x, device=dev), need=cols)
            for c in cols:
                done[c][idx] = vals[c].detach().cpu().numpy()
            if (k // chunk) % 10 == 0 or k + chunk >= todo.size:
                np.savez(path, **done)
                print(f"{target}/{method} {cols[0]}: {k + len(idx)}/{todo.size}, "
                      f"{(time.time() - t0) / (k + len(idx)):.3f} s/structure", flush=True)
        np.savez(path, **done)
    (o / "amaro.json").write_text(json.dumps({"n_amaro_atoms": int(ev.n_atoms), "probes": probes, "lap_n": lap_n,
                                              "checkpoint": str(ae.default_amaro_checkpoint()),
                                              "max_atoms_per_call": max_atoms, "device": device}, indent=1))


# ------------------------------------------------------------------------------------------------ amber
#: The ligand whose own energetics are scored (the others are part of its environment); None: the last ligand.
SCORED_LIGAND = {"p38_gg5": "GG5", "p38_sb2_gg5": "GG5"}
AMBER_COLS = ("bond", "angle", "torsion", "lj", "coulomb", "lj_repulsive", "n_clash_atoms", "n_res", "lig_lj",
              "lig_coulomb", "lig_strain", "lig_min_dist", "lig_clashes", "lig_contacts_4A")


def amber(target: str, method: str, amber_n: int, tconf_n: int, platform: str, probes: int) -> None:
    """ff14SB + GAFF 2.11 on ``amber_n`` drawn rows (uniform among the drawn rows, ``amber_mask``) and the all-atom
    configurational-temperature ingredients on ``tconf_n`` of them (``tconf_mask``). Runs in the amber_ff
    environment; resumable."""
    from scripts.progress_report import amber_energy as ae

    o = out_dir(target, method)
    meta = json.loads((o / "selection.json").read_text())
    rows = np.load(o / "selection.npz")["term_row"]
    xyz = np.load(Path(meta["cell"]) / "tps_terminal_ensemble.npz", mmap_mode="r")["coords"]
    path = o / "amber.npz"
    if path.is_file():
        done = dict(np.load(path, allow_pickle=True))
    else:
        rng = np.random.default_rng(2)
        am = np.zeros(rows.size, dtype=bool)
        am[rng.choice(rows.size, size=min(amber_n, rows.size), replace=False)] = True
        tm = np.zeros(rows.size, dtype=bool)
        tm[rng.choice(np.flatnonzero(am), size=min(tconf_n, int(am.sum())), replace=False)] = True
        done = {c: np.full(rows.size, np.nan) for c in AMBER_COLS + ("force_sq", "laplacian")}
        done.update(amber_mask=am, tconf_mask=tm, worst=np.full(rows.size, "", dtype=object))
    lig = SCORED_LIGAND.get(target)
    t0, n0 = time.time(), 0
    todo = np.flatnonzero(done["amber_mask"] & np.isnan(done["bond"]))
    for k, i in enumerate(todo):
        try:
            r = ae.score(meta["template"], np.asarray(xyz[rows[i]], dtype=np.float64), scored_ligand=lig, platform=platform)
            for c in AMBER_COLS:
                if r.get(c) is not None:
                    done[c][i] = r[c]
            done["worst"][i] = json.dumps(r.get("worst_residues", []))
        except Exception as exc:  # noqa: BLE001
            print(f"  row {i}: {type(exc).__name__}: {exc}"[:200], flush=True)
        n0 += 1
        if k % 25 == 0 or k == todo.size - 1:
            np.savez(path, **done)
            print(f"{target}/{method} amber: {k + 1}/{todo.size}, {(time.time() - t0) / n0:.1f} s/structure", flush=True)
    t0, n0 = time.time(), 0
    todo = np.flatnonzero(done["tconf_mask"] & np.isnan(done["laplacian"]))
    for k, i in enumerate(todo):
        try:
            r = ae.tconf(meta["template"], np.asarray(xyz[rows[i]], dtype=np.float64), scored_ligand=lig,
                         platform=platform, probes=probes)
            done["force_sq"][i], done["laplacian"][i] = r["force_sq"], r["laplacian"]
        except Exception as exc:  # noqa: BLE001
            print(f"  tconf row {i}: {type(exc).__name__}: {exc}"[:200], flush=True)
        n0 += 1
        if k % 10 == 0 or k == todo.size - 1:
            np.savez(path, **done)
            print(f"{target}/{method} tconf: {k + 1}/{todo.size}, {(time.time() - t0) / n0:.1f} s/structure", flush=True)
    np.savez(path, **done)


# ------------------------------------------------------------------------------------------------ report
def block_boot_tconf(fsq, lap, w, rnd, n_boot=400, seed=0) -> tuple[float, float, float]:
    """kT_conf (K) with a bootstrap over N_BLOCKS blocks of rounds (16-84%)."""
    from scripts.amaro_boltzmann_report import t_conf

    ok = np.isfinite(fsq) & np.isfinite(lap)
    fsq, lap, w, rnd = fsq[ok], lap[ok], w[ok], rnd[ok]
    if fsq.size < 20:
        return float("nan"), float("nan"), float("nan")
    edges = np.quantile(rnd, np.linspace(0, 1, N_BLOCKS + 1))
    blk = np.clip(np.searchsorted(edges, rnd, side="right") - 1, 0, N_BLOCKS - 1)
    a = np.bincount(blk, weights=w * fsq, minlength=N_BLOCKS)
    b = np.bincount(blk, weights=w * lap, minlength=N_BLOCKS)
    pick = np.random.default_rng(seed).integers(0, N_BLOCKS, size=(n_boot, N_BLOCKS))
    from scripts.amaro_boltzmann_report import KB_KJ_PER_MOL_K as kb

    boots = a[pick].sum(1) / b[pick].sum(1) / kb
    lo, hi = np.nanquantile(boots, [0.16, 0.84])
    return t_conf(fsq, lap, w), float(lo), float(hi)


def wquant(x: np.ndarray, w: np.ndarray, qs) -> list[float]:
    ok = np.isfinite(x) & (w > 0)
    x, w = x[ok], w[ok]
    if not x.size:
        return [float("nan")] * len(qs)
    o = np.argsort(x)
    c = np.cumsum(w[o]) / w.sum()
    return [float(x[o][min(np.searchsorted(c, q), x.size - 1)]) for q in qs]


def tconf_block(fsq, lap, w, rnd) -> dict:
    t, lo, hi = block_boot_tconf(fsq, lap, w, rnd)
    return {"t_conf_K": t, "lo": lo, "hi": hi, "n": int((np.isfinite(fsq) & np.isfinite(lap)).sum())}


#: The high-energy tail cut for "T_conf without the tail": rows above the cell's weighted quantile TAIL_Q of energy.
TAIL_Q = 0.95
#: All-atom rows whose squared force exceeds this multiple of the weighted median are hard clashes (kT_conf "without outliers").
ALLATOM_OUTLIER = 20.0
KB_K = 0.0083144626  # kJ/(mol K)


def report(target: str, method: str) -> dict:
    """Per cell: weighted energy quantiles, the high-energy tail (where, which basin), and kT_conf overall, per basin
    and without the tail. AMARO energies are reported relative to the weighted median of the cell."""
    o = out_dir(target, method)
    sel = np.load(o / "selection.npz")
    w, rnd, lab = sel["w_est"], sel["round"], sel["basin"]
    out: dict = {"target": target, "method": method, "n_drawn": int(w.size)}
    if (o / "amaro.npz").is_file():
        a = np.load(o / "amaro.npz")
        e, fsq, lap = a["amaro_energy"], a["amaro_force_sq"], a["amaro_laplacian"]
        med = wquant(e, w, [0.5])[0]
        cut = wquant(e, w, [TAIL_Q])[0]
        tail = e > cut
        out["amaro"] = {
            "n_energy": int(np.isfinite(e).sum()), "energy_median": med,
            "energy_q": dict(zip(("q01", "q10", "q50", "q90", "q99"), (v - med for v in wquant(e, w, [0.01, 0.1, 0.5, 0.9, 0.99])))),
            "force_sq_q": dict(zip(("q10", "q50", "q90"), wquant(fsq, w, [0.1, 0.5, 0.9]))),
            "t_conf": tconf_block(fsq, lap, w, rnd),
            "t_conf_without_tail": tconf_block(fsq[~tail], lap[~tail], w[~tail], rnd[~tail]),
            "tail_cut_rel": cut - med,
            "tail_by_basin": {int(b): float(w[tail & (lab == b)].sum() / max(w[tail].sum(), 1e-300)) for b in np.unique(lab)},
            "basins": {int(b): {"pop": float(w[lab == b].sum()), "n": int((lab == b).sum()),
                                "energy_q50_rel": wquant(e[lab == b], w[lab == b], [0.5])[0] - med,
                                "t_conf": tconf_block(fsq[lab == b], lap[lab == b], w[lab == b], rnd[lab == b])}
                       for b in np.unique(lab)},
        }
    if (o / "amber.npz").is_file():
        b = np.load(o / "amber.npz", allow_pickle=True)
        m = np.isfinite(b["bond"])
        wa = np.where(m, w, 0.0)
        per_res = lambda k: b[k] / b["n_res"]  # noqa: E731
        am = {"n": int(m.sum())}
        for k, x in (("lj_rep_per_res", per_res("lj_repulsive")), ("strain_per_res", (b["bond"] + b["angle"]) / b["n_res"]),
                     ("torsion_per_res", per_res("torsion")), ("clash_atoms", b["n_clash_atoms"]), ("lig_lj", b["lig_lj"]),
                     ("lig_coulomb", b["lig_coulomb"]), ("lig_strain", b["lig_strain"]), ("lig_min_dist", b["lig_min_dist"])):
            am[k] = dict(zip(("q10", "q50", "q90", "q99"), wquant(x, wa, [0.1, 0.5, 0.9, 0.99])))
        am["frac_with_clash"] = float(wa[m & (b["n_clash_atoms"] > 0)].sum() / max(wa.sum(), 1e-300))
        am["frac_lig_clash"] = float(wa[m & (b["lig_clashes"] > 0)].sum() / max(wa.sum(), 1e-300))
        # residues named among the worst five of a structure, weighted share of the ensemble
        from collections import Counter

        cnt: Counter = Counter()
        for i in np.flatnonzero(m):
            for name, val in json.loads(str(b["worst"][i]) or "[]"):
                if val > 100.0:
                    cnt[name] += float(wa[i])
        tot = max(wa.sum(), 1e-300)
        am["worst_residues"] = [[k, v / tot] for k, v in cnt.most_common(10)]
        tm = np.isfinite(b["laplacian"])
        if tm.any():
            fsq_b, lap_b = b["force_sq"], b["laplacian"]
            am["t_conf_allatom"] = tconf_block(fsq_b, lap_b, w, rnd)
            # the mean of |grad U|^2 has no finite scale once one structure is a hard clash: also the ensemble without
            # the structures whose squared force exceeds ALLATOM_OUTLIER times the weighted median, and the weighted
            # median of the per-structure ratio
            med_f = wquant(fsq_b[tm], w[tm], [0.5])[0]
            out_row = tm & (fsq_b > ALLATOM_OUTLIER * med_f)
            keep = tm & ~out_row
            am["t_conf_allatom_without_outliers"] = tconf_block(fsq_b[keep], lap_b[keep], w[keep], rnd[keep])
            am["outlier_weight"] = float(w[out_row].sum() / max(w[tm].sum(), 1e-300))
            am["n_outliers"] = int(out_row.sum())
            am["median_ratio_K"] = wquant(fsq_b[tm] / lap_b[tm], w[tm], [0.5])[0] / KB_K
        out["amber"] = am
    (o / "report.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in out if k in ("target", "method")} |
                     {"T_amaro": out.get("amaro", {}).get("t_conf"), "T_amber": out.get("amber", {}).get("t_conf_allatom")}), flush=True)
    return out


TARGETS = ("chignolin", "kinase", "cryptic", "p38_apo", "mek1", "1a9u", "p38_gg5", "p38_sb2_gg5")
METHODS = ("iid", "opes_metad", "opes_explore", "composite_metad", "composite_explore", "opes_metad_nofreeze",
           "opes_explore_nofreeze")


def _means(o: Path):
    """Weighted means of |grad U|^2 and laplacian U over a cell's rows that have both (weights renormalised), or None."""
    if not ((o / "amaro.npz").is_file() and (o / "selection.npz").is_file()):
        return None
    a, w = np.load(o / "amaro.npz"), np.load(o / "selection.npz")["w_est"]
    ok = np.isfinite(a["amaro_force_sq"]) & np.isfinite(a["amaro_laplacian"])
    if ok.sum() < 20:
        return None
    w = w[ok] / w[ok].sum()
    return float(w @ a["amaro_force_sq"][ok]), float(w @ a["amaro_laplacian"][ok])


def _fmt(d) -> str:
    if d and np.isfinite(d.get("t_conf_K", np.nan)):
        return f"{d['t_conf_K']:.0f} [{d['lo']:.0f}-{d['hi']:.0f}]"
    return "-"


def summary() -> None:
    """Everything that exists so far, whatever the gaps: per cell kT_conf (AMARO, protein part) and AMBER clash
    fractions; per target the kT_conf pooled over the available methods (each cell's weights renormalised, ratio of
    the summed means) with the range when each method is left out, and the list of missing cells."""
    from scripts.amaro_boltzmann_report import KB_KJ_PER_MOL_K as kb

    rows, per_target = [], {}
    for t in TARGETS:
        have, missing = {}, []
        for m in METHODS:
            o = out_dir(t, m)
            if not (o / "selection.npz").is_file():
                if not m.endswith("nofreeze") or t == "1a9u":
                    missing.append(m)
                continue
            has = (o / "amaro.npz").is_file() or (o / "amber.npz").is_file()
            rows.append(report(t, m) if has else {"target": t, "method": m})
            mu = _means(o)
            if mu:
                have[m] = mu
        pooled = None
        if have:

            def pool(ms):
                return sum(have[m][0] for m in ms) / sum(have[m][1] for m in ms) / kb

            loo = [pool([x for x in have if x != m]) for m in have] if len(have) > 1 else []
            pooled = {"methods": sorted(have), "t_conf_K": pool(list(have)),
                      "leave_one_method_out_K": [min(loo), max(loo)] if loo else None}
        per_target[t] = {"pooled_amaro": pooled, "missing_selection": missing}
    (OUT / "energetics_summary.json").write_text(json.dumps({"cells": rows, "targets": per_target}, indent=1))
    print(f"{'target':14s}{'method':22s}{'AMARO kT_conf (K)':22s}{'no tail':16s}{'E q10..q90 (kJ/mol)':22s}"
          f"{'AMBER clash frac':20s}{'AMBER kT_conf':14s}")
    for r in rows:
        a, b = r.get("amaro", {}), r.get("amber", {})
        eq = a.get("energy_q")
        e_txt = f"{eq['q10']:.0f}..{eq['q90']:.0f}" if eq else "-"
        c_txt = f"{b['frac_with_clash']:.2f} (n={b['n']})" if b else "-"
        print(f"{r['target']:14s}{r['method']:22s}{_fmt(a.get('t_conf')):22s}{_fmt(a.get('t_conf_without_tail')):16s}"
              f"{e_txt:22s}{c_txt:20s}{_fmt(b.get('t_conf_allatom')):14s}")
    for t, d in per_target.items():
        p = d["pooled_amaro"]
        txt = (f"{p['t_conf_K']:.0f} K over {p['methods']}, leave-one-method-out {p['leave_one_method_out_K']}"
               if p else "none yet")
        miss = f"; no selection yet for {d['missing_selection']}" if d["missing_selection"] else ""
        print(f"{t}: pooled AMARO kT_conf {txt}{miss}")


def figure(targets: list[str]) -> None:
    """One row per target: weighted AMARO energy histograms by method (relative to the i.i.d. median) and kT_conf by
    method with its block-bootstrap range."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from scripts.progress_report.paper_figures import MCOL, MNAME, TNAME

    plt.rcParams.update({"font.size": 7, "font.family": "serif", "axes.linewidth": 0.5, "pdf.fonttype": 42})
    methods = ("iid", "opes_metad", "opes_explore", "composite_metad", "composite_explore")
    fig, axes = plt.subplots(len(targets), 2, figsize=(6.75, 1.9 * len(targets)), squeeze=False,
                             gridspec_kw={"width_ratios": [2.2, 1], "wspace": 0.3, "hspace": 0.55})
    for row, t in enumerate(targets):
        ax, bx = axes[row]
        ref = None
        p = out_dir(t, "iid") / "amaro.npz"
        if p.is_file():
            ref = wquant(np.load(p)["amaro_energy"], np.load(out_dir(t, "iid") / "selection.npz")["w_est"], [0.5])[0]
        for k, m in enumerate(methods):
            o = out_dir(t, m)
            if not (o / "amaro.npz").is_file():
                continue
            w = np.load(o / "selection.npz")["w_est"]
            a = np.load(o / "amaro.npz")
            e = a["amaro_energy"] - (ref if ref is not None else 0.0)
            ok = np.isfinite(e)
            if ok.sum() < 50:
                continue
            lo, hi = np.nanquantile(e[ok], [0.001, 0.999])
            ax.hist(e[ok], bins=np.linspace(lo, hi, 70), weights=w[ok] / w[ok].sum(), histtype="step", lw=0.9,
                    color=MCOL[m], label=MNAME[m], log=True)
            r = json.loads((o / "report.json").read_text()) if (o / "report.json").is_file() else report(t, m)
            tc = r.get("amaro", {}).get("t_conf", {})
            if np.isfinite(tc.get("t_conf_K", np.nan)):
                bx.errorbar([k], [tc["t_conf_K"]], yerr=[[tc["t_conf_K"] - tc["lo"]], [tc["hi"] - tc["t_conf_K"]]],
                            fmt="o", ms=3, color=MCOL[m], capsize=2, lw=0.8)
        ax.set_title(TNAME.get(t, t).replace("\\_", "_"), fontsize=7, loc="left")
        ax.set_xlabel("AMARO energy relative to the i.i.d. median (kJ/mol)")
        ax.set_ylabel("reweighted share")
        bx.axhspan(320, 450, color="0.9", lw=0)
        bx.set_xticks(range(len(methods)), [MNAME[m].replace(" ", "\n") for m in methods], fontsize=5)
        bx.set_ylabel(r"$T_{\mathrm{conf}}$ (K)")
        for z in (ax, bx):
            for s in ("top", "right"):
                z.spines[s].set_visible(False)
        if row == 0:
            ax.legend(frameon=False, fontsize=5, loc="upper right")
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "fig_energetics_amaro.pdf", bbox_inches="tight")
    fig.savefig(OUT / "fig_energetics_amaro.png", bbox_inches="tight", dpi=180)
    print("wrote", OUT / "fig_energetics_amaro.pdf")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["select", "amaro", "amber", "report", "figure", "summary"])
    ap.add_argument("--amber-n", type=int, default=400)
    ap.add_argument("--tconf-n", type=int, default=50)
    ap.add_argument("--platform", default="CUDA")
    ap.add_argument("--target", default=None)
    ap.add_argument("--method", nargs="+", default=[])
    ap.add_argument("--cells", nargs="+", default=[], help="target:method pairs, processed in order")
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--basin-floor", type=int, default=300)
    ap.add_argument("--mbar", action="store_true", help="epoch MBAR for OPES cells whose bias moved after burn-in")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--max-atoms", type=int, default=1 << 16)
    ap.add_argument("--probes", type=int, default=1)
    ap.add_argument("--lap-n", type=int, default=3000, help="drawn rows that also get the Laplacian (kT_conf)")
    a = ap.parse_args()
    if a.stage == "summary":
        summary()
        return
    if a.stage == "figure":
        figure([c for c in (a.cells or [a.target]) if c])
        return
    cells = [(a.target, m) for m in a.method] + [tuple(c.split(":", 1)) for c in a.cells]
    for t, m in cells:
        try:
            if a.stage == "select":
                select(t, m, a.n, a.basin_floor, a.mbar, a.seed)
            elif a.stage == "amaro":
                amaro(t, m, a.device, a.chunk, a.max_atoms, a.probes, a.lap_n)
            elif a.stage == "amber":
                amber(t, m, a.amber_n, a.tconf_n, a.platform, max(a.probes, 4))
            else:
                report(t, m)
        except Exception as exc:  # noqa: BLE001 - one bad cell must not stop the batch
            print(f"FAILED {t}/{m}: {type(exc).__name__}: {exc}", flush=True)


if __name__ == "__main__":
    main()
