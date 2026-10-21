"""The model's sampled ensembles against experimental structures, per cell and per method (Part B1/B2 of the
experiment check).

For one target and one method this reads every kept sample of the cell, weights it with the paper's estimator, joins
the weights to the coordinates of the cell's terminal ensemble, superposes every structure on the target's rigid core,
and accumulates weighted per-residue C-alpha moments per basin/region and per block of rounds. Nothing is subsampled.

Weights (``load_cell``): the CV dump's rows with
* the bias in force before each draw (``mbar_weights.pre_deposit_rows``), one normalisation over all walkers,
  each rung's first 40% of rounds dropped (``convergence_basins.burnin_mask``);
* i.i.d.: uniform; OPES: SNIS, which equals epoch MBAR when every kept sample was drawn under the frozen bias,
  otherwise epoch MBAR over replayed bias epochs (``--mbar-unfrozen``); ladders: the untempered rung by SNIS.
Join: replica-0 dump rows to terminal-ensemble rows on (round, walker); the map CVs must agree on every joined row.

Outputs ``outputs/analysis/experiment_check/ensembles/<target>__<method>.npz`` (accumulators) and ``.json`` (summary):
* per label L (``all``, each basin, each region) and block b: ``S0[L,b]`` sum of weights, ``S1[L,b,r,:]`` weighted
  mean position sums, ``S2[L,b,r]`` weighted sum of squared norms, in the core frame of the first crystal;
* per label and crystal state: weighted histograms of the C-alpha RMSD over the target's measured region.

    PYTHONPATH=src:. python -m scripts.progress_report.experiment_ensembles --target cryptic --method iid
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[2]
OUT = _REPO / "outputs/analysis/experiment_check/ensembles"
N_BLOCKS = 20
CHUNK = 2048
RMSD_BINS = np.arange(0.0, 40.0001, 0.05)

#: Per target: the two experimental states (model atom order where cached), the superposition core and the measured
#: region (model residue numbers, chain A), and the pooled basin map name.
TARGETS = {
    "cryptic": {
        "states": {"1EXM": "cache/bm_targets/pilot/cryptic_apo_native_x1.npz",
                   "1TUI": "cache/bm_targets/pilot/cryptic_gdp_form_native_x1.npz"},
        "core": [(211, 403)], "measure": [(1, 210)], "chain": "A"},
    "kinase": {
        "states": {"2SRC": "cache/bm_targets/pilot/kinase_dfg_in_native_x1.npz",
                   "1Y57": "cache/bm_targets/pilot/kinase_dfg_out_native_x1.npz"},
        "core": [(186, 220), (241, 320), (354, 440)], "measure": [(221, 240), (321, 353)], "chain": "A",
        # the cached 2SRC reference holds phosphotyrosine 527 (model 446) 103.5 A from its position in the real
        # entry (every other C-alpha agrees to 1e-5 A); no CV reads it, and the readouts mask it
        "bad_ref_residues": {"2SRC": [446]}},
}
#: p38alpha (UniProt = model + 3; the model sequence is 1A9U chain A 4-354): the C-lobe frame without the lipid-pocket
#: elements (UniProt 113-188, 203-229, 263-288, 299-323) and the lipid-pocket elements as the measured region (UniProt
#: 189-202 alphaEF/alphaF loop, 230-262 MAPK insert, 289-298 L15); crystals read as C-alpha from mmCIF by residue number
_P38 = {"states": {"1A9U": "outputs/analysis/experiment_check/refs/1A9U.cif",
                   "3HVC": "outputs/analysis/experiment_check/refs/3HVC.cif"},
        "core": [(110, 185), (200, 226), (260, 285), (296, 320)], "measure": [(186, 199), (227, 259), (286, 295)],
        "chain": "A", "uniprot_offset": 3}
TARGETS.update({t: dict(_P38) for t in ("p38_gg5", "p38_sb2_gg5", "p38_apo", "1a9u")})


def load_state(path: Path, ca: dict, n_atoms: int, cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    """A crystal state in the model's atom order: from a cache npz (all atoms), or from mmCIF as C-alpha only, matched
    by residue number (model = author number - ``uniprot_offset``); unmatched atoms are masked."""
    if path.suffix == ".npz":
        z = np.load(path)
        return np.asarray(z["x1"])[0], np.asarray(z["atom_mask"]).reshape(-1).astype(bool)
    import gemmi

    st = gemmi.read_structure(str(path))
    st.remove_alternative_conformations()
    x, m = np.zeros((n_atoms, 3)), np.zeros(n_atoms, bool)
    off = cfg.get("uniprot_offset", 0)
    for r in st[0][cfg["chain"]]:
        a = r.find_atom("CA", "*")
        k = r.seqid.num - off
        if a is not None and k in ca and r.het_flag == "A":
            x[ca[k]], m[ca[k]] = a.pos.tolist(), True
    return x, m


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def residues(spans):
    return [r for a, b in spans for r in range(a, b + 1)]


def kabsch_batch(P: np.ndarray, Q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rotations R (n,3,3), centroids cp (n,3), cq (3,) superposing each P[i] (k,3) onto Q (k,3)."""
    cp = P.mean(1)
    cq = Q.mean(0)
    H = np.einsum("nki,kj->nij", P - cp[:, None], Q - cq)
    U, _s, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(np.einsum("nij,njk->nik", np.swapaxes(Vt, 1, 2), np.swapaxes(U, 1, 2))))
    D = np.zeros((len(P), 3, 3))
    D[:, 0, 0] = 1
    D[:, 1, 1] = 1
    D[:, 2, 2] = d
    R = np.einsum("nji,njk,nlk->nil", Vt, D, U)  # V D U^T
    return R, cp, cq


def apply(X: np.ndarray, R: np.ndarray, cp: np.ndarray, cq: np.ndarray) -> np.ndarray:
    return np.einsum("nij,naj->nai", R, X - cp[:, None]) + cq


def load_cell(target: str, method: str, mbar_unfrozen: bool, cell: Path | None = None) -> dict:
    """Kept replica-0 rows of a cell with the paper's weights (log), their round, walker and CVs.

    ``cell`` overrides the matrix cell (e.g. the 1a9u OPES runs without the occupancy freeze)."""
    from scripts.plot_ablation_5x11_system_fes import COMPOSITE_METHODS, _newest_cv_dump_json, _shoot_fes
    from scripts.progress_report import mbar_weights
    from scripts.progress_report.basin_fes_by_method import SEL, cell_dir
    from scripts.progress_report.convergence_basins import burnin_mask
    from scripts.progress_report.fes2d import campaign_yaml_for, fes_spec_from_campaign
    from tps_cofolding.evaluation.tps.oneopes_fes import filter_replica_samples, reweight_log_weights_pooled

    T = json.loads(SEL.read_text())[target]
    cell = Path(cell) if cell is not None else cell_dir(target, method, T.get("archived") or [])
    dump_path = _newest_cv_dump_json(cell)
    p4 = _shoot_fes()
    spec = fes_spec_from_campaign(campaign_yaml_for(target, method))
    dump = json.loads(dump_path.read_text(encoding="utf-8"))
    names = [str(n) for n in (dump.get("stored_cv_names") or dump.get("dump_cvs") or [])]
    rows = filter_replica_samples(dump.get("samples") or [])
    del dump["samples"]
    if method in COMPOSITE_METHODS:
        rows = [r for r in rows if int(r.replica_idx) == 0]  # ladders: the untempered rung (the paper's estimator)
    scales = p4.bias_scale_by_replica(dump) or None
    kw = dict(burnin_fraction=0.0, kbt0=p4.KBT, policy=p4.SNIS_POLICY, tempering_mode=dump.get("tempering_mode"),
              bias_scale_by_replica=scales)
    if method == "iid":
        lw = np.zeros(len(rows))
        info = {"estimator": "uniform"}
    else:
        rows_pre, pinfo = mbar_weights.pre_deposit_rows(rows, dump_path)
        lw = np.asarray(reweight_log_weights_pooled(rows_pre, **kw), dtype=np.float64)
        info = {"estimator": "snis_pre", "pre_info": {k: v for k, v in pinfo.items() if k != "journal"}}
    step = np.array([r.mc_step for r in rows], dtype=np.int64)
    ridx = np.array([r.replica_idx for r in rows], dtype=np.int64)
    walker = np.array([r.walker_idx for r in rows], dtype=np.int64)
    # i.i.d. draws are independent: every draw is kept (the paper's i.i.d. counts); every other cell drops each
    # rung's first 40% of rounds
    burnin = 0.0 if method == "iid" else float(spec.burnin)
    keep = burnin_mask(step, ridx, int(step.max()), burnin) & np.isfinite(lw)
    frozen_all = all(r.frozen_bias_kbt is not None or r.frozen_total_bias_kbt is not None
                     for r, k in zip(rows, keep) if k)
    if method.startswith("opes") and not frozen_all and mbar_unfrozen:
        cw = mbar_weights.alt_weights(rows, method=method, dump=dump, dump_path=dump_path, cell_dir=cell, keep=keep,
                                      snis_raw=lw, estimator="mbar", normalization="pooled",
                                      bias_scale_by_replica=scales, log=log)
        lw = np.where(keep, cw.log_w, -np.inf)
        info = {"estimator": cw.estimator_used, "mbar": {k: v for k, v in cw.info.items()
                                                         if k in ("mbar", "n_epochs", "epoch_rounds",
                                                                  "last_deposit_round", "replay_check")}}
    info.update({"frozen_all_kept": bool(frozen_all), "burnin": burnin, "dump": str(dump_path)})
    k = np.flatnonzero(keep)
    return {"T": T, "cell": cell, "names": names, "lw": lw[k], "step": step[k], "walker": walker[k],
            "cv": np.array([rows[i].cv for i in k], dtype=np.float64), "info": info}


def join(d: dict, term) -> tuple[np.ndarray, np.ndarray]:
    """Indices (into d's kept rows, into the terminal ensemble) of rows present in both."""
    key = {(int(s), int(w)): i for i, (s, w) in enumerate(zip(d["step"], d["walker"]))}
    ti, di = [], []
    for j, (r, w) in enumerate(zip(term.round, term.walker)):
        i = key.get((int(r), int(w)))
        if i is not None:
            ti.append(j)
            di.append(i)
    return np.asarray(di, dtype=np.int64), np.asarray(ti, dtype=np.int64)


def run(target: str, method: str, mbar_unfrozen: bool, limit: int | None) -> None:
    from scripts.progress_report.basin_fes_by_method import REGIONS, in_region
    from scripts.progress_report.convergence_basins import basin_of
    from scripts.progress_report.render_paper_insets import Terminal

    t0 = time.time()
    cfg = TARGETS[target]
    d = load_cell(target, method, mbar_unfrozen)
    log(f"{target}/{method}: {len(d['lw'])} kept rows, estimator {d['info']['estimator']} ({time.time() - t0:.0f}s)")
    term = Terminal(d["cell"])
    di, ti = join(d, term)
    names = d["names"]
    T = d["T"]
    bx, by = names.index(T["cv_x"]), names.index(T["cv_y"])
    tx, ty = term.names.index(T["cv_x"]), term.names.index(T["cv_y"])
    cv_err = float(np.max(np.abs(d["cv"][di][:, [bx, by]] - term.cv[ti][:, [tx, ty]]))) if len(di) else float("nan")
    log(f"joined {len(di)} of {len(d['lw'])} kept rows to the terminal ensemble ({len(term.round)} rows); "
        f"max |dCV| {cv_err:.2e}")
    if limit:
        di, ti = di[:limit], ti[:limit]
    order = np.argsort(ti)  # read the memmap in file order
    di, ti = di[order], ti[order]
    lw = d["lw"][di]
    w = np.exp(lw - lw.max())
    cvxy = d["cv"][di][:, [bx, by]]
    lab = basin_of(d["cv"][di], names, T)[0]
    labels = ["all"] + [f"basin{k}" for k in range(1, len(T["basins"]) + 1)]
    masks = [np.ones(len(di), bool)] + [lab == k for k in range(1, len(T["basins"]) + 1)]
    for name, r in REGIONS.get(target, {}).items():
        labels.append(f"region_{name}")
        masks.append(in_region(cvxy, r))
    edges = np.quantile(d["step"][di], np.linspace(0, 1, N_BLOCKS + 1))
    blk = np.clip(np.searchsorted(edges, d["step"][di], side="right") - 1, 0, N_BLOCKS - 1)
    # C-alpha columns of the model, core and measured sets, and the crystal states in the model's atom order
    idx = term.atom_index()
    ca = {r: i for (c, r, a), i in idx.items() if c == cfg["chain"] and a == "CA"}
    resn = sorted(ca)
    core = [ca[r] for r in residues(cfg["core"]) if r in ca]
    meas = [ca[r] for r in residues(cfg["measure"]) if r in ca]
    n_atoms = max(idx.values()) + 1
    states = {sname: load_state(_REPO / path, ca, n_atoms, cfg) for sname, path in cfg["states"].items()}
    ref_name = next(iter(states))
    xref, mref = states[ref_name]
    core_ok = [c for c in core if mref[c]]
    caidx = np.array([ca[r] for r in resn])
    nres = len(resn)
    L = len(labels)
    S0 = np.zeros((L, N_BLOCKS))
    S1 = np.zeros((L, N_BLOCKS, nres, 3))
    S2 = np.zeros((L, N_BLOCKS, nres))
    H = {s: np.zeros((L, len(RMSD_BINS) - 1)) for s in states}
    t1 = time.time()
    for a in range(0, len(ti), CHUNK):
        sl = slice(a, a + CHUNK)
        X = term.coords(ti[sl])
        R, cp, cq = kabsch_batch(X[:, core_ok], xref[core_ok])
        Xa = apply(X[:, caidx], R, cp, cq)  # C-alpha in the reference crystal's core frame
        ws = w[sl]
        bs = blk[sl]
        for li, mk in enumerate(masks):
            mm = mk[sl]
            if not mm.any():
                continue
            wm = ws[mm]
            np.add.at(S0[li], bs[mm], wm)
            np.add.at(S1[li], bs[mm], wm[:, None, None] * Xa[mm])
            np.add.at(S2[li], bs[mm], wm[:, None] * (Xa[mm] ** 2).sum(-1))
        for sname, (xs, ms) in states.items():
            mset = [c for c in meas if ms[c]]
            cset = [c for c in core if ms[c]]
            Rs, cps, cqs = kabsch_batch(X[:, cset], xs[cset])
            Y = apply(X[:, mset], Rs, cps, cqs)
            rmsd = np.sqrt(((Y - xs[mset]) ** 2).sum(-1).mean(-1))
            hb = np.clip(np.searchsorted(RMSD_BINS, rmsd, side="right") - 1, 0, len(RMSD_BINS) - 2)
            for li, mk in enumerate(masks):
                mm = mk[sl]
                np.add.at(H[sname][li], hb[mm], ws[mm])
        if a // CHUNK % 25 == 0:
            done = min(a + CHUNK, len(ti))
            log(f"  {done}/{len(ti)} rows ({(time.time() - t1) / done * 1e3:.2f} ms/row)")
    OUT.mkdir(parents=True, exist_ok=True)
    stem = OUT / f"{target}__{method}"
    np.savez_compressed(f"{stem}.npz", S0=S0, S1=S1, S2=S2, labels=np.array(labels), resn=np.array(resn),
                        rmsd_bins=RMSD_BINS, **{f"H_{s}": h for s, h in H.items()},
                        **{f"ref_{s}": xs[caidx] for s, (xs, _m) in states.items()},
                        **{f"refmask_{s}": ms[caidx] for s, (_x, ms) in states.items()})
    summary = {"target": target, "method": method, "cell": str(d["cell"]), "info": d["info"],
               "n_kept": int(len(d["lw"])), "n_joined": int(len(di)), "max_abs_dcv": cv_err,
               "kish_ess": float(w.sum() ** 2 / (w @ w)), "labels": labels,
               "pop": {lab_: float(S0[i].sum() / S0[0].sum()) for i, lab_ in enumerate(labels)},
               "n_rows": {lab_: int(m.sum()) for lab_, m in zip(labels, masks)},
               "frame": f"C-alpha of the core, superposed on {ref_name}", "seconds": round(time.time() - t0, 1)}
    Path(f"{stem}.json").write_text(json.dumps(summary, indent=1, default=str))
    log(f"wrote {stem}.npz/.json ({time.time() - t0:.0f}s)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--target", required=True, choices=sorted(TARGETS))
    ap.add_argument("--method", required=True)
    ap.add_argument("--mbar-unfrozen", action="store_true", help="epoch MBAR for OPES cells whose bias moved after burn-in")
    ap.add_argument("--limit", type=int, default=None, help="only the first N joined rows (timing)")
    a = ap.parse_args()
    run(a.target, a.method, a.mbar_unfrozen, a.limit)


if __name__ == "__main__":
    main()
