#!/usr/bin/env python
"""Figure 1 of the paper from the runs themselves: the paper condensed into six panels.

The theory panels are drawn from the EF-Tu cells (``cryptic``, Boltz-2, AF3 Algorithm 18) in
``outputs/ablation_5x11_af3/cryptic``; the result panels from the paper's own analysis outputs.

A  one generation of the shipped sampler: the denoising path a walker holds in its checkpoint
   (``replicas[w].trajectory``, 201 frames x 3,127 atoms), its noise schedule and the Rg along the path;
B  path sampling with OPES: one OPES MetaD walker's pocket RMSD over its 6,500 rounds with its structures at three
   of them (``replica0_terminals``), and the bias filling the landscape: F along the valley of the epoch-MBAR
   surface and F + V_t at successive rounds, the bank rebuilt by replaying the deposit journal through the bank's
   own update (``epoch_mbar.replay_journal``, checked row by row against the bias the walkers recorded);
C  tilt-tempered replica exchange: per-rung CV distributions over the 119-rung ladder of the Composite Explore
   cell, the measured swap acceptance of every neighbouring pair, and the epoch-MBAR free energy;
D  exploration against convergence: the free-energy error of every EF-Tu cell against compute, and over all
   targets each biased method's coverage gain and error relative to i.i.d. at equal compute
   (``convergence_agnostic``);
E  the case studies: each target's paper surface and inset (``paper_target_panels``);
F  against experiment and training data: per-residue motions against the crystal pair, distances to the nearest
   training entry and crystal, and measured against modelled free energies.

Stages (each writes ``outputs/analysis/fig1_realdata/data/<stage>.npz`` and is skipped when present):

    pixi run python scripts/paper/fig1_realdata.py extract [--stages path chain bias ladder fes motions buildup] [--force]
    pixi run python scripts/paper/fig1_realdata.py plot --out <paper>/figures
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
for p in (REPO, REPO / "scripts", REPO / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

TARGET = "cryptic"
CELLS = REPO / "outputs/ablation_5x11_af3" / TARGET
DATA = REPO / "outputs/analysis/fig1_realdata/data"
TOPO = REPO / "cache/boltz_prep/pilot/boltz_prep_eftu_cryptic/processed/structures/eftu_cryptic.npz"
DOMAINS = REPO / "cache/bm_targets/pilot/cryptic_domain_swing.json"
CONV = REPO / "outputs/analysis/convergence_agnostic" / f"{TARGET}.json"
BFES = REPO / "outputs/analysis/basin_fes" / f"{TARGET}.json"
RENDERS = REPO / "outputs/analysis/fig1_realdata/renders"
INSETS = REPO / "outputs/analysis/paper_insets"
#: The plane the EF-Tu cells bias and the paper draws: pocket RMSD to 1EXM and Rg, both in nm in the runs.
CV_X, CV_Y = 0, 1
#: Rounds at which panel C shows the bank (the last is replaced by the final depositing round).
BIAS_ROUNDS = (10, 150, 1500, None)
#: The walker of panel A (any walker's stored path is a full generation; walker 0 of the i.i.d. cell).
PATH_CELL, PATH_WALKER = "iid", 0
CHAIN_CELL = "opes_metad"
LADDER_CELL = "composite_explore"
FES_CELL = "opes_metad"
GRID_X = (0.0, 1.65, 132)
GRID_Y = (2.05, 2.42, 111)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def checkpoint(method: str) -> Path:
    d = CELLS / method / "checkpoints"
    return d / (d / "LATEST").read_text().strip()


def load_state(method: str) -> dict:
    import torch

    t = time.time()
    s = torch.load(checkpoint(method) / "rank_000" / "state.pt", map_location="cpu", mmap=True, weights_only=False)
    log(f"loaded {method} state.pt in {time.time() - t:.0f}s")
    return s


def atom_table() -> dict[str, np.ndarray]:
    """Chain, residue number, atom name and domain (1 = G domain I, 2 = domains II+III) of every live atom."""
    from tps_cofolding.io.boltz_npz_export import load_topo
    from tps_cofolding.physics.cv.live_atoms import LiveAtomTable

    t = LiveAtomTable.from_boltz_structure(load_topo(TOPO)[0])
    n = int(t.n_live)
    resseq = np.array([int(t.resseq[k]) for k in range(n)])
    name = np.array([str(t.atom_name[k]).upper() for k in range(n)])
    dom = json.loads(DOMAINS.read_text())
    domain = np.full(n, 2, dtype=np.int8)
    for lo, hi in dom["measure"]:
        domain[(resseq >= lo) & (resseq <= hi)] = 1
    return {"resseq": resseq, "name": name, "domain": domain, "n": np.array(n)}


def kabsch_onto(mob: np.ndarray, ref: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """``mob`` rotated and translated onto ``ref`` by the atoms ``idx``."""
    p, q = mob[idx], ref[idx]
    pc, qc = p.mean(0), q.mean(0)
    u, _, vt = np.linalg.svd((p - pc).T @ (q - qc))
    d = np.sign(np.linalg.det(u @ vt))
    return (mob - pc) @ (u @ np.diag([1.0, 1.0, d]) @ vt) + qc


def rg(x: np.ndarray) -> np.ndarray:
    """Unweighted radius of gyration of each frame (last two axes atoms x 3)."""
    c = x - x.mean(axis=-2, keepdims=True)
    return np.sqrt((c**2).sum(-1).mean(-1))


def read_dump(method: str) -> dict[str, np.ndarray]:
    d = json.loads((checkpoint(method) / "all_replicas_cv_dump.json").read_text())
    s = d["samples"]
    return {
        "names": np.array([str(n) for n in (d.get("stored_cv_names") or d.get("dump_cvs"))]),
        "step": np.fromiter((r["mc_step"] for r in s), dtype=np.int32, count=len(s)),
        "walker": np.fromiter((r["walker_idx"] for r in s), dtype=np.int32, count=len(s)),
        "rung": np.fromiter((r["replica_idx"] for r in s), dtype=np.int32, count=len(s)),
        "cv": np.asarray([r["cv"] for r in s], dtype=np.float32),
    }


# ------------------------------------------------------------------------------------------------------ stages
def stage_path() -> dict:
    """A: the denoising path walker PATH_WALKER holds, every frame superposed on its terminal by the Cα."""
    atoms = atom_table()
    n = int(atoms["n"])
    ca = np.flatnonzero(atoms["name"] == "CA")
    s = load_state(PATH_CELL)
    rep = s["replicas"][PATH_WALKER]
    traj = rep["trajectory"][:, 0, :n, :].double().numpy()
    final = traj[-1]
    aligned = np.stack([kabsch_onto(f, final, ca) for f in traj])
    n_w, last = len(s["replicas"]), int(s["completed_round"])
    idx = (last - 1) * n_w + PATH_WALKER
    sample = s["replica0_samples"][idx]
    term = s["replica0_terminals"][idx][:n].double().numpy()
    match = float(np.sqrt(((kabsch_onto(term, final, ca)[ca] - final[ca]) ** 2).sum(1).mean()))
    log(f"path: walker {PATH_WALKER} round {last}; terminal vs stored x_L Cα RMSD {match:.2e} Å; "
        f"sample CV {np.round(sample['cv'], 3).tolist()}")
    out = {
        "ca": aligned[:, ca].astype(np.float32),
        "domain": atoms["domain"][ca],
        "sigma": rep["sigmas"].double().numpy(),
        "noise_var": rep["step_noise_var"].double().numpy(),
        "rg_A": rg(traj),
        "terminal_cv": np.asarray(sample["cv"], dtype=np.float64),
        "terminal_match_A": np.array(match),
        "round": np.array(last),
    }
    np.savez_compressed(DATA / "path.npz", **out)
    return out


def stage_chain() -> dict:
    """B: the OPES MetaD walker with the widest excursion, its structures at three rounds and the pCN acceptance."""
    atoms = atom_table()
    n = int(atoms["n"])
    ca = np.flatnonzero(atoms["name"] == "CA")
    dump = read_dump(CHAIN_CELL)
    walkers = np.unique(dump["walker"])
    n_w = len(walkers)
    reach = np.array([dump["cv"][dump["walker"] == w, CV_X].max() for w in walkers])
    w = int(walkers[np.argmax(reach)])
    m = dump["walker"] == w
    steps, cv = dump["step"][m], dump["cv"][m]
    order = np.argsort(steps)
    steps, cv = steps[order], cv[order]
    hi = int(steps[np.argmax(cv[:, CV_X])])
    half = 0.5 * (cv[0, CV_X] + cv[:, CV_X].max())
    before = np.flatnonzero((steps < hi) & (cv[:, CV_X] >= half))
    mid = int(steps[before[0]]) if before.size else int(steps[len(steps) // 2])
    rounds = [int(steps[0]), mid, hi]
    s = load_state(CHAIN_CELL)
    coords, checks = [], []
    for r in rounds:
        t = s["replica0_terminals"][(r - 1) * n_w + w][:n].double().numpy()
        coords.append(t)
        rec = float(cv[steps == r][0, CV_Y]) * 10.0
        checks.append((r, round(float(rg(t)), 3), round(rec, 3)))
    log(f"chain: walker {w} reaches pocket RMSD {cv[:, CV_X].max() * 10:.1f} Å at round {hi}; "
        f"Rg of the extracted structures vs recorded (Å): {checks}")
    ev = s["event_stats"]
    acc = np.fromiter((bool(e["accepted"]) for e in ev), dtype=bool, count=len(ev))
    rep_ = np.fromiter((int(e.get("replica", -1)) for e in ev), dtype=np.int32, count=len(ev))
    lr = np.fromiter((float(e.get("log_ratio", np.nan)) for e in ev), dtype=np.float64, count=len(ev))
    mine = rep_ == w
    out = {
        "walker": np.array(w), "steps": steps, "cv": cv, "rounds": np.array(rounds),
        "ca": np.stack([c[ca] for c in coords]).astype(np.float32), "domain": atoms["domain"][ca],
        "full": np.stack(coords).astype(np.float32), "atom_name": atoms["name"], "atom_resseq": atoms["resseq"],
        "accepted_walker": acc[mine], "acceptance": np.array(acc.mean()), "n_moves": np.array(acc.size),
        "log_ratio_hist": np.histogram(np.clip(lr[np.isfinite(lr)], -10, 5), bins=60, range=(-10, 5))[0],
        "rg_check": np.array(checks, dtype=np.float64),
    }
    np.savez_compressed(DATA / "chain.npz", **out)
    return out


def _grid() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    gx = np.linspace(*GRID_X)
    gy = np.linspace(*GRID_Y)
    xx, yy = np.meshgrid(gx, gy)
    return gx, gy, np.column_stack([xx.ravel(), yy.ravel()])


def stage_bias() -> dict:
    """B: the OPES MetaD bank at chosen rounds, replayed from the deposit journal and checked against the run."""
    from tps_cofolding.evaluation.tps.epoch_mbar import (
        evaluate_bank_kbt,
        live_bank_from_state_pt,
        load_journal_records,
        replay_journal,
    )

    ck = checkpoint(CHAIN_CELL)
    live = live_bank_from_state_pt(ck / "rank_000" / "state.pt")
    uu = live.update_until
    records = load_journal_records(ck / "rank_000" / "deposit_journal.jsonl", max_step=10**9, replica_idx=0)
    jsteps = sorted({int(r.mc_step) for r in records})
    last_dep = jsteps[-1] if uu is None else min(jsteps[-1], int(uu))
    rounds = [r for r in BIAS_ROUNDS if r is not None] + [last_dep]
    t = time.time()
    replay = replay_journal(records, live, snapshot_steps=rounds)
    log(f"bias: replayed {replay.n_records} rows to round {replay.last_step} in {time.time() - t:.0f}s; "
        f"max |V_replay - V_recorded| {replay.max_abs_err_kbt:.2e} kT over {replay.n_checked} rows; "
        f"update_until {uu}")
    gx, gy, pts = _grid()
    v = np.stack([evaluate_bank_kbt(replay.banks[r], pts).reshape(len(gy), len(gx)) for r in rounds])
    final_live = evaluate_bank_kbt(live, pts)
    final_rep = evaluate_bank_kbt(replay.final, pts)
    dump = read_dump(CHAIN_CELL)
    rng = np.random.default_rng(1)
    shown = []
    for r in rounds:
        idx = np.flatnonzero(dump["step"] < r)
        pick = rng.choice(idx, size=min(1500, idx.size), replace=False) if idx.size else idx
        shown.append(dump["cv"][pick][:, [CV_X, CV_Y]])
    out = {
        "gx": gx, "gy": gy, "v_kbt": v, "rounds": np.array(rounds), "kbt": np.array(float(live.kbt)),
        "barrier_kbt": np.array(float(live.barrier) / float(live.kbt)),
        "biasfactor": np.array(float(live.biasfactor)),
        "replay_max_err_kbt": np.array(replay.max_abs_err_kbt), "replay_n_checked": np.array(replay.n_checked),
        "final_vs_live_max_kbt": np.array(float(np.max(np.abs(final_rep - final_live)))),
        "samples": np.array(shown, dtype=object),
    }
    log(f"bias: final replayed bank vs live bank on the grid, max |dV| {out['final_vs_live_max_kbt']:.2e} kT")
    np.savez_compressed(DATA / "bias.npz", **out)
    return out


def stage_ladder() -> dict:
    """C: per-replica CV distributions and neighbour swap acceptance of the Composite Explore ladder."""
    dump = read_dump(LADDER_CELL)
    s = load_state(LADDER_CELL)
    lad = s["replica_ladder"]
    gamma = np.array([float(r.get("gamma", 1.0)) for r in lad])
    n_r = len(lad)
    last = int(dump["step"].max())
    keep = dump["step"] > last // 2
    hx = np.zeros((n_r, GRID_X[2] - 1))
    hy = np.zeros((n_r, GRID_Y[2] - 1))
    ex = np.linspace(*GRID_X)
    ey = np.linspace(*GRID_Y)
    for r in range(n_r):
        sel = keep & (dump["rung"] == r)
        hx[r] = np.histogram(dump["cv"][sel, CV_X], bins=ex)[0]
        hy[r] = np.histogram(dump["cv"][sel, CV_Y], bins=ey)[0]
    tried = np.zeros(n_r - 1)
    took = np.zeros(n_r - 1)
    for e in s["event_stats"]:
        if e.get("move") != "exchange":
            continue
        a, b = e["rung_pair"]
        k = min(int(a), int(b))
        if 0 <= k < n_r - 1:
            tried[k] += 1
            took[k] += bool(e["accepted"])
    acc = np.divide(took, tried, out=np.full_like(took, np.nan), where=tried > 0)
    walkers = np.array([int(r.get("n_walkers", 1)) for r in lad])
    log(f"ladder: {n_r} rungs, gamma {gamma[0]:.3f}..{gamma[-1]:.3f}, rung-0 walkers {walkers[0]}, "
        f"swap acceptance median {np.nanmedian(acc):.2f} (min {np.nanmin(acc):.2f}), {int(tried.sum())} swaps")
    out = {"gamma": gamma, "walkers": walkers, "hx": hx, "hy": hy, "ex": ex, "ey": ey,
           "swap_acc": acc, "swap_tried": tried, "rounds_used": np.array([last // 2 + 1, last])}
    np.savez_compressed(DATA / "ladder.npz", **out)
    return out


def stage_fes() -> dict:
    """C (and the valley of B): epoch-MBAR free energy of the OPES MetaD cell (and the i.i.d. one), the convergence curves, the basins."""
    from scripts.progress_report import fes2d

    gx, gy, _ = _grid()
    out: dict = {"gx": gx, "gy": gy}
    for m in ("iid", FES_CELL):
        c = fes2d.load(CELLS / m, TARGET, m, estimator="mbar", bias_timing="pre")
        if c is None:
            raise SystemExit(f"no usable dump for {m}")
        h = np.histogram2d(c["cv"][:, 1], c["cv"][:, 0], bins=[gy, gx], weights=c["w"])[0]
        p = h / h.sum()
        with np.errstate(divide="ignore"):
            f = -np.log(p)
        f -= np.nanmin(f[np.isfinite(f)])
        out[f"f_{m}"] = f
        out[f"n_{m}"] = np.array(c["n"])
        out[f"ess_{m}"] = np.array(c["ess"])
        out[f"estimator_{m}"] = np.array(str(c.get("estimator_used", "mbar")))
        log(f"fes: {m} {c.get('estimator_used', '?')} n={c['n']} ESS/N={c['ess']:.3f} axes {c['cv_x']} x {c['cv_y']}")
    conv = json.loads(CONV.read_text())
    for m, cell in conv["cells"].items():
        out[f"conv_{m}"] = np.array([cell["gpu_h"], cell["coverage"], cell["err"]], dtype=np.float64)
    b = json.loads(BFES.read_text())
    out["basin_centres"] = np.array([bb["centre"] for bb in b["basins"]], dtype=np.float64)
    out["regions"] = np.array(json.dumps(b["regions"]))
    np.savez_compressed(DATA / "fes.npz", **out)
    return out


def stage_fes_ladder() -> dict:
    """C: the free energy recovered from the replica-exchange ladder (MBAR over the replicas, final banks)."""
    from scripts.progress_report import fes2d

    gx, gy, _ = _grid()
    c = fes2d.load(CELLS / LADDER_CELL, TARGET, LADDER_CELL, estimator="mbar", bias_timing="pre")
    if c is None:
        raise SystemExit(f"no usable dump for {LADDER_CELL}")
    h = np.histogram2d(c["cv"][:, 1], c["cv"][:, 0], bins=[gy, gx], weights=c["w"])[0]
    with np.errstate(divide="ignore"):
        f = -np.log(h / h.sum())
    f -= np.nanmin(f[np.isfinite(f)])
    out = {"gx": gx, "gy": gy, "f": f, "n": np.array(c["n"]), "ess": np.array(c["ess"]),
           "estimator": np.array(str(c.get("estimator_used", "mbar")))}
    log(f"fes_ladder: {LADDER_CELL} {c.get('estimator_used', '?')} n={c['n']} ESS/N={c['ess']:.3f}")
    np.savez_compressed(DATA / "fes_ladder.npz", **out)
    return out


def stage_motions() -> dict:
    """F (motions): per-residue Cα displacement between the crystal pair 1EXM -> 1TUI and between the model's
    compact and open regions (i.i.d. weights), in the core frame, as ``experiment_flexibility`` computes them."""
    from scripts.progress_report.experiment_ensembles import TARGETS, residues
    from scripts.progress_report.experiment_flexibility import ENS, PAIRS, kabsch, moments

    z = np.load(ENS / f"{TARGET}__iid.npz")
    labels = [str(x) for x in z["labels"]]
    states = [k[4:] for k in z.files if k.startswith("ref_")]
    s_a, s_b = states[0], states[1]
    ok = z[f"refmask_{s_a}"].astype(bool) & z[f"refmask_{s_b}"].astype(bool)
    xa, xb = z[f"ref_{s_a}"], z[f"ref_{s_b}"]
    resn = np.asarray(z["resn"])
    for s, bad in TARGETS[TARGET].get("bad_ref_residues", {}).items():
        if s in (s_a, s_b):
            ok &= ~np.isin(resn, bad)
    core = ok & np.isin(resn, residues(TARGETS[TARGET]["core"]))
    rot, t = kabsch(xb[core], xa[core])
    disp = np.full(len(xa), np.nan)
    disp[ok] = np.linalg.norm(xb[ok] @ rot.T + t - xa[ok], axis=1)
    moving = ok & np.isin(resn, residues(TARGETS[TARGET]["measure"]))
    a, b = PAIRS[TARGET]
    nb = z["S0"].shape[1]
    ma = moments(z["S0"][labels.index(a)], z["S1"][labels.index(a)], z["S2"][labels.index(a)], np.ones(nb))[0]
    mb = moments(z["S0"][labels.index(b)], z["S1"][labels.index(b)], z["S2"][labels.index(b)], np.ones(nb))[0]
    model = np.linalg.norm(mb - ma, axis=1)
    from scipy.stats import spearmanr
    keep = moving & np.isfinite(model) & np.isfinite(disp)
    rho = float(spearmanr(model[keep], disp[keep])[0])
    log(f"motions: {s_a} -> {s_b}, {int(ok.sum())} residues, domain I {int(moving.sum())}; "
        f"Spearman in domain I {rho:.3f}")
    out = {"resn": resn, "crystal_A": disp, "model_A": model, "moving": moving, "ok": ok,
           "states": np.array([s_a, s_b]), "pair": np.array([a, b]), "spearman_moving": np.array(rho)}
    np.savez_compressed(DATA / "motions.npz", **out)
    return out


def stage_visits() -> dict:
    """C: the pocket RMSD each method's walkers visit (raw, unweighted), against the i.i.d. sampler's."""
    ex = np.linspace(*GRID_X)
    out: dict = {"ex": ex}
    for m in ("iid", "opes_metad", "opes_explore", "composite_explore"):
        d = read_dump(m)
        out[f"h_{m}"] = np.histogram(d["cv"][:, CV_X], bins=ex)[0].astype(np.float64)
        out[f"n_{m}"] = np.array(len(d["step"]))
        log(f"visits: {m} {len(d['step'])} samples, max pocket RMSD {10 * d['cv'][:, CV_X].max():.1f} Å")
    np.savez_compressed(DATA / "visits.npz", **out)
    return out


def stage_structs() -> dict:
    """F (motions, structures): the crystal pair and the model's compact and open mean structures (Cα), all in the
    frame of the first crystal state superposed on the target's rigid core, as ``stage_motions`` measures them."""
    from scripts.progress_report.experiment_ensembles import TARGETS, residues
    from scripts.progress_report.experiment_flexibility import ENS, PAIRS, kabsch, moments

    z = np.load(ENS / f"{TARGET}__iid.npz")
    labels = [str(x) for x in z["labels"]]
    s_a, s_b = [k[4:] for k in z.files if k.startswith("ref_")][:2]
    ok = z[f"refmask_{s_a}"].astype(bool) & z[f"refmask_{s_b}"].astype(bool)
    xa, xb = z[f"ref_{s_a}"], z[f"ref_{s_b}"]
    resn = np.asarray(z["resn"])
    core = ok & np.isin(resn, residues(TARGETS[TARGET]["core"]))
    rot, t = kabsch(xb[core], xa[core])
    nb = z["S0"].shape[1]
    a, b = PAIRS[TARGET]
    ma = moments(z["S0"][labels.index(a)], z["S1"][labels.index(a)], z["S2"][labels.index(a)], np.ones(nb))[0]
    mb = moments(z["S0"][labels.index(b)], z["S1"][labels.index(b)], z["S2"][labels.index(b)], np.ones(nb))[0]
    r1, t1 = kabsch(ma[core], xa[core])
    ma, mb = ma @ r1.T + t1, mb @ r1.T + t1
    out = {"resn": resn, "ok": ok, "core": core, "crystal_a": xa, "crystal_b": xb @ rot.T + t, "model_a": ma,
           "model_b": mb, "states": np.array([s_a, s_b]), "pair": np.array([a, b])}
    log(f"structs: core RMSD model {a} vs {s_a} {np.sqrt(((ma[core] - xa[core]) ** 2).sum(1).mean()):.2f} Å, "
        f"model {b} vs {s_b} (core-aligned, all ok) {np.sqrt(((mb[ok] - out['crystal_b'][ok]) ** 2).sum(1).mean()):.2f} Å")
    np.savez_compressed(DATA / "structs.npz", **out)
    return out


def stage_buildup() -> dict:
    """B (bias build-up): the OPES MetaD bank along the valley of its epoch-MBAR surface, round after round.

    The valley is ``y*(x) = argmin_y F(x, y)`` on the MBAR surface (``fes.npz``). The banks are the replay's
    snapshots (``bias.npz``, interpolated) and the epoch banks the MBAR stage cached (evaluated exactly).
    Stored per round: ``V_t + ΔE`` along the valley, which is 0 where nothing has been deposited.
    """
    import glob

    from scipy.interpolate import RegularGridInterpolator

    from tps_cofolding.evaluation.tps.epoch_mbar import evaluate_bank_kbt
    from tps_cofolding.physics.bias.opes_gpu import TorchOPESBias

    F = np.load(DATA / "fes.npz")
    f = F["f_" + FES_CELL]
    gx, gy = F["gx"], F["gy"]
    xc, yc = 0.5 * (gx[1:] + gx[:-1]), 0.5 * (gy[1:] + gy[:-1])
    cols = [i for i in range(len(xc)) if np.isfinite(f[:, i]).any()]
    jstar = np.array([int(np.nanargmin(f[:, i])) for i in cols])
    vx, vy = xc[cols], yc[jstar]
    fv = f[jstar, cols]
    pts = np.column_stack([vx, vy])
    curves: dict[int, np.ndarray] = {}
    Bz = np.load(DATA / "bias.npz", allow_pickle=True)
    barrier = float(Bz["barrier_kbt"])
    for r, grid in zip(Bz["rounds"], Bz["v_kbt"]):
        it = RegularGridInterpolator((Bz["gy"], Bz["gx"]), grid, bounds_error=False, fill_value=None)
        curves[int(r)] = it(np.column_stack([vy, vx])) + barrier
    caches = sorted(glob.glob(str(DATA / "mbar_cache" / "epochs_*.json")))
    if caches:
        doc = json.loads(Path(caches[-1]).read_text())
        for r, sd in doc["banks"].items():
            curves[int(r)] = evaluate_bank_kbt(TorchOPESBias.from_state_dict(sd), pts) + barrier
    rounds = np.array(sorted(curves))
    out = {"x": vx, "y": vy, "f": fv, "rounds": rounds, "v": np.stack([curves[int(r)] for r in rounds]),
           "barrier_kbt": np.array(barrier), "biasfactor": Bz["biasfactor"]}
    log(f"buildup: {len(vx)} valley points, rounds {rounds.tolist()}")
    np.savez_compressed(DATA / "buildup.npz", **out)
    return out


STAGES = {"path": stage_path, "chain": stage_chain, "bias": stage_bias, "ladder": stage_ladder, "fes": stage_fes,
          "motions": stage_motions, "buildup": stage_buildup, "visits": stage_visits, "structs": stage_structs,
          "fes_ladder": stage_fes_ladder}


def extract(names: list[str], force: bool) -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    for name in names:
        if (DATA / f"{name}.npz").is_file() and not force:
            log(f"{name}: cached")
            continue
        STAGES[name]()


# -------------------------------------------------------------------------------------------------------- plot
FW, FH = 6.75, 3.45
DOM_I = "#b5862a"      # EF-Tu domain I (the G domain, which swings)
DOM_REST = "#4b5f9e"   # domains II and III
#: pocket-RMSD bands (Å) of the compact, half-open and open forms, shared by the trace and the bias build-up of B
BANDS = ((0, 6, "#e3e9f0"), (6, 10, "#f3ead6"), (13, 17, "#eee0da"))
#: Case studies of the target-by-target section: (target, title, the paper inset shown, short axis labels)
CASES = [
    ("chignolin", "Chignolin", "frayed", ("D3 N–G7 O (Å)", "D3 N–T8 O (Å)")),
    ("mek1", "MAP2K1–FZC", "lig2", ("ligand RMSD (Å)", "ligand–pocket (Å)")),
    ("cryptic", "EF-Tu", "half", ("pocket RMSD (Å)", "$R_g$ (Å)")),
]
#: The basin each case starts from, then the states it moves through (mark keys of the paper's panels, or points
#: on the surface in its axes' units); the arrows on each case surface follow this path.
CASE_PATH = {"chignolin": ["b1", "frayed"], "mek1": ["b1", "b2"], "kinase": ["A", "B", "C"],
             "cryptic": ["b1", "half", "open"], "p38_gg5": ["b1", (32.6, 24.0), "b2"]}
#: Surfaces other than the paper panel's own: p38α + 4-FPP from Composite MetaD, which samples the intermediate
#: ligand positions between the ATP site and the lipid pocket.
#: Chignolin's frayed hairpin lies at 14.7 kT on the i.i.d. surface, so its colour scale runs to 16 kT.
CASE_SURFACE = {"p38_gg5": ("composite_metad", 30.0), "chignolin": ("iid", 16.0), "cryptic": ("composite_metad", 24.0)}
#: The renders of the old saddle analysis still supply the chignolin inset (``landscape_saddles.py``); the paths on
#: the case surfaces are the routes of the case-study figures (STATES). EF-Tu is drawn on its Composite MetaD
#: surface, the one whose sampled bins join the half-open and open forms.
SADDLES = REPO / "outputs/analysis/landscape_saddles"
STATES = REPO / "outputs/analysis/landscape_states"  # states, strings and transition states of the case figures
#: Insets replaced by the representative at the end of the path (chignolin: the frayed minimum of the landscape,
#: not the median of the walkers' excursion, which lies on that minimum's slope).
CASE_INSET_RENDER = {"chignolin": "chignolin_2.png"}
#: Axis limits where isolated low patches far from the path would otherwise widen the view (Å).
CASE_LIMITS = {"chignolin": ((4.0, 8.4), (1.5, 9.0))}
#: The motion each case's basin change captures: a short label on the surface arrow, and for insets whose paper
#: annotation has no arrow, one drawn here in image pixels (from, to, curvature).
CASE_MOTION = {"chignolin": ("C-strand frays", "br"), "mek1": ("amine turns 54°", "br"),
               "cryptic": ("domain I swings", "tl")}
INSET_ARROWS = {"chignolin_frayed": [((388, 228), (232, 222), 0.25)]}
#: Measured against modelled free energies (kT; Appendix F of the paper): (label, measured, model, bound)
#: A measured value may be a (lo, hi) pair when two measurements exist (both drawn). 6 Nov 2026: Hck SAXS 75% assembled
#: (Huang et al. 2020) beside 82% (Yang et al. 2010); EF-Tu with GDP, the open crystal form relative to the compact state,
#: smFRET resolving a population at the open-form distance (Johansen et al. 2018) read as an upper bound of ~3 kT,
#: model 3 of 340,080 draws within 10 A of the open domain-I reference (experiment_check / eftu paragraphs).
THERMO = [
    ("chignolin unfolding", 0.21, 10.3, None),
    ("Src SH3–SH2 release (SAXS)", (1.1, 1.5), 7.1, None),
    ("Src SH3 release (binding cycle)", 1.7, 12.2, "upper"),
    ("p38α DFG flip", 3.4, 8.8, "lower"),
    ("EF-Tu·GDP open form", 3.0, 11.6, "upper"),
]


def plot(out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.lines import Line2D
    import matplotlib.patheffects as pe
    from matplotlib.patches import FancyArrowPatch

    from scripts.progress_report import paper_target_panels as ptp  # the paper's rcParams, palette and surfaces
    from scripts.progress_report.paper_figures import MCOL, MNAME

    # Computer Modern throughout (CMU, the Unicode Computer Modern, so Å, Greek letters and arrows have glyphs)
    from matplotlib import font_manager

    for f_ in sorted(Path.home().joinpath(".local/share/fonts/cmu").glob("cmun*.otf")):
        font_manager.fontManager.addfont(str(f_))
    plt.rcParams.update({"font.family": "serif", "font.serif": ["CMU Serif"], "mathtext.fontset": "cm",
                         "axes.formatter.use_mathtext": True})
    BOLD = font_manager.FontProperties(fname=str(Path.home() / ".local/share/fonts/cmu/cmunbx.otf"), size=10)
    ink, grey, muted = ptp.INK, "#a3a8a0", "#6b7169"
    fig = plt.figure(figsize=(FW, FH))
    fs, fl, ft = 5.0, 5.5, 6.0  # tick, axis-label and subplot-title sizes

    def ax_at(x, y, w, h):
        return fig.add_axes([x / FW, y / FH, w / FW, h / FH])

    def head(x, y, letter, title):
        fig.text(x / FW, y / FH, letter, fontsize=10, va="top", fontproperties=BOLD)
        fig.text((x + 0.2) / FW, (y - 0.03) / FH, title, fontsize=7.0, va="top", color=ink)

    def tidy(ax, xl="", yl="", size=fs):
        ax.tick_params(labelsize=size, length=1.6, pad=1, width=0.4)
        ax.tick_params(which="minor", length=0)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        if xl:
            ax.set_xlabel(xl, fontsize=fl, labelpad=0.8)
        if yl:
            ax.set_ylabel(yl, fontsize=fl, labelpad=0.8)

    def basis_of(ref):
        return np.linalg.svd(ref - ref.mean(0), full_matrices=False)[2][:2]

    def draw_ca(ax, xyz, dom, basis, centre, line, size=0.4):
        q = (xyz - centre) @ basis.T
        if line:
            for d, c in ((2, DOM_REST), (1, DOM_I)):
                idx = np.flatnonzero(dom == d)
                for seg in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1):
                    ax.plot(q[seg, 0], q[seg, 1], color=c, lw=0.5, solid_capstyle="round")
        else:
            ax.scatter(q[:, 0], q[:, 1], s=size, c=np.where(dom == 1, DOM_I, DOM_REST), lw=0, rasterized=True)
        ax.set_aspect("equal", adjustable="datalim")
        ax.axis("off")

    def leader(ax_from, xy, x_to, y_to, col):
        a = fig.transFigure.inverted().transform(ax_from.transData.transform(xy))
        fig.add_artist(Line2D([a[0], x_to / FW], [a[1], y_to / FH], color=col, lw=0.35, ls=(0, (2, 1.2))))

    def show_render(ax_, name):
        """A PyMOL render from ``fig1_renders.py`` (case-study style), fitted into the axes; False if absent."""
        f = RENDERS / f"{name}.png"
        if not f.is_file():
            return False
        ax_.imshow(plt.imread(f))
        ax_.set_aspect("equal", adjustable="box")
        ax_.axis("off")
        return True

    def colorbar(x, y, h, cmap, lo, hi, label):
        cb = fig.add_axes([x / FW, y / FH, 0.03 / FW, h / FH])
        fig.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(lo, hi)), cax=cb)
        cb.tick_params(labelsize=4.4, length=1.2, pad=0.8, width=0.3)
        cb.set_title(label, fontsize=4.6, pad=4.0)

    # three tight rows: theory on EF-Tu, then the results
    R1 = FH - 0.02
    R2 = R1 - 1.8

    # ---- A  one generation of the shipped sampler
    if (DATA / "shoot.npz").is_file():
        # ---- A  one TPS move: the stored path, two shooting moves regenerated by the model, the Metropolis test
        head(0.0, R1, "A", "A shooting move")
        Z = np.load(DATA / "shoot.npz")
        dom_s = Z["ca_domain"]
        old = Z["old_ca_traj"].astype(float)
        ref = old[-1]
        moves = [("middle", "accept"), ("early", "reject")]  # the later shoot first, so no branch crosses a frame
        cols = [0, int(Z["early_k"]), int(Z["middle_k"]), int(np.argmin(np.abs(Z["sigma"] - 6.0))), len(old) - 1]
        cx0, cw_, rh = 0.2, 0.35, 0.36
        rows_y = [R1 - 0.62, R1 - 1.08, R1 - 1.54]
        bA = basis_of(ref)

        def frame(ax_, xyz, k, tag="path"):
            if show_render(ax_, f"A_{tag}_{k}"):
                return
            xyz = kabsch_onto(xyz, ref, np.arange(len(xyz)))
            draw_ca(ax_, xyz, dom_s, bA, xyz.mean(0), line=(k == cols[-1]), size=0.3 if k < 100 else 0.45)

        bw = cw_ - 0.075  # frame width; the gap carries the step arrow

        def box(col, row):
            return ax_at(cx0 + col * cw_, rows_y[row], bw, rh)

        def squiggle(pts, col, amp=0.007, wl=0.02, lw=0.45):
            """A wavy ('photon') arrow along the polyline ``pts`` (inches), with a small head at the end."""
            pts = np.asarray(pts, float)
            seg = np.diff(pts, axis=0)
            lens = np.hypot(*seg.T)
            s_ = np.linspace(0.0, lens.sum() - 0.022, max(int(lens.sum() / 0.002), 20))
            cum = np.concatenate([[0], np.cumsum(lens)])
            i = np.clip(np.searchsorted(cum, s_, side="right") - 1, 0, len(seg) - 1)
            u = seg[i] / lens[i, None]
            base = pts[i] + u * (s_ - cum[i])[:, None]
            off = amp * np.sin(2 * np.pi * s_ / wl) * np.minimum(1.0, np.minimum(s_, s_[-1] - s_) / wl)
            xy = base + np.stack([-u[:, 1], u[:, 0]], 1) * off[:, None]
            fig.add_artist(Line2D(xy[:, 0] / FW, xy[:, 1] / FH, color=col, lw=lw, solid_capstyle="round"))
            tip, ue = pts[-1], seg[-1] / lens[-1]
            nrm = np.array([-ue[1], ue[0]])
            head = np.array([tip, tip - 0.026 * ue + 0.011 * nrm, tip - 0.026 * ue - 0.011 * nrm])
            fig.add_artist(plt.Polygon(head / [FW, FH], closed=True, color=col, lw=0, transform=fig.transFigure))

        def step_arrows(row, c_from):
            y = rows_y[row] + rh / 2
            for c in range(c_from, len(cols) - 1):
                squiggle([(cx0 + c * cw_ + bw + 0.008, y), (cx0 + (c + 1) * cw_ - 0.006, y)], muted)

        for c, k in enumerate(cols):
            frame(box(c, 0), old[k], k)
            lab = (r"$\mathbf{x}_0$" if k == 0 else (r"$\mathbf{x}_L$" if k == cols[-1] else rf"$\mathbf{{x}}_{{{k}}}$"))
            fig.text((cx0 + c * cw_ + bw / 2) / FW, (R1 - 0.2) / FH, lab, fontsize=ft, ha="center", va="top")
        step_arrows(0, 0)
        fig.text(0.02 / FW, (rows_y[0] + rh / 2) / FH, "path", fontsize=4.8, color=ink, va="center", rotation=90)
        for r, (name, verdict) in enumerate(moves, start=1):
            k = int(Z[f"{name}_k"])
            c0 = cols.index(k)
            new = Z[f"{name}_new_ca_traj"].astype(float)
            for c in range(c0 + 1, len(cols)):
                frame(box(c, r), new[cols[c]], cols[c], tag=name)
            xa_ = cx0 + c0 * cw_ + bw / 2
            ya_ = rows_y[0] - 0.01
            yb_ = rows_y[r] + rh / 2
            xb_ = cx0 + (c0 + 1) * cw_ - 0.006
            squiggle([(xa_, ya_), (xa_, yb_), (xb_, yb_)], DOM_I, lw=0.55)
            step_arrows(r, c0 + 1)
            fig.text(0.02 / FW, yb_ / FH, f"shoot\nk = {k}", fontsize=4.4, color=DOM_I, va="center", linespacing=0.9)
            dv = float(Z[f"{name}_V_new_kT"] - Z[f"{name}_V_old_kT"])
            acc = float(Z[f"{name}_acceptance"])
            col_ = "#1f9d63" if verdict == "accept" else "#b8452c"
            fig.text((cx0 + (len(cols) - 1) * cw_ + bw / 2) / FW, (rows_y[r] - 0.005) / FH,
                     f"$\\Delta V$ = {dv:+.1f}".replace("-", "−") + f", {verdict}", fontsize=4.6, color=col_,
                     ha="center", va="top")

    # ---- B  path sampling with OPES
    xB = 2.06
    head(xB, R1, "B", "Path sampling with OPES")
    C = np.load(DATA / "chain.npz")
    steps, cv, rounds = C["steps"], C["cv"].astype(float), C["rounds"]
    tx, tw = xB + 0.3, 1.2
    ax = ax_at(tx, R1 - 0.93, tw, 0.34)
    ax.plot(steps, cv[:, CV_X] * 10.0, color=ink, lw=0.3)
    for lo, hi, col in BANDS:
        ax.axhspan(lo, hi, color=col, lw=0, zorder=0)
    pts = [(r, cv[steps == r][0, CV_X] * 10.0) for r in rounds]
    ax.scatter(*zip(*pts), s=7, color=DOM_I, zorder=3, lw=0)
    ax.set_xlim(0, steps[-1])
    ax.set_xticks([0, 3000, 6000])
    ax.set_ylim(0, 18)
    ax.set_yticks([0, 8, 16])
    tidy(ax, "", "pocket\nRMSD (Å)")
    ax.set_xlabel("MC round", fontsize=fl, labelpad=-1, loc="right")
    sca, sdom = C["ca"].astype(float), C["domain"]
    rest = np.flatnonzero(sdom == 2)
    al = [sca[0]] + [kabsch_onto(sca[i], sca[0], rest) for i in (1, 2)]
    b2 = basis_of(sca[0])
    for i, (r, yv) in enumerate(pts):
        cx = tx + tw * (0.13 + 0.37 * i)
        a2 = ax_at(cx - 0.17, R1 - 0.55, 0.34, 0.29)
        if not show_render(a2, f"B_state_{i}"):
            draw_ca(a2, al[i], sdom, b2, sca[0].mean(0), line=True)
        leader(ax, (r, yv), cx, R1 - 0.55, DOM_I)
    if (DATA / "buildup.npz").is_file():
        U = np.load(DATA / "buildup.npz")
        x, fv, rr, vv = U["x"] * 10, U["f"], U["rounds"], U["v"]
        show = [i for i, r in enumerate(rr) if int(r) in (150, 325, 975, 1500, 3575) or i == len(rr) - 1]
        ax = ax_at(tx, R1 - 1.55, tw, 0.42)
        for lo, hi, col in BANDS:
            ax.axvspan(lo, hi, color=col, lw=0, zorder=0)
        tcm = LinearSegmentedColormap.from_list("t", ["#e2c98f", "#b07a22", "#4f3209"])
        for j, i in enumerate(show):
            ax.plot(x, fv + vv[i], color=tcm(j / (len(show) - 1)), lw=0.7)
        ax.plot(x, fv, color=ink, lw=1.0)
        i0 = int(np.argmin(np.abs(x - 4.4)))
        ax.annotate("", xy=(x[i0], (fv + vv[show[-1]])[i0] - 1.2), xytext=(x[i0], fv[i0] + 0.8),
                    arrowprops=dict(arrowstyle="-|>", color=tcm(0.75), lw=0.8, mutation_scale=6))
        ax.text(x[i0] - 0.4, 0.55 * (fv[i0] + (fv + vv[show[-1]])[i0]), "deposit\n$V_t$", fontsize=4.6,
                color=tcm(0.75), va="center", ha="right", linespacing=0.9)
        at = int(np.argmin(np.abs(x - 11.5)))
        ax.text(x[at], fv[at] - 2.5, r"$-\ln p$", fontsize=fl, color=ink, va="top", ha="left")
        a2_ = int(np.argmin(np.abs(x - 6.0)))
        ax.text(x[a2_], (fv + vv[show[-1]])[a2_] + 1.0, r"$-\ln p+V_t$", fontsize=fl, color=tcm(1.0), va="bottom")
        ax.text(0.99, 0.05, f"{int(rr[show[0]])} → {int(rr[show[-1]]):,}", transform=ax.transAxes,
                fontsize=4.6, color=tcm(0.55), ha="right", va="bottom")
        ax.set_xlim(0, 16.5)
        ax.set_ylim(0, 31)
        ax.set_xticks([0, 8, 16])
        ax.set_yticks([0, 10, 20, 30])
        tidy(ax)
        ax.set_xlabel("pocket RMSD (Å)", fontsize=fl, labelpad=-1, loc="right")

    # ---- C  replica exchange against i.i.d., and the free energy it returns
    xC = 3.66
    head(xC, R1, "C", "Replica exchange")
    L = np.load(DATA / "ladder.npz")
    gam, sacc, nwalk = L["gamma"], L["swap_acc"], L["walkers"]
    al = ax_at(xC + 0.0, R1 - 1.5, 0.48, 1.12)
    al.axis("off")
    al.set_xlim(0, 1)
    al.set_ylim(-0.9, 5.5)
    for y, rung in ((0, 0), (1, 1), (2, 2), (4, len(gam) - 2), (5, len(gam) - 1)):
        al.plot([0.12, 0.62], [y, y], color=ink, lw=0.6)
        n = int(min(nwalk[rung], 9))
        al.scatter(np.linspace(0.16, 0.58, n) if n > 1 else [0.37], [y + 0.2] * n, s=3, color=DOM_I, lw=0, zorder=3)
        if y not in (2, 5):
            al.annotate("", xy=(0.72, y + 0.88), xytext=(0.72, y + 0.12),
                        arrowprops=dict(arrowstyle="<->", color=DOM_REST, lw=0.5, mutation_scale=3,
                                        shrinkA=0, shrinkB=0))
    al.scatter([0.37] * 3, [2.75, 3.0, 3.25], s=0.8, color=muted, lw=0)
    al.text(0.1, 0, "γ = 1", fontsize=4.6, color=ink, ha="right", va="center")
    al.text(0.1, 5, f"{gam[-1]:.1f}", fontsize=4.6, color=ink, ha="right", va="center")
    al.text(0.37, -0.6, "the model", fontsize=4.6, color=muted, ha="center", va="center")
    al.text(0.37, 5.45, f"{len(gam)} replicas", fontsize=4.6, color=muted, ha="center", va="center")
    al.text(0.79, 1.0, f"swap\n{np.median(sacc):.2f}", fontsize=4.6, color=DOM_REST, va="center", linespacing=0.9)
    V = np.load(DATA / "visits.npz")
    exv = V["ex"] * 10
    xcv = 0.5 * (exv[1:] + exv[:-1])
    px, pw = xC + 0.82, 0.8
    ax = ax_at(px, R1 - 0.86, pw, 0.5)
    for lo, hi, col in BANDS:
        ax.axvspan(lo, hi, color=col, lw=0, zorder=0)
    for m, ls_ in (("iid", "-"), ("opes_explore", (0, (2.2, 1.4))), ("composite_explore", "-")):
        h = V[f"h_{m}"] / float(V[f"n_{m}"])
        ax.semilogy(xcv, np.where(h > 0, h, np.nan), color=MCOL[m], lw=0.8, ls=ls_)

    for i_, (lab_, m_) in enumerate((("i.i.d.", "iid"), ("replica exch.", "composite_explore"),
                                      ("OPES only", "opes_explore"))):
        fig.text((px + [0.0, 0.3, 0.3][i_]) / FW, (R1 - [0.26, 0.26, 0.33][i_]) / FH,
                 ("– – " if m_ == "opes_explore" else "— ") + lab_, fontsize=4.4, color=MCOL[m_], va="bottom")

    ax.set_xlim(0, 16.5)
    ax.set_ylim(1e-6, 0.3)
    ax.set_yticks([1e-5, 1e-3, 1e-1])
    ax.set_xticks([0, 8, 16])
    ax.set_xticklabels([])
    tidy(ax, "", "samples", size=4.6)
    ax = ax_at(px, R1 - 1.5, pw, 0.56)
    for lo, hi, col in BANDS:
        ax.axvspan(lo, hi, color=col, lw=0, zorder=0)
    F = np.load(DATA / "fes.npz")
    xcf = 0.5 * (F["gx"][1:] + F["gx"][:-1]) * 10

    def marginal(f2):
        with np.errstate(divide="ignore", invalid="ignore"):
            p_ = np.nansum(np.where(np.isfinite(f2), np.exp(-f2), 0.0), axis=0)
            f1 = -np.log(p_)
        return f1 - np.nanmin(f1[np.isfinite(f1)])

    ax.plot(xcf, marginal(F["f_iid"]), color=MCOL["iid"], lw=0.8, zorder=3)
    if (DATA / "fes_ladder.npz").is_file():
        f_rw, col_rw = marginal(np.load(DATA / "fes_ladder.npz")["f"]), MCOL["composite_explore"]
    else:
        f_rw, col_rw = marginal(F["f_" + FES_CELL]), MCOL[FES_CELL]
    ax.plot(xcf, f_rw, color=col_rw, lw=0.8, zorder=2)
    ax.text(1.0, 26.5, "MBAR", fontsize=4.6, color=col_rw, ha="left", va="top")
    ax.set_xlim(0, 16.5)
    ax.set_ylim(0, 27)
    ax.set_xticks([0, 8, 16])
    ax.set_yticks([0, 10, 20])
    tidy(ax, "", r"$-\ln p$", size=4.6)
    ax.set_xlabel("pocket RMSD (Å)", fontsize=fl, labelpad=0.5)

    # ---- D  exploration against convergence (schematic; the measured frontier is a later figure)
    xD = 5.36
    head(xD, R1, "D", "The trade-off")
    ax = ax_at(xD + 0.2, R1 - 1.5, 1.15, 1.1)
    th = np.linspace(0.0, np.pi / 2, 200)
    for r_, ls_, col_ in ((0.78, "-", grey), (1.0, (0, (2.5, 1.8)), "#c9ccc5")):
        ax.plot(r_ * np.cos(th), r_ * np.sin(th), color=col_, lw=0.8, ls=ls_, zorder=1)
    ax.annotate("", xy=(0.97 * np.cos(1.2), 0.97 * np.sin(1.2)), xytext=(0.81 * np.cos(1.2), 0.81 * np.sin(1.2)),
                arrowprops=dict(arrowstyle="-|>", color=muted, lw=0.6, mutation_scale=5))
    ax.text(1.0 * np.cos(1.2) + 0.03, 1.0 * np.sin(1.2) + 0.01, "more compute,\nbetter CVs", fontsize=4.4,
            color=muted, va="bottom", ha="left")
    #: where each method sits on the trade-off, ordered as the measured medians over the eight targets
    spots = {"iid": (1.45, 0.78, (3, 6)), "opes_metad": (0.95, 0.78, (5, 0)), "composite_metad": (0.88, 0.7, (-4, -3)),
             "opes_explore": (0.42, 0.78, (-4, 6)), "composite_explore": (0.3, 0.72, (-4, -5))}
    for m, (t_, r_, off) in spots.items():
        q = (r_ * np.cos(t_), r_ * np.sin(t_))
        ax.scatter(*q, s=26, color=MCOL[m], edgecolor="white", lw=0.5, zorder=3)
        ax.annotate(MNAME[m].replace("Composite", "Comp."), q, xytext=off, textcoords="offset points", fontsize=4.8,
                    color=MCOL[m], ha="right" if off[0] < 0 else "left", va="center")
    ax.set_xlim(0, 1.18)
    ax.set_ylim(0, 1.12)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.annotate("", xy=(1.18, 0), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=ink, lw=0.5, mutation_scale=5),
                annotation_clip=False)
    ax.annotate("", xy=(0, 1.12), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=ink, lw=0.5, mutation_scale=5),
                annotation_clip=False)
    ax.set_xlabel("exploration", fontsize=fl, labelpad=1.5)
    ax.set_ylabel("exploitation", fontsize=fl, labelpad=1.5)

    # ---- E  case studies
    xE = 0.0
    head(xE, R2, "E", "Case studies")
    cw = 0.8
    def mark_xy(P_, B, key):
        if not isinstance(key, str):
            return tuple(key)
        at = next(m for m in P_["marks"] if m["key"] == key)["at"]
        sx, sy = ptp.sc(B["cv_x"]), ptp.sc(B["cv_y"])
        if at[0] == "basin":
            c = B["basins"][at[1] - 1]["centre"]
            return (c[0] * sx, c[1] * sy)
        if at[0] == "region":
            c = B["cells"]["iid"]["regions"][at[1]]["median"]
            return (c[0] * sx, c[1] * sy)
        if at[0] == "stop":
            return tuple(ptp.notes(at[1])["stops"][at[2]]["map_point_A"])
        nn = ptp.notes(at[1])
        return (nn[at[2]], nn[at[3]])

    for j, (t, title, key, (xl, yl)) in enumerate(CASES):
        P_ = ptp.PANELS[t]
        x = xE + j * cw
        fig.text((x + cw / 2 + 0.05) / FW, (R2 - 0.22) / FH, title, fontsize=ft, ha="center", va="top", color=ink)
        spec = P_["insets"][key]
        B = json.loads((ptp.BFES / f"{t}.json").read_text())
        d_ins = json.loads((INSETS / f"{spec['stem']}.json").read_text())
        img = plt.imread(INSETS / d_ins["png"])
        ih, iw = img.shape[:2]
        if t in CASE_INSET_RENDER:
            img = plt.imread(SADDLES / "renders" / CASE_INSET_RENDER[t])
            ih, iw = img.shape[:2]
            d_ins = {"arrows": []}
        ai = ax_at(x + 0.1, R2 - 0.8, cw - 0.1, 0.52)
        ai.imshow(img)
        ai.set_xlim(0, iw)
        ai.set_ylim(ih, 0)
        ai.axis("off")
        extra = [] if t in CASE_INSET_RENDER else \
            [{"from": a0, "to": a1, "rad": rr_} for a0, a1, rr_ in INSET_ARROWS.get(spec["stem"], [])]
        for arw in d_ins["arrows"] + extra:  # the paper inset's motion, drawn thin: one arrow per moving part
            f0, f1 = np.array(arw["from"]), np.array(arw["to"])
            if arw.get("kind") == "spin":  # a rotation about an axis: a short curved arrow around its far end
                c_ = f0 + 0.75 * (f1 - f0)
                n_ = np.array([-(f1 - f0)[1], (f1 - f0)[0]]) / np.linalg.norm(f1 - f0)
                f0, f1 = c_ - 0.09 * iw * n_, c_ + 0.09 * iw * n_
                rad = 0.9
            else:
                rad = float(arw.get("rad", 0.0))
            ai.add_patch(FancyArrowPatch(tuple(f0), tuple(f1), arrowstyle="-|>,head_length=2.4,head_width=1.3",
                                         connectionstyle=f"arc3,rad={rad}", lw=0.75, color=ptp.ARROW, shrinkA=0,
                                         shrinkB=0, zorder=5))
        ax = ax_at(x + 0.3, R2 - 1.36, cw - 0.36, 0.48)
        method, cap = CASE_SURFACE.get(t, (P_["method"], P_.get("cap", ptp.CAP)))
        f2 = ptp.arr(B["cells"][method]["f_hi"])
        bx, by = ptp.sc(B["cv_x"]), ptp.sc(B["cv_y"])
        nh = f2.shape[0]
        gxs = np.linspace(B["x"][0] * bx, B["x"][1] * bx, nh + 1)
        gys = np.linspace(B["y"][0] * by, B["y"][1] * by, nh + 1)
        gxc, gyc = 0.5 * (gxs[1:] + gxs[:-1]), 0.5 * (gys[1:] + gys[:-1])
        ax.set_xlabel(xl, fontsize=4.8, labelpad=0.6)
        ax.set_ylabel(yl, fontsize=4.8, labelpad=0.6)
        ax.tick_params(labelsize=4.4, length=1.1, pad=0.5, width=0.3)
        # the route of the case-study figure (``landscape_states`` / ``case_figures``): the strings between its states
        # in path order and every transition state on them (curvature-checked saddles, reproduced across methods)
        doc_, route_ = (json.loads((STATES / f"{t}{s_}.json").read_text()) for s_ in ("", "_route"))
        steps = []
        for st in route_["steps"]:
            e = next(e for e in doc_["edges"] if [e["from"], e["to"]] == st["edge"])
            path_ = np.array(e["string_xy"])[:: 1 if st["forward"] else -1]
            steps.append({"path": path_.tolist(), "ts": [x["xy"] for x in e["transition_states"]]})
        if steps:
            pts = [tuple(steps[0]["path"][0])] + [tuple(st["path"][-1]) for st in steps]
        else:
            pts = [mark_xy(P_, B, k_) for k_ in CASE_PATH[t]]
        q = pts[-1] if t in CASE_INSET_RENDER and steps else mark_xy(P_, B, spec["mark"])
        low = np.isfinite(f2) & (f2 <= cap)
        ax.contourf(gxc, gyc, np.where(low, f2, np.nan), levels=np.linspace(0, cap, 25), cmap=ptp.FES_CMAP, zorder=1)
        ax.contour(gxc, gyc, np.where(low, f2, np.nan), levels=np.arange(2.0, cap + 1e-6, 2.0 if cap <= 16 else 4.0),
                   colors=[ink], linewidths=0.25, alpha=0.45, zorder=2)
        jj, ii = np.nonzero(low)
        allx = [gxc[ii].min(), gxc[ii].max()] + [p_[0] for p_ in pts]
        ally = [gyc[jj].min(), gyc[jj].max()] + [p_[1] for p_ in pts]
        mx, my = 0.08 * (max(allx) - min(allx)), 0.08 * (max(ally) - min(ally))
        ax.set_xlim(min(allx) - mx, max(allx) + mx)
        ax.set_ylim(min(ally) - my, max(ally) + my)
        if t in CASE_LIMITS:
            ax.set_xlim(*CASE_LIMITS[t][0])
            ax.set_ylim(*CASE_LIMITS[t][1])
        if steps:
            # the string through each step, an arrowhead at its end, and its transition states
            for st in steps:
                P = np.array(st["path"])
                ax.plot(P[:-2, 0], P[:-2, 1], color=ptp.ARROW, lw=0.7, zorder=7, solid_capstyle="round")
                ax.add_patch(FancyArrowPatch(tuple(P[-4]), tuple(P[-1]), arrowstyle="-|>,head_length=2.6,head_width=1.4",
                                             lw=0.7, color=ptp.ARROW, shrinkA=0, shrinkB=1.5, zorder=7))
                for sx_, sy_ in st["ts"]:
                    ax.text(sx_, sy_, "‡", ha="center", va="center", fontsize=7.0, color="#c0392b", zorder=9,
                            path_effects=[pe.withStroke(linewidth=1.6, foreground="white")])
        else:
            for p0, p1 in zip(pts[:-1], pts[1:]):
                ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>,head_length=2.6,head_width=1.4",
                                             connectionstyle="arc3,rad=0.25", lw=0.7, color=ptp.ARROW, shrinkA=2.5,
                                             shrinkB=3.0, zorder=7))
        ax.scatter([pts[0][0]], [pts[0][1]], s=7, color=ink, lw=0, zorder=8)
        mtext, corner = CASE_MOTION[t]
        ax.text(0.97 if corner[1] == "r" else 0.03, 0.04 if corner[0] == "b" else 0.96, mtext, transform=ax.transAxes,
                fontsize=4.4, color=ptp.ARROW, style="italic", ha="right" if corner[1] == "r" else "left",
                va="bottom" if corner[0] == "b" else "top", zorder=9,
                bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.8))
        ax.scatter([q[0]], [q[1]], s=10, facecolor="white", edgecolor=ptp.ARROW, lw=0.6, zorder=8, clip_on=False)
        leader(ax, q, x + 0.05 + cw / 2, R2 - 0.8, ptp.ARROW)

    # ---- F  against experiment and the training set
    xF = 2.52
    head(xF, R2, "F", "Against experiment and training data")
    fy0, fh = 0.27, 0.98

    def sub(x0, w, text):
        fig.text((x0 + w / 2) / FW, (fy0 + fh + 0.08) / FH, text, fontsize=fl, color=muted, ha="center", va="bottom",
                 style="italic")

    M = np.load(DATA / "motions.npz")
    S = np.load(DATA / "structs.npz")
    okS, domI = S["ok"].astype(bool), M["moving"].astype(bool)
    bS = basis_of(S["crystal_a"][okS])
    cS = S["crystal_a"][okS].mean(0)

    def trace(ax_, xyz, mask, col, lw=0.5):
        q = (xyz - cS) @ bS.T
        idx = np.flatnonzero(mask)
        for seg in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1):
            ax_.plot(q[seg, 0], q[seg, 1], color=col, lw=lw, solid_capstyle="round")

    for j, (ka, kb, lab) in enumerate((("crystal_a", "crystal_b", "crystal"),
                                         ("model_a", "model_b", "model"))):
        a_ = ax_at(xF + 0.02, fy0 + 0.54 - 0.5 * j, 0.5, 0.36)
        if not show_render(a_, f"F_{ka.split('_')[0]}"):
            trace(a_, S[ka], okS & ~domI, DOM_REST)
            trace(a_, S[ka], okS & domI, "#e2c98f")
            trace(a_, S[kb], okS & domI, DOM_I, lw=0.6)
            a_.set_aspect("equal", adjustable="datalim")
            a_.axis("off")
        a_.text(0.5, -0.04, lab, transform=a_.transAxes, fontsize=4.8, color=ink, ha="center", va="top")
    sub(xF, 1.62, "domain motion")
    ax = ax_at(xF + 0.8, fy0, 0.82, fh)
    ok = M["ok"]
    ax.scatter(M["crystal_A"][ok & ~domI], M["model_A"][ok & ~domI], s=1.6, color=DOM_REST, lw=0)
    ax.scatter(M["crystal_A"][domI], M["model_A"][domI], s=1.6, color=DOM_I, lw=0)
    lim = 65.0
    ax.plot([0, lim], [0, lim], color=grey, lw=0.4, ls=(0, (2, 1.5)))
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.text(3, 60, rf"$\rho$ = {float(M['spearman_moving']):.3f}", fontsize=fl, color=DOM_I, va="top")
    tidy(ax, "crystal shift (Å)", "model shift (Å)")
    E = json.loads((REPO / "outputs/analysis/experiment_check/fig_experiment.json").read_text())
    short = {"EF-Tu compact": ("compact\n(GTP)", DOM_REST, (4, 1)), "EF-Tu half-open": ("half-open\n(new)", ptp.ARROW, (-4, -12)),
             "EF-Tu open": ("open (GDP)", "#5b2a86", (4, -7))}
    ax = ax_at(4.52, fy0, 0.82, fh)
    sub(4.3, 1.04, "distance to the training set")
    ax.axvspan(0.8, 3.0, color="#f1f2ee", lw=0, zorder=0)
    ax.text(0.86, 18, "memorised", fontsize=4.6, color=muted, va="top")
    for ptn in E["points"]:
        if ptn["label"] not in short:
            continue
        tr, cr = ptn["train"], ptn["crystal"]
        name, col, off = short[ptn["label"]]
        ax.errorbar([tr[1]], [cr[1]], xerr=[[tr[1] - tr[0]], [tr[2] - tr[1]]], yerr=[[cr[1] - cr[0]], [cr[2] - cr[1]]],
                    fmt="o", ms=2.8, color=col, lw=0.5, capsize=0)
        ax.annotate(name, (tr[1], cr[1]), xytext=off, textcoords="offset points", fontsize=fl, color=col,
                    ha="right" if off[0] < 0 else "left")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.8, 15)
    ax.set_ylim(1.0, 20)
    ax.set_xticks([1, 3, 10])
    ax.set_xticklabels(["1", "3", "10"])
    ax.set_yticks([1, 3, 10])
    ax.set_yticklabels(["1", "3", "10"])
    tidy(ax, "to training (Å)", "to crystal (Å)")
    ax.text(0.97, 0.03, "EF-Tu states", transform=ax.transAxes, fontsize=4.6, color=muted, ha="right")
    ax = ax_at(5.64, fy0, 1.06, fh)
    sub(5.5, 1.2, "minor-state free energy")
    xx = np.array([0, 8])
    ax.fill_between(xx, xx + 6, xx + 11, color="#f3ead6", lw=0, zorder=0)
    ax.text(0.25, 16.6, "6–11 $k_BT$ too stable", fontsize=4.6, color=ptp.ARROW, va="top")
    ax.plot(xx, xx, color=grey, lw=0.4, ls=(0, (2, 1.5)))
    ax.text(6.9, 6.1, "agreement", fontsize=4.6, color=muted, ha="right", va="top", rotation=23)
    tags = {"chignolin unfolding": ("chignolin", (2, -8), "left"), "Src SH3–SH2 release (SAXS)": ("Src SH2", (3, -7), "left"),
            "Src SH3 release (binding cycle)": ("Src SH3", (3, 3), "left"), "p38α DFG flip": ("p38α DFG", (0, -8), "center")}
    for label, meas, model, bound in THERMO:
        ax.scatter([meas], [model], s=9, color=ptp.ARROW, lw=0, zorder=3)
        if bound:
            ax.annotate("", xy=(meas + (1.0 if bound == "lower" else -0.9), model), xytext=(meas, model),
                        arrowprops=dict(arrowstyle="-|>", color=ptp.ARROW, lw=0.5, mutation_scale=4))
        tg, off, ha_ = tags[label]
        ax.annotate(tg, (meas, model), xytext=off, textcoords="offset points", fontsize=4.8, color=ink, ha=ha_)
    ax.set_xlim(0, 7)
    ax.set_ylim(0, 17.5)
    ax.set_yticks([0, 5, 10, 15])
    tidy(ax, r"measured $\Delta F$ ($k_BT$)", r"model $\Delta F$ ($k_BT$)")

    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "fig_framework.pdf")
    fig.savefig(out / "fig_framework.png", dpi=220)
    plt.close(fig)
    log(f"wrote {out / 'fig_framework.pdf'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    ex = sub.add_parser("extract")
    ex.add_argument("--stages", nargs="+", default=list(STAGES), choices=list(STAGES))
    ex.add_argument("--force", action="store_true")
    pl = sub.add_parser("plot")
    pl.add_argument("--out", type=Path, required=True, help="the paper's figures/ directory")
    args = ap.parse_args()
    if args.cmd == "extract":
        extract(args.stages, args.force)
    else:
        plot(args.out)


if __name__ == "__main__":
    main()
