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
    """C: per-rung CV distributions and neighbour swap acceptance of the Composite Explore ladder."""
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
          "motions": stage_motions, "buildup": stage_buildup}


def extract(names: list[str], force: bool) -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    for name in names:
        if (DATA / f"{name}.npz").is_file() and not force:
            log(f"{name}: cached")
            continue
        STAGES[name]()


# -------------------------------------------------------------------------------------------------------- plot
FW, FH = 6.75, 4.75
DOM_I = "#b5862a"      # EF-Tu domain I (the G domain, which swings)
DOM_REST = "#4b5f9e"   # domains II and III
#: pocket-RMSD bands (Å) of the compact, half-open and open forms, shared by the trace and the bias build-up of B
BANDS = ((0, 6, "#e3e9f0"), (6, 10, "#f3ead6"), (13, 17, "#eee0da"))
#: Case studies of the target-by-target section: (target, title, the paper inset shown, short axis labels)
CASES = [
    ("chignolin", "Chignolin", "frayed", ("D3 N–G7 O (Å)", "D3 N–T8 O (Å)")),
    ("mek1", "MAP2K1–FZC", "lig2", ("ligand RMSD (Å)", "ligand–pocket (Å)")),
    ("kinase", "Src kinase", "C", ("RMSD inactive (Å)", "RMSD active (Å)")),
    ("cryptic", "EF-Tu", "half", ("pocket RMSD (Å)", "$R_g$ (Å)")),
    ("p38_gg5", "p38α + 4-FPP", "b2", ("ligand RMSD (Å)", "lipid-pose RMSD (Å)")),
]
#: Measured against modelled free energies (kT; Appendix F of the paper): (label, measured, model, bound)
THERMO = [
    ("chignolin unfolding", 0.21, 10.3, None),
    ("Src SH3–SH2 release (SAXS)", 1.5, 7.1, None),
    ("Src SH3 release (binding cycle)", 1.7, 12.0, "upper"),
    ("p38α DFG flip", 3.4, 8.8, "lower"),
]


def plot(out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.lines import Line2D

    from scripts.progress_report import paper_target_panels as ptp  # the paper's rcParams, palette and surfaces
    from scripts.progress_report.paper_figures import MCOL, MNAME

    ink, grey, muted = ptp.INK, "#a3a8a0", "#6b7169"
    fig = plt.figure(figsize=(FW, FH))
    fs, fl, ft = 5.0, 5.5, 6.0  # tick, axis-label and subplot-title sizes

    def ax_at(x, y, w, h):
        return fig.add_axes([x / FW, y / FH, w / FW, h / FH])

    def head(x, y, letter, title):
        fig.text(x / FW, y / FH, letter, fontsize=10, fontweight="bold", family="sans-serif", va="top")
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

    def colorbar(x, y, h, cmap, lo, hi, label):
        cb = fig.add_axes([x / FW, y / FH, 0.03 / FW, h / FH])
        fig.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(lo, hi)), cax=cb)
        cb.tick_params(labelsize=4.4, length=1.2, pad=0.8, width=0.3)
        cb.set_title(label, fontsize=4.6, pad=4.0)

    # three tight rows: theory on EF-Tu, then the results
    R1, R2, R3 = FH - 0.02, 3.02, 1.32

    # ---- A  one generation of the shipped sampler
    head(0.0, R1, "A", "One generation")
    P = np.load(DATA / "path.npz")
    ca, dom, sig, rg_a, nv = P["ca"].astype(float), P["domain"], P["sigma"], P["rg_A"], P["noise_var"]
    frames = [0, int(np.argmin(np.abs(sig - 60.0))), int(np.argmin(np.abs(sig - 6.0))), len(sig) - 1]
    basis = basis_of(ca[-1])
    for j, k in enumerate(frames):
        ax = ax_at(0.2 + j * 0.49, R1 - 0.76, 0.46, 0.46)
        draw_ca(ax, ca[k], dom, basis, ca[k].mean(0), line=(j == 3), size=0.5 if j < 2 else 0.7)
        lab = r"$\mathbf{x}_0$" if j == 0 else (r"$\mathbf{x}_L$" if j == 3 else rf"$\mathbf{{x}}_{{{k}}}$")
        ax.set_title(lab, fontsize=ft, pad=0.5)
    ax = ax_at(0.42, R1 - 1.45, 1.74, 0.5)
    st = np.arange(len(sig))
    pos = sig > 0
    ax.semilogy(st[pos], sig[pos], color=DOM_REST, lw=0.9)
    ax.semilogy(st, rg_a, color=DOM_I, lw=0.9)
    ax.text(42, sig[42] * 2.4, r"$\sigma_k$", color=DOM_REST, fontsize=fl + 0.5)
    ax.text(145, rg_a[145] * 3.0, r"$R_g(\mathbf{x}_k)$", color=DOM_I, fontsize=fl + 0.5)
    tail = np.flatnonzero(nv == 0)
    if tail.size:
        ax.axvspan(tail.min(), st[-1], color="#eceae2", lw=0, zorder=0)
    for k in frames:
        ax.axvline(k, color=grey, lw=0.3, ls=(0, (2, 1.5)), zorder=0)
    ax.set_xlim(0, st[-1])
    ax.set_ylim(0.3, 2e4)
    ax.set_yticks([1, 1e2, 1e4])
    tidy(ax, "denoising step $k$", "Å")

    # ---- B  path sampling with OPES
    xB = 2.24
    head(xB, R1, "B", "Path sampling with OPES")
    C = np.load(DATA / "chain.npz")
    steps, cv, rounds = C["steps"], C["cv"].astype(float), C["rounds"]
    tx, tw = xB + 0.3, 1.84
    ax = ax_at(tx, R1 - 0.93, tw, 0.34)
    ax.plot(steps, cv[:, CV_X] * 10.0, color=ink, lw=0.3)
    for lo, hi, col in BANDS:
        ax.axhspan(lo, hi, color=col, lw=0, zorder=0)
    pts = [(r, cv[steps == r][0, CV_X] * 10.0) for r in rounds]
    ax.scatter(*zip(*pts), s=7, color=DOM_I, zorder=3, lw=0)
    ax.set_xlim(0, steps[-1])
    ax.set_ylim(0, 18)
    ax.set_yticks([0, 8, 16])
    tidy(ax, "", "pocket\nRMSD (Å)")
    ax.set_xlabel("MC round", fontsize=fl, labelpad=-1, loc="right")
    sca, sdom = C["ca"].astype(float), C["domain"]
    rest = np.flatnonzero(sdom == 2)
    al = [sca[0]] + [kabsch_onto(sca[i], sca[0], rest) for i in (1, 2)]
    b2 = basis_of(sca[0])
    for i, (r, yv) in enumerate(pts):
        cx = tx + tw * (0.12 + 0.38 * i)
        a2 = ax_at(cx - 0.2, R1 - 0.55, 0.4, 0.29)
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
        at = int(np.argmin(np.abs(x - 11.5)))
        ax.text(x[at], fv[at] - 2.5, "$F$", fontsize=fl + 0.5, color=ink, va="top", ha="left")
        ax.text(x[at], (fv + vv[show[-1]])[at] + 1.5, "$F+V_t$", fontsize=fl + 0.5, color=tcm(1.0), va="bottom")
        ax.text(0.99, 0.05, f"round {int(rr[show[0]])} → {int(rr[show[-1]]):,}", transform=ax.transAxes,
                fontsize=4.6, color=tcm(0.55), ha="right", va="bottom")
        ax.set_xlim(0, 16.5)
        ax.set_ylim(0, 31)
        ax.set_xticks([0, 4, 8, 12, 16])
        ax.set_yticks([0, 10, 20, 30])
        tidy(ax, "", "$k_BT$")
        ax.set_xlabel("pocket RMSD (Å)", fontsize=fl, labelpad=-1, loc="right")

    # ---- C  replica exchange and the free energy
    xC = 4.62
    head(xC, R1, "C", "Replica exchange → free energy")
    cy, ch = R1 - 1.45, 1.14
    if (DATA / "ladder.npz").is_file():
        L = np.load(DATA / "ladder.npz")
        hx, ex, gam, sacc = L["hx"], L["ex"] * 10, L["gamma"], L["swap_acc"]
        hn = hx / np.maximum(hx.sum(1, keepdims=True), 1)
        ax = ax_at(xC + 0.24, cy, 0.58, ch)
        ax.imshow(np.log10(hn + 1e-5), origin="lower", aspect="auto", extent=[ex[0], ex[-1], -0.5, len(gam) - 0.5],
                  cmap=ptp.FES_CMAP.reversed(), vmin=-4.5, vmax=-0.5, interpolation="nearest")
        ax.set_xlim(0, 12)
        ax.set_xticks([0, 4, 8])
        ax.set_yticks([0, len(gam) - 1])
        ax.set_yticklabels([f"{gam[0]:.1f}", f"{gam[-1]:.1f}"])
        tidy(ax, "pocket RMSD (Å)", "tilt γ")
        a2 = ax_at(xC + 0.85, cy, 0.16, ch)
        a2.plot(sacc, np.arange(len(sacc)) + 0.5, color=DOM_REST, lw=0.7)
        a2.set_ylim(-0.5, len(gam) - 0.5)
        a2.set_xlim(0, 1)
        a2.set_yticks([])
        a2.set_xticks([0, 1])
        tidy(a2, size=4.6)
        a2.set_title("swap", fontsize=fl, pad=1.5)
    if (DATA / "fes.npz").is_file():
        F = np.load(DATA / "fes.npz")
        f = F["f_" + FES_CELL]
        gx, gy = F["gx"] * 10, F["gy"] * 10
        xc, yc = 0.5 * (gx[1:] + gx[:-1]), 0.5 * (gy[1:] + gy[:-1])
        cap = 25.0
        ax = ax_at(xC + 1.31, cy, 0.5, ch)
        fin = np.isfinite(f)
        ax.contourf(xc, yc, np.where(fin & (f <= cap), f, np.nan), levels=np.linspace(0, cap, 26), cmap=ptp.FES_CMAP)
        ax.contour(xc, yc, np.where(fin, f, np.nan), levels=np.arange(4, cap + 1e-6, 4), colors=[ink],
                   linewidths=0.2, alpha=0.45)
        ax.set_xlim(0, 16.5)
        ax.set_xticks([0, 8, 16])
        ax.set_ylim(20.6, 24.0)
        tidy(ax, "pocket RMSD (Å)", "$R_g$ (Å)")
        colorbar(xC + 1.86, cy, ch, ptp.FES_CMAP, 0, cap, "$F/k_BT$")

    # ---- D  exploration against convergence
    head(0.0, R2, "D", "Exploration vs. convergence")
    conv = {t.stem: json.loads(t.read_text()) for t in sorted(CONV.parent.glob("*.json")) if t.stem != "summary"}
    ax = ax_at(0.36, R2 - 0.8, 1.0, 0.5)
    for m, c in conv[TARGET]["cells"].items():
        xs_ = np.asarray(c["x"], float)
        es_ = np.asarray([np.nan if e is None else e for e in c["err"]], float)
        keep = xs_ >= 3.0
        ax.loglog(xs_[keep], es_[keep], color=MCOL[m], lw=0.7)
    xr = np.array([30.0, 1500.0])
    ax.loglog(xr, 0.6 * (xr / xr[0]) ** -0.5, color=grey, lw=0.5, ls=(0, (2, 1.5)))
    ax.text(xr[0] * 3, 0.6 * 3 ** -0.5 * 1.9, "$n^{-1/2}$", fontsize=fl, color=muted, va="bottom")
    tidy(ax, "compute", r"$\varepsilon$ ($k_BT$)", size=4.6)
    ax = ax_at(0.36, R2 - 1.44, 1.0, 0.44)

    def at_budget(c, key, budget):
        xs = np.asarray(c["x"], float)
        ys = np.asarray([np.nan if v is None else v for v in c[key]], float)
        ok = np.isfinite(ys)
        return float(np.interp(budget, xs[ok], ys[ok]))

    rel = {m: [] for m in MNAME if m != "iid"}
    for d in conv.values():
        cells = d["cells"]
        if "iid" not in cells:
            continue
        budget = min(c["x"][-1] for c in cells.values())
        c0, e0 = at_budget(cells["iid"], "coverage", budget), at_budget(cells["iid"], "err", budget)
        for m, c in cells.items():
            if m != "iid":
                rel[m].append((at_budget(c, "coverage", budget) - c0, at_budget(c, "err", budget) / e0))
    ax.axhline(1, color=grey, lw=0.4, ls=(0, (2, 1.5)), zorder=0)
    ax.axvline(0, color=grey, lw=0.4, ls=(0, (2, 1.5)), zorder=0)
    for m, v in rel.items():
        xs_, ys_ = np.array(v).T
        ax.scatter(xs_, ys_, s=4, color=MCOL[m], alpha=0.35, lw=0, zorder=2)
        ax.scatter([np.median(xs_)], [np.exp(np.median(np.log(ys_)))], s=22, marker="D", color=MCOL[m],
                   edgecolor=ink, lw=0.4, zorder=4)
    ax.scatter([0], [1], s=22, marker="D", color=MCOL["iid"], edgecolor=ink, lw=0.4, zorder=5)
    ax.set_yscale("log")
    ax.set_xlim(-0.08, 1.0)
    ax.set_ylim(0.7, 50)
    ax.set_yticks([1, 3, 10, 30])
    ax.set_yticklabels(["1", "3", "10", "30"])
    tidy(ax, "coverage gain over i.i.d.", "error ÷ i.i.d.", size=4.6)
    for i, m in enumerate(MNAME):
        y = R2 - 0.42 - 0.13 * i
        fig.text(1.42 / FW, y / FH, "●", color=MCOL[m], fontsize=5.0, va="center")
        fig.text(1.52 / FW, y / FH, MNAME[m].replace("Composite", "Comp."), fontsize=4.8, va="center", color=ink)

    # ---- E  case studies
    xE = 2.24
    head(xE, R2, "E", "Case studies")
    cw = (FW - xE - 0.1) / len(CASES)
    for j, (t, title, key, (xl, yl)) in enumerate(CASES):
        P_ = ptp.PANELS[t]
        x = xE + j * cw
        fig.text((x + cw / 2 + 0.06) / FW, (R2 - 0.24) / FH, title, fontsize=ft, ha="center", va="top", color=ink)
        spec = P_["insets"][key]
        ai = ax_at(x + 0.12, R2 - 0.84, cw - 0.12, 0.56)
        ai.imshow(plt.imread(INSETS / f"{spec['stem']}.png"))
        ai.axis("off")
        ax = ax_at(x + 0.32, R2 - 1.42, cw - 0.4, 0.52)
        B, _ = ptp.draw_fes(ax, t, P_["method"], P_.get("cap", ptp.CAP), label=False)
        ax.set_xlabel(xl, fontsize=4.8, labelpad=0.6)
        ax.set_ylabel(yl, fontsize=4.8, labelpad=0.6)
        ax.tick_params(labelsize=4.4, length=1.1, pad=0.5, width=0.3)
        mark = next(m for m in P_["marks"] if m["key"] == spec["mark"])
        sx, sy = ptp.sc(B["cv_x"]), ptp.sc(B["cv_y"])
        at = mark["at"]
        if at[0] == "basin":
            c = B["basins"][at[1] - 1]["centre"]
            q = (c[0] * sx, c[1] * sy)
        elif at[0] == "region":
            c = B["cells"]["iid"]["regions"][at[1]]["median"]
            q = (c[0] * sx, c[1] * sy)
        elif at[0] == "stop":
            q = tuple(ptp.notes(at[1])["stops"][at[2]]["map_point_A"])
        else:
            nn = ptp.notes(at[1])
            q = (nn[at[2]], nn[at[3]])
        ax.scatter([q[0]], [q[1]], s=10, facecolor="white", edgecolor=ptp.ARROW, lw=0.6, zorder=8, clip_on=False)
        leader(ax, q, x + 0.06 + cw / 2, R2 - 0.84, ptp.ARROW)

    # ---- F  against experiment and the training set
    head(0.0, R3, "F", "Against experiment and training data")
    fy0, fh = 0.27, 0.8
    M = np.load(DATA / "motions.npz")
    ax = ax_at(0.42, fy0, 1.62, fh)
    mv, ok = M["moving"], M["ok"]
    ax.scatter(M["crystal_A"][ok & ~mv], M["model_A"][ok & ~mv], s=1.6, color=DOM_REST, lw=0)
    ax.scatter(M["crystal_A"][mv], M["model_A"][mv], s=1.6, color=DOM_I, lw=0)
    lim = 65.0
    ax.plot([0, lim], [0, lim], color=grey, lw=0.4, ls=(0, (2, 1.5)))
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.text(3, 52, rf"motions, $\rho$ = {float(M['spearman_moving']):.3f}", fontsize=fl, color=DOM_I)
    tidy(ax, f"crystal shift {M['states'][0]}→{M['states'][1]} (Å)", "model shift (Å)")
    E = json.loads((REPO / "outputs/analysis/experiment_check/fig_experiment.json").read_text())
    short = {"EF-Tu compact": ("compact", DOM_REST, (4, 2)), "EF-Tu half-open": ("half-open", ptp.ARROW, (-4, 3)),
             "EF-Tu open": ("open", "#5b2a86", (4, -7)), "Src basin": ("Src", "#1f9d63", (4, 2))}
    ax = ax_at(2.66, fy0, 1.62, fh)
    ax.axvspan(0.3, 3.0, color="#f1f2ee", lw=0, zorder=0)
    ax.text(0.34, 13, "memorised", fontsize=fl, color=muted, va="top")
    for ptn in E["points"]:
        tr, cr = ptn["train"], ptn["crystal"]
        name, col, off = short.get(ptn["label"], (ptn["label"], ink, (4, 2)))
        ax.errorbar([tr[1]], [cr[1]], xerr=[[tr[1] - tr[0]], [tr[2] - tr[1]]], yerr=[[cr[1] - cr[0]], [cr[2] - cr[1]]],
                    fmt="o", ms=2.8, color=col, lw=0.5, capsize=0)
        ax.annotate(name, (tr[1], cr[1]), xytext=off, textcoords="offset points", fontsize=fl, color=col,
                    ha="right" if off[0] < 0 else "left")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.3, 15)
    ax.set_ylim(0.3, 20)
    tidy(ax, "to nearest training entry (Å)", "to nearest\ncrystal (Å)")
    ax = ax_at(4.9, fy0, 1.82, fh)
    xx = np.array([0, 8])
    ax.fill_between(xx, xx + 6, xx + 11, color="#f3ead6", lw=0, zorder=0)
    ax.plot(xx, xx, color=grey, lw=0.4, ls=(0, (2, 1.5)))
    tags = {"chignolin unfolding": "chignolin", "Src SH3–SH2 release (SAXS)": "Src clamp",
            "Src SH3 release (binding cycle)": "Src SH3", "p38α DFG flip": "p38α DFG"}
    for label, meas, model, bound in THERMO:
        ax.scatter([meas], [model], s=9, color=ptp.ARROW, lw=0, zorder=3)
        if bound:
            ax.annotate("", xy=(meas + (1.0 if bound == "lower" else -0.9), model), xytext=(meas, model),
                        arrowprops=dict(arrowstyle="-|>", color=ptp.ARROW, lw=0.5, mutation_scale=4))
        ax.annotate(tags[label], (meas, model), xytext=(3, -7 if ("SAXS" in label or "chignolin" in label) else 3),
                    textcoords="offset points",
                    fontsize=fl, color=ink)
    ax.set_xlim(0, 7)
    ax.set_ylim(0, 17.5)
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
