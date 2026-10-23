#!/usr/bin/env python
"""Basin persistence and MM/GBSA from the basin-start MD (energetics part 4, preliminary).

Reads ``outputs/analysis/energetics/md/traj/*.npz`` (written by ``md_run.py``) and writes ``md_summary.json`` and
``md_summary.png`` next to them. Rerun at any time: partial trajectories are analysed as far as they go.

State of each frame:
- chignolin: the basin's own CVs, Asp3 N - Gly7 O and Asp3 N - Thr8 O (Å); folded while Asp3 N - Thr8 O < 4 Å;
- MAP2K1-FZC: the ligand's heavy-atom RMSD to each pose (the first frame of each pose's first start), after
  superposing the pocket Cα (residues within 8 Å of the ligand); the frame takes the nearest pose;
- EF-Tu: Cα RMSD to the compact, half-open and open starts after superposing domains II-III (residues 211-403);
  the frame takes the nearest state.

MM/GBSA (MAP2K1-FZC): E(complex) - E(receptor) - E(ligand) in the simulation's force field and OBC2 solvent, one
trajectory, no entropy, every 5th frame after the first nanosecond; the error is the standard error over five
blocks. Needs the OpenMM environment (``amber_ff``); the persistence part runs in any environment with numpy.

    /scratch/mh7373/envs/amber_ff/.pixi/envs/default/bin/python scripts/energetics/md_analyze.py [--no-gbsa]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "outputs/analysis/energetics/md"
SEL = REPO / "outputs/analysis/basin_structures/selection.json"
EFTU_CORE = (211, 403)
FOLDED_A = 4.0
POCKET_A = 8.0
GBSA_STRIDE = 5
SKIP_NS = 1.0


def load(name: str) -> dict:
    z = np.load(OUT / "traj" / f"{name}.npz", allow_pickle=False)
    atoms = json.loads(str(z["atoms"]))
    heavy = z["heavy"]
    return {"name": name, "xyz": z["xyz"], "xyz_all": z["xyz_all"], "t": z["time_ns"], "heavy": heavy,
            "atoms": [atoms[i] for i in heavy], "all_atoms": atoms, "lig": z["lig"], "n_prot": int(z["n_prot"]),
            "start": json.loads(str(z["start"])), "final": bool(z["final"]), "ns_per_day": float(z["ns_per_day"])}


def kabsch(mob: np.ndarray, ref: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cm, cr = mob.mean(0), ref.mean(0)
    u, _, vt = np.linalg.svd((mob - cm).T @ (ref - cr))
    d = np.sign(np.linalg.det(u @ vt))
    return u @ np.diag([1, 1, d]) @ vt, cm, cr


def rmsd_after_fit(X: np.ndarray, ref: np.ndarray, fit: np.ndarray, sel: np.ndarray) -> np.ndarray:
    """Per-frame RMSD over ``sel`` after superposing ``fit`` on the reference."""
    out = np.empty(len(X))
    for i, x in enumerate(X):
        r, cm, cr = kabsch(x[fit], ref[fit])
        y = (x[sel] - cm) @ r + cr
        out[i] = np.sqrt(((y - ref[sel]) ** 2).sum(1).mean())
    return out


def index(atoms: list, key) -> np.ndarray:
    return np.array([i for i, a in enumerate(atoms) if key(a)])


def model_landscape() -> dict:
    """The model's -ln p of each basin relative to basin 1 (``selection.json`` populations)."""
    S = json.loads(SEL.read_text())
    out = {}
    for t in ("chignolin", "mek1", "cryptic"):
        pops = [b["pop"] for b in S[t]["basins"]]
        out[t] = [None if p <= 0 else float(-np.log(p / pops[0])) for p in pops]
    return out


def chignolin(T: dict) -> dict:
    a = T["atoms"]
    i3 = index(a, lambda x: x[1] == 3 and x[3] == "N")[0]
    i7 = index(a, lambda x: x[1] == 7 and x[3] == "O")[0]
    i8 = index(a, lambda x: x[1] == 8 and x[3] == "O")[0]
    X = T["xyz"]
    d7 = np.linalg.norm(X[:, i3] - X[:, i7], axis=1)
    d8 = np.linalg.norm(X[:, i3] - X[:, i8], axis=1)
    folded = d8 < FOLDED_A
    return {"cv": {"d_asp3n_gly7o": d7.tolist(), "d_asp3n_thr8o": d8.tolist()}, "state": np.where(folded, "folded",
            "frayed").tolist(), "frac": {"folded": float(folded.mean()), "frayed": float(1 - folded.mean())}}


def nearest_state(T: dict, refs: dict, fit_fn, sel_fn) -> dict:
    d = {}
    for s, R in refs.items():
        fit, sel = fit_fn(T), sel_fn(T)
        d[s] = rmsd_after_fit(T["xyz"], R["xyz"][0], fit, sel)
    names = list(d)
    D = np.vstack([d[s] for s in names])
    lab = np.array(names)[D.argmin(0)]
    return {"cv": {f"rmsd_to_{s}": d[s].tolist() for s in names}, "state": lab.tolist(),
            "frac": {s: float((lab == s).mean()) for s in names}}


def mm_gbsa(T: dict, platform: str = "CPU") -> dict | None:
    """Single-trajectory MM/GBSA of the ligand (kJ/mol), with its five-block standard error."""
    try:
        import openmm as mm
        from openmm import app, unit
    except ImportError:
        return None
    sys.path.insert(0, str(REPO / "scripts/energetics"))
    import md_run as R

    B = R.build(T["start"])
    top, n_prot = B["top"], B["n_prot"]
    plat = mm.Platform.getPlatformByName(platform)
    props = {"Precision": "double"} if platform == "CUDA" else {"Threads": "1"}

    def ctx_of(system):
        return mm.Context(system, mm.VerletIntegrator(0.001), plat, props)

    # the complex as simulated; the receptor and the ligand alone, each in its own OBC2 solvent
    cx = ctx_of(B["system"])
    keep_r = app.Modeller(top, B["pos"] * unit.nanometer)
    keep_r.delete([a for a in keep_r.topology.atoms() if a.index >= n_prot])
    rsys = R.ae._ff().createSystem(keep_r.topology, nonbondedMethod=app.NoCutoff, constraints=None)
    R.add_obc2(rsys, keep_r.topology)
    rx = ctx_of(rsys)
    # the ligand alone: the complex system restricted to the ligand's particles and terms
    lsys = _subsystem(B["system"], np.arange(n_prot, top.getNumAtoms()))
    lx = ctx_of(lsys)
    X = T["xyz_all"]
    t = T["t"]
    idx = [i for i in range(len(X)) if t[i] >= SKIP_NS][::GBSA_STRIDE]
    if len(idx) < 5:
        return None
    dg, lj, coul = [], [], []
    for i in idx:
        p = X[i] * 0.1
        e = []
        for c, sl in ((cx, slice(None)), (rx, slice(0, n_prot)), (lx, slice(n_prot, None))):
            c.setPositions(p[sl])
            e.append(c.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole))
        dg.append(e[0] - e[1] - e[2])
    dg = np.array(dg)
    blocks = np.array_split(dg, 5)
    bm = np.array([b.mean() for b in blocks])
    return {"mean": float(dg.mean()), "sem_blocks": float(bm.std(ddof=1) / np.sqrt(len(bm))), "n": int(len(dg)),
            "series": dg.tolist(), "t": [float(t[i]) for i in idx]}


def _subsystem(system, atoms: np.ndarray):
    """A system of the given atoms only, with every force term among them (nonbonded, GB, bonded)."""
    import openmm as mm

    amap = {int(a): k for k, a in enumerate(atoms)}
    sub = mm.System()
    for a in atoms:
        sub.addParticle(system.getParticleMass(int(a)))
    for f in system.getForces():
        if isinstance(f, mm.HarmonicBondForce):
            g = mm.HarmonicBondForce()
            for k in range(f.getNumBonds()):
                i, j, r0, kk = f.getBondParameters(k)
                if i in amap and j in amap:
                    g.addBond(amap[i], amap[j], r0, kk)
        elif isinstance(f, mm.HarmonicAngleForce):
            g = mm.HarmonicAngleForce()
            for k in range(f.getNumAngles()):
                i, j, l, t0, kk = f.getAngleParameters(k)
                if i in amap and j in amap and l in amap:
                    g.addAngle(amap[i], amap[j], amap[l], t0, kk)
        elif isinstance(f, mm.PeriodicTorsionForce):
            g = mm.PeriodicTorsionForce()
            for k in range(f.getNumTorsions()):
                i, j, l, m, n, ph, kk = f.getTorsionParameters(k)
                if all(x in amap for x in (i, j, l, m)):
                    g.addTorsion(amap[i], amap[j], amap[l], amap[m], n, ph, kk)
        elif isinstance(f, mm.NonbondedForce):
            g = mm.NonbondedForce()
            g.setNonbondedMethod(mm.NonbondedForce.NoCutoff)
            for a in atoms:
                g.addParticle(*f.getParticleParameters(int(a)))
            for k in range(f.getNumExceptions()):
                i, j, q, s, e = f.getExceptionParameters(k)
                if i in amap and j in amap:
                    g.addException(amap[i], amap[j], q, s, e)
        elif isinstance(f, mm.GBSAOBCForce):
            g = mm.GBSAOBCForce()
            g.setNonbondedMethod(mm.GBSAOBCForce.NoCutoff)
            g.setSolventDielectric(f.getSolventDielectric())
            g.setSoluteDielectric(f.getSoluteDielectric())
            for a in atoms:
                g.addParticle(*f.getParticleParameters(int(a)))
        else:
            continue
        sub.addForce(g)
    return sub


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-gbsa", action="store_true", help="reuse cached MM/GBSA only")
    ap.add_argument("--platform", default="CPU", help="OpenMM platform for MM/GBSA (CUDA in the GPU job)")
    args = ap.parse_args()
    cache_p = OUT / "mmgbsa.json"
    cache = json.loads(cache_p.read_text()) if cache_p.is_file() else {}
    T = {p.stem: load(p.stem) for p in sorted((OUT / "traj").glob("*.npz"))}
    T = {k: v for k, v in T.items() if len(v["t"]) >= 5}
    res: dict = {"model_minus_ln_p": model_landscape(), "runs": {}}
    # MAP2K1-FZC: pocket and ligand from the first pose's first start
    mek = {k: v for k, v in T.items() if k.startswith("mek1_")}
    if mek:
        refs = {s: T[f"mek1_{s}_0"] for s in ("pose1_crystal", "pose2_flipped", "pose3_rare") if f"mek1_{s}_0" in T}
        r0 = next(iter(refs.values()))
        lig = index(r0["atoms"], lambda a: a[2] not in PROTEIN)
        ca = index(r0["atoms"], lambda a: a[3] == "CA" and a[2] in PROTEIN)
        dmin = np.linalg.norm(r0["xyz"][0][ca][:, None] - r0["xyz"][0][lig][None], axis=2).min(1)
        pocket = ca[dmin < POCKET_A]
        for k, v in mek.items():
            res["runs"][k] = {**nearest_state(v, refs, lambda _: pocket, lambda _: lig), "ns": float(v["t"][-1]),
                              "start_state": v["start"]["state"], "final": v["final"]}
            g = cache.get(k)
            if not args.no_gbsa and (g is None or g.get("upto_ns", 0) < float(v["t"][-1])):
                g = mm_gbsa(v, args.platform)
                if g:
                    g["upto_ns"] = float(v["t"][-1])
                    cache[k] = g
                    cache_p.write_text(json.dumps(cache))
            if g:
                res["runs"][k]["mmgbsa_kj"] = g
                print(f"{k}: MM/GBSA {g['mean']:.1f} ± {g['sem_blocks']:.1f} kJ/mol ({g['n']} frames)", flush=True)
    eftu = {k: v for k, v in T.items() if k.startswith("eftu_")}
    if eftu:
        refs = {s: T[f"eftu_{s}_0"] for s in ("compact", "half_open", "open") if f"eftu_{s}_0" in T}
        r0 = next(iter(refs.values()))
        ca = index(r0["atoms"], lambda a: a[3] == "CA")
        core = ca[[(EFTU_CORE[0] <= r0["atoms"][i][1] <= EFTU_CORE[1]) for i in ca]]
        for k, v in eftu.items():
            res["runs"][k] = {**nearest_state(v, refs, lambda _: core, lambda _: ca), "ns": float(v["t"][-1]),
                              "start_state": v["start"]["state"], "final": v["final"]}
    for k, v in T.items():
        if k.startswith("chignolin_"):
            res["runs"][k] = {**chignolin(v), "ns": float(v["t"][-1]), "start_state": v["start"]["state"],
                              "final": v["final"]}
    for k, v in T.items():
        res["runs"][k]["time_ns"] = v["t"].tolist()
        res["runs"][k]["ns_per_day"] = v["ns_per_day"]
        r = res["runs"][k]
        # persistence: the time until the trajectory first spends 1 ns away from its starting state
        st = np.array(r["state"])
        own = st == r["start_state"]
        win = max(int(round(1.0 / (v["t"][1] - v["t"][0]))), 1) if len(v["t"]) > 1 else 1
        left = np.convolve(~own, np.ones(win), "valid") >= win
        r["left_at_ns"] = float(v["t"][int(np.argmax(left))]) if left.any() else None
        r["frac_in_start_state"] = float(own.mean())
        print(f"{k:24s} {r['ns']:6.1f} ns  in start state {r['frac_in_start_state']:.2f}  left at {r['left_at_ns']}  "
              f"{ {s: round(f, 2) for s, f in r['frac'].items()} }", flush=True)
    (OUT / "md_summary.json").write_text(json.dumps(res))
    plot(res)


PROTEIN = set("ALA ARG ASN ASP CYS GLN GLU GLY HIS HID HIE HIP ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL".split())


def plot(res: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    for f_ in sorted(Path.home().joinpath(".local/share/fonts/cmu").glob("cmun*.otf")):
        font_manager.fontManager.addfont(str(f_))
    plt.rcParams.update({"font.family": "serif", "font.serif": ["CMU Serif"], "mathtext.fontset": "cm", "font.size": 7})
    R = res["runs"]
    fig, axs = plt.subplots(1, 4, figsize=(6.9, 2.0), gridspec_kw=dict(wspace=0.45))
    col = {"folded": "#2f6f4f", "frayed": "#c4572a", "pose1_crystal": "#2f6f4f", "pose2_flipped": "#c4572a",
           "pose3_rare": "#6a4c93", "compact": "#2f6f4f", "half_open": "#d4a017", "open": "#c4572a"}
    ax = axs[0]
    for k, r in sorted(R.items()):
        if k.startswith("chignolin_"):
            ax.plot(r["time_ns"], r["cv"]["d_asp3n_thr8o"], lw=0.5, color=col[r["start_state"]], alpha=0.8)
    ax.axhline(FOLDED_A, color="0.5", lw=0.5, ls=":")
    ax.set_xlabel("time (ns)")
    ax.set_ylabel("Asp3 N–Thr8 O (Å)")
    ax.set_title("chignolin", fontsize=7)
    ax = axs[1]
    for k, r in sorted(R.items()):
        if k.startswith("mek1_"):
            s = r["start_state"]
            ax.plot(r["time_ns"], r["cv"][f"rmsd_to_{s}"], lw=0.5, color=col[s], alpha=0.8)
    ax.set_xlabel("time (ns)")
    ax.set_ylabel("ligand RMSD to its start pose (Å)")
    ax.set_title("MAP2K1–FZC", fontsize=7)
    ax = axs[2]
    for k, r in sorted(R.items()):
        if k.startswith("eftu_") and "rmsd_to_compact" in r["cv"] and "rmsd_to_open" in r["cv"]:
            ax.plot(r["cv"]["rmsd_to_compact"], r["cv"]["rmsd_to_open"], lw=0.5, color=col[r["start_state"]], alpha=0.8)
            ax.plot(r["cv"]["rmsd_to_compact"][0], r["cv"]["rmsd_to_open"][0], "o", ms=2.5, color=col[r["start_state"]])
    ax.set_xlabel("Cα RMSD to compact (Å)")
    ax.set_ylabel("Cα RMSD to open (Å)")
    ax.set_title("EF-Tu (domains II–III superposed)", fontsize=7)
    ax = axs[3]
    poses = ("pose1_crystal", "pose2_flipped", "pose3_rare")
    for j, s in enumerate(poses):
        vals = [(r["mmgbsa_kj"]["mean"], r["mmgbsa_kj"]["sem_blocks"]) for k, r in R.items()
                if k.startswith("mek1_") and r["start_state"] == s and "mmgbsa_kj" in r]
        for i, (m, e) in enumerate(vals):
            ax.errorbar(j + 0.15 * (i - 0.5), m, yerr=e, fmt="o", ms=3, color=col[s], lw=0.7)
    ax.set_xticks(range(3))
    ax.set_xticklabels(["pose 1", "pose 2", "pose 3"])
    ax.set_ylabel("MM/GBSA (kJ/mol)")
    ax.set_title("FZC binding, end point", fontsize=7)
    for a in axs:
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
        a.tick_params(labelsize=6, length=2)
    fig.subplots_adjust(left=0.06, right=0.99, bottom=0.2, top=0.88)
    fig.savefig(OUT / "md_summary.png", dpi=220)


if __name__ == "__main__":
    main()
