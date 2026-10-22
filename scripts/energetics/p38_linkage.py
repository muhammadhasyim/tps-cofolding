#!/usr/bin/env python
"""Linkage of p38alpha states across ligand conditions (energetics plan, part 2; preliminary).

For a state pair (A, B) read the same way in every condition, the model's landscape difference
Delta(c) = -ln[p_A(c) / p_B(c)] and its shift against the protein alone,

    DDelta(c) = Delta(c) - Delta(apo),

which a thermodynamic cycle reads as the difference in binding free energy of the ligand(s) of condition c to state A
against state B (in kT, only where compared with experiment). State pairs, per structure (UniProt numbering; model =
UniProt - 3):

* DFG: out-like when d(Phe169 CZ, Lys53 CA) < 12 A (``experiment_p38_dfg.py``), in otherwise; and, orthogonal to
  the DFG-in sub-state shift that the first readout also picks up, out when d(Phe169 CZ, Leu74 CD1) > 10 A;
* Tyr35 gate: chi1 of Tyr35 in (-120, 0) deg = open (shape B, -55 deg), in [0, 120) = closed (shape A, +60 deg; the
  1A9U position), ``08_p38_two_pockets.md`` section 2.2.

Weights: i.i.d. uniform (every draw up to the cell's frozen-matrix round); every other cell the paper's kept rows and
SNIS weights with the bias in force before each draw (``experiment_ensembles.load_cell``), the untempered replica of a
ladder. The 1a9u OPES cells are the runs without the occupancy freeze. Epoch MBAR is not applied here (preliminary):
OPES cells whose bias moved after burn-in are flagged. Ranges: 16-84% of a bootstrap over 10 blocks of rounds.

    PYTHONPATH=src:. python -m scripts.energetics.p38_linkage [--methods iid composite_metad ...]
Writes outputs/analysis/energetics/linkage/p38_rows/<target>__<method>.npz (per-structure readouts and weights) and
p38_linkage.json.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[2]
OUT = _REPO / "outputs/analysis/energetics/linkage"
ROWS = OUT / "p38_rows"
FREEZE = Path("/scratch/mh7373/tps-cofolding/outputs/analysis/matrix_freeze_20261020/manifest.json")
TARGETS = ("p38_apo", "p38_gg5", "p38_sb2_gg5", "1a9u")
COND = {"p38_apo": "no ligand", "p38_gg5": "4-FPP", "p38_sb2_gg5": "SB203580 + 4-FPP", "1a9u": "SB203580"}
METHODS = ("iid", "opes_metad", "opes_explore", "composite_metad", "composite_explore")
NOFREEZE = {("1a9u", "opes_metad"), ("1a9u", "opes_explore")}
OFFSET = 3
DFG_OUT_A = 12.0
#: second DFG readout: d(Phe169 CZ, Leu74 CD1), DFG-in crystals 5.9-6.9 A, DFG-out 1KV2 15.7 A
DFG_OUT_L74_A = 10.0
CHUNK = 4096
N_BLOCKS, N_BOOT = 10, 400


def dihedral(p0, p1, p2, p3) -> np.ndarray:
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    b1n = b1 / np.linalg.norm(b1, axis=1, keepdims=True)
    v = b0 - np.sum(b0 * b1n, axis=1, keepdims=True) * b1n
    w = b2 - np.sum(b2 * b1n, axis=1, keepdims=True) * b1n
    x = np.sum(v * w, axis=1)
    y = np.sum(np.cross(b1n, v) * w, axis=1)
    return np.degrees(np.arctan2(y, x))


def frozen_round(target: str, method: str) -> int | None:
    root = "ablation_5x11_af3_nofreeze" if (target, method) in NOFREEZE else "ablation_5x11_af3"
    c = json.loads(FREEZE.read_text())["cells"].get(f"{root}/{target}/{method}")
    return int(c.get("dump_step") or c["completed_round"]) if c else None


def readouts(target: str, method: str) -> dict:
    """Per-structure DFG distance and Tyr35 chi1 with weights and rounds, cached in ROWS."""
    from scripts.progress_report.render_paper_insets import Terminal

    f = ROWS / f"{target}__{method}.npz"
    if f.is_file():
        z = np.load(f)
        return {k: z[k] for k in z.files}
    root = "ablation_5x11_af3_nofreeze" if (target, method) in NOFREEZE else "ablation_5x11_af3"
    cell = _REPO / "outputs" / root / target / method
    if not (cell / "tps_terminal_ensemble.npz").is_file():
        return {}
    term = Terminal(cell)
    r_end = frozen_round(target, method) or int(term.round.max())
    if method == "iid":
        ti = np.flatnonzero(term.round <= r_end)
        lw = np.zeros(len(ti))
        est = "uniform"
    else:
        from scripts.progress_report.experiment_ensembles import join, load_cell

        d = load_cell(target, method, False, cell=cell)
        di, ti = join(d, term)
        ok = d["step"][di] <= r_end
        di, ti = di[ok], ti[ok]
        order = np.argsort(ti)
        di, ti = di[order], ti[order]
        lw = d["lw"][di]
        est = d["info"]["estimator"] + ("" if d["info"].get("frozen_all_kept", True) else " (bias moved after burn-in)")
    idx = term.atom_index()
    prot = next(c for (c, r, a) in idx if a == "CA")
    col = {k: idx[(prot, r - OFFSET, a)] for k, (r, a) in
           {"cz": (169, "CZ"), "ca53": (53, "CA"), "cd74": (74, "CD1"), "n": (35, "N"), "ca": (35, "CA"), "cb": (35, "CB"),
            "cg": (35, "CG")}.items()}
    cols = list(col.values())
    d_dfg, d_dfg2, chi1 = np.empty(len(ti)), np.empty(len(ti)), np.empty(len(ti))
    for a in range(0, len(ti), CHUNK):
        rows = ti[a:a + CHUNK]
        Y = np.asarray(term.coords(rows)[:, cols], dtype=float)
        k = {n: Y[:, i] for i, n in enumerate(col)}
        d_dfg[a:a + len(rows)] = np.linalg.norm(k["cz"] - k["ca53"], axis=1)
        d_dfg2[a:a + len(rows)] = np.linalg.norm(k["cz"] - k["cd74"], axis=1)
        chi1[a:a + len(rows)] = dihedral(k["n"], k["ca"], k["cb"], k["cg"])
    out = {"round": term.round[ti].astype(np.int64), "lw": np.asarray(lw, float), "d_dfg": d_dfg, "d_dfg_l74": d_dfg2, "chi1": chi1,
           "estimator": np.asarray(est), "r_end": np.asarray(r_end)}
    ROWS.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f, **out)
    return out


def states(r: dict) -> dict:
    """Boolean masks of the two state pairs."""
    c = r["chi1"]
    return {"dfg": (r["d_dfg"] < DFG_OUT_A, r["d_dfg"] >= DFG_OUT_A),
            "dfg_l74": (r["d_dfg_l74"] > DFG_OUT_L74_A, r["d_dfg_l74"] <= DFG_OUT_L74_A),
            "tyr35": ((c >= -120) & (c < 0), (c >= 0) & (c < 120))}


def delta(w: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    pa, pb = float(w[a].sum()), float(w[b].sum())
    return -math.log(pa / pb) if pa > 0 and pb > 0 else float("nan")


def boot(r: dict, rng: np.random.Generator) -> dict:
    """Point estimates and block-bootstrap replicates of Delta for each state pair."""
    w = np.exp(r["lw"] - r["lw"].max())
    edges = np.quantile(r["round"], np.linspace(0, 1, N_BLOCKS + 1))
    blk = np.clip(np.searchsorted(edges, r["round"], side="right") - 1, 0, N_BLOCKS - 1)
    S = states(r)
    res = {}
    for k, (a, b) in S.items():
        # per-block weight sums in A and B, so a bootstrap replicate is a resampling of blocks
        wa = np.bincount(blk, weights=w * a, minlength=N_BLOCKS)
        wb = np.bincount(blk, weights=w * b, minlength=N_BLOCKS)
        pick = rng.integers(0, N_BLOCKS, size=(N_BOOT, N_BLOCKS))
        with np.errstate(divide="ignore", invalid="ignore"):
            reps = -np.log(wa[pick].sum(1) / wb[pick].sum(1))
        kish_a = float(w[a].sum() ** 2 / (w[a] ** 2).sum()) if a.any() else 0.0
        res[k] = {"delta": delta(w, a, b), "reps": reps, "n_A": int(a.sum()), "ess_A": kish_a,
                  "p_A": float(w[a].sum() / w.sum())}
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--methods", nargs="*", default=list(METHODS))
    ap.add_argument("--targets", nargs="*", default=list(TARGETS))
    args = ap.parse_args()
    rng = np.random.default_rng(20261021)
    res: dict = {"definitions": {"dfg": f"A = DFG-out-like, d(Phe169 CZ, Lys53 CA) < {DFG_OUT_A} A; B = DFG-in",
                                 "dfg_l74": f"A = DFG-out, d(Phe169 CZ, Leu74 CD1) > {DFG_OUT_L74_A} A; B = DFG-in",
                                 "tyr35": "A = Tyr35 open (chi1 in [-120, 0) deg); B = closed (chi1 in [0, 120))"},
                 "conditions": COND, "cells": {}, "linkage": {}}
    B: dict = {}
    for t in args.targets:
        for m in args.methods:
            r = readouts(t, m)
            if not r:
                continue
            b = boot(r, rng)
            B[(t, m)] = b
            res["cells"].setdefault(t, {})[m] = {
                "estimator": str(r["estimator"]), "r_end": int(r["r_end"]), "n": int(len(r["lw"])),
                "ess": float(np.exp(r["lw"] - r["lw"].max()).sum() ** 2 / np.exp(2 * (r["lw"] - r["lw"].max())).sum()),
                **{k: {"delta": v["delta"], "range": [float(np.nanpercentile(v["reps"], 16)),
                                                      float(np.nanpercentile(v["reps"], 84))],
                       "n_A": v["n_A"], "ess_A": v["ess_A"], "p_A": v["p_A"]} for k, v in b.items()}}
            print(t, m, {k: (round(v["delta"], 2), v["n_A"], round(v["ess_A"], 1)) for k, v in b.items()}, flush=True)
    for (t, m), b in B.items():
        # against the protein alone sampled i.i.d. (the exact reference: no weights)
        if t == "p38_apo" or ("p38_apo", "iid") not in B:
            continue
        a0 = B[("p38_apo", "iid")]
        for k in b:
            reps = b[k]["reps"] - a0[k]["reps"]
            res["linkage"].setdefault(t, {}).setdefault(m, {})[k] = {
                "ddelta": b[k]["delta"] - a0[k]["delta"],
                "range": [float(np.nanpercentile(reps, 16)), float(np.nanpercentile(reps, 84))]}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "p38_linkage.json").write_text(json.dumps(res, indent=1))
    print("wrote", OUT / "p38_linkage.json")


if __name__ == "__main__":
    main()
