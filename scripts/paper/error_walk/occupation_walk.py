"""Error of -ln p as an occupation-time fluctuation of the walkers (10 Nov 2026).

For a stationary reversible walk with distribution pi over bins, the occupation fraction of bin b after N rounds has
relative variance v_b / N with   v_b = 2 E_pi[tau_b] + 1 - 1/pi_b   (tau_b: first-passage time to b from a stationary
start; Aldous & Fill, Reversible Markov Chains, Lemma 2.11 with the fundamental matrix), equivalently
v_b = Var(T_b) / <T_b> with T_b the return time. Independent draws: tau_b geometric, v_b = 1/p_b - 1.

This script measures both sides on the real walkers (samples/<target>__<method>.csv of kinetic_20261109: one row per
walker per round, row order = walker) on blocks of BxB fine bins of the paper's 120 x 120 grid, over the rounds after
T0, and averages v_b over the paper's exploitation domain.

    PYTHONPATH=. nice pixi run python scripts/paper/error_walk/occupation_walk.py
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scripts.progress_report import frontier_absolute as fa

HERE = Path(__file__).resolve().parents[3] / "outputs/analysis/scaling_laws/error_walk_20261110"  # outputs
SAMPLES = HERE.parent / "kinetic_20261109" / "samples"
SEL = json.loads(Path("outputs/analysis/basin_structures/selection.json").read_text())
NF = fa.NF


def domain_mask(t, m):
    """The paper's exploitation domain of cell (t, m) on the fine grid (score_target)."""
    G = fa.load_gathered(t); C = G["cells"]
    be = {k: c["bin_ess"] for k, c in C.items()}
    pooled = fa.pool({k: c["raw"] for k, c in C.items()}, be)
    with np.errstate(divide="ignore"):
        F = -np.log(pooled / pooled.max())
    support = (pooled > 0) & (F <= fa.THRESHOLD)
    core = support.copy()
    for k in C:
        core &= be[k] >= fa.MIN_CELL
    others = [k for k in C if k != m]
    ref = fa.pool({k: C[k]["final"] for k in others}, {k: fa.smooth(be[k].reshape(NF, NF), norm=False).ravel() for k in others})
    n_ref = sum(be[k] for k in others)
    resolved = support & (ref > 0) & (n_ref >= fa.MIN_REF)
    return core & resolved, support, F, C[m]


def load(t, m):
    T = SEL[t]
    df = pd.read_csv(SAMPLES / f"{t}__{m}.csv", usecols=["mc_step", "explore_bias_kbt", T["cv_x"], T["cv_y"]])
    R = int(df.mc_step.max()); W = len(df) // R
    assert len(df) == R * W and (df.mc_step.values.reshape(R, W) == np.arange(1, R + 1)[:, None]).all()
    x = df[T["cv_x"]].values.reshape(R, W); y = df[T["cv_y"]].values.reshape(R, W)
    fx = np.floor((x - T["x"][0]) / (T["x"][1] - T["x"][0]) * NF).astype(int)
    fy = np.floor((y - T["y"][0]) / (T["y"][1] - T["y"][0]) * NF).astype(int)
    inside = (fx >= 0) & (fx < NF) & (fy >= 0) & (fy < NF) & np.isfinite(x) & np.isfinite(y)
    return fx, fy, inside, df.explore_bias_kbt.values.reshape(R, W)


def first_passage_stationary(vis):
    """E_pi[tau] of one bin from a boolean visit matrix (rounds x walkers): mean over start rounds and walkers of the
    wait to the next visit (0 on a visit). Starts after a walker's last visit are closed periodically; a walker that
    never visits counts a full window for each start (a lower bound). Returns (estimate, share of censored starts)."""
    R, W = vis.shape
    tot = 0.0; cens = 0
    for w in range(W):
        idx = np.flatnonzero(vis[:, w])
        if idx.size == 0:
            tot += R * R; cens += R; continue  # every start waits at least R - s; periodic closure is undefined: use R
        gaps = np.diff(np.r_[idx, idx[0] + R])  # periodic closure of the last gap
        tot += float((gaps * (gaps - 1) / 2).sum())
        cens += int(R - 1 - idx[-1])
    return tot / (R * W), cens / (R * W)


def analyse(t, m, B=5, t0=None, blocks=(250, 1000)):
    fx, fy, inside, bias = load(t, m)
    R, W = fx.shape
    dom, support, F, cell = domain_mask(t, m)
    nb = NF // B
    cb = np.where(inside, (fx // B) * nb + (fy // B), -1)
    domc = dom.reshape(nb, B, nb, B).transpose(0, 2, 1, 3).reshape(nb * nb, B * B).mean(1) >= 0.5
    t0 = R // 3 if t0 is None else t0
    c = cb[t0:]; Rw = c.shape[0]
    res = {"target": t, "method": m, "rounds": R, "walkers": W, "t0": t0, "B": B, "n_domain_fine": int(dom.sum()),
           "n_domain_blocks": int(domc.sum()), "r_end": int(cell["r_end"])}
    acc = float((cb[t0 + 1:] != cb[t0:-1]).mean())
    res["move_share"] = acc
    rows = []
    for b in np.flatnonzero(domc):
        vis = c == b
        pi = vis.mean()
        if pi <= 0:
            continue
        per_w = vis.mean(0)
        v_var = Rw * per_w.var(ddof=1) / pi ** 2  # walker-to-walker variance of the occupation fraction, per sample
        vb = {}
        for L in blocks:  # batch means within walkers
            nblk = Rw // L
            bm = vis[: nblk * L].reshape(nblk, L, W).mean(1)
            vb[L] = L * bm.var(ddof=1) / pi ** 2
        tau, cens = first_passage_stationary(vis)
        rows.append({"b": int(b), "pi": float(pi), "v_walkers": float(v_var), **{f"v_batch{L}": float(vb[L]) for L in blocks},
                     "E_tau": tau, "v_fp": 2 * tau + 1 - 1 / pi, "censored": cens, "visiting": float((per_w > 0).mean()),
                     "inv_pi": float(1 / pi)})
    D = pd.DataFrame(rows)
    res["blocks_scored"] = len(D)
    for k in ("v_walkers", "v_fp", "inv_pi", "E_tau", "censored", "visiting") + tuple(f"v_batch{L}" for L in blocks):
        res[f"mean_{k}"] = float(D[k].mean()); res[f"median_{k}"] = float(D[k].median())
    res["ratio_fp_over_walkers_median"] = float((D.v_fp / D.v_walkers).median())
    res["g_median"] = float((D.v_walkers * D.pi).median())  # variance inflation over independent draws from pi
    return res, D


if __name__ == "__main__":
    cells = [("1a9u", "iid"), ("1a9u", "opes_metad"), ("1a9u", "opes_explore"), ("cryptic", "iid"), ("cryptic", "opes_metad"),
             ("cryptic", "opes_explore"), ("mek1", "iid"), ("mek1", "opes_metad")]
    if len(sys.argv) > 1:
        cells = [tuple(a.split(":")) for a in sys.argv[1:]]
    out = {}
    for t, m in cells:
        r, D = analyse(t, m)
        out[f"{t}:{m}"] = r
        D.to_csv(HERE / f"blocks_{t}__{m}.csv", index=False)
        print(json.dumps(r), flush=True)
    (HERE / "occupation_walk.json").write_text(json.dumps(out, indent=1))
