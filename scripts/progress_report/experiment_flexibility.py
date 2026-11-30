"""Part B1 readout: the model's flexibility and inter-state displacement against the experimental displacement.

From the accumulators of ``experiment_ensembles`` (one file per target and method): per-residue C-alpha RMSF of a label
(whole ensemble or a basin/region), and the displacement between the weighted mean structures of two labels, each
correlated (Pearson and Spearman) with the per-residue C-alpha displacement between the two crystal states superposed
on the same core. Uncertainty: a bootstrap over the blocks of rounds stored in the accumulators (multiplicities on
blocks, so the correlation between successive rounds is kept). Control: the same correlations against a
residue-shuffled crystal displacement.

    PYTHONPATH=src:. python -m scripts.progress_report.experiment_flexibility --target cryptic
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr

_REPO = Path(__file__).resolve().parents[2]
ENS = _REPO / "outputs/analysis/experiment_check/ensembles"
OUT = _REPO / "outputs/analysis/experiment_check/flexibility"
METHODS = ["iid", "opes_metad", "opes_explore", "composite_metad", "composite_explore"]
#: per target, the model's two labels whose mean displacement is set against the crystal pair (p38 + 4-FPP: the
#: ATP-site basin, lipid pocket empty as in 1A9U, to the lipid-pocket basin, occupied as in 3HVC)
PAIRS = {"cryptic": ("region_compact", "region_open"), "kinase": None, "p38_gg5": ("basin1", "basin2")}
N_BOOT = 400


def kabsch(P, Q):
    pc, qc = P.mean(0), Q.mean(0)
    U, _s, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, qc - R @ pc


def moments(S0, S1, S2, m):
    """Weighted mean positions (r,3) and RMSF (r,) from block sums with block multiplicities m."""
    s0 = (S0 * m).sum()
    s1 = (S1 * m[:, None, None]).sum(0)
    s2 = (S2 * m[:, None]).sum(0)
    mean = s1 / s0
    rmsf = np.sqrt(np.maximum(s2 / s0 - (mean ** 2).sum(-1), 0.0))
    return mean, rmsf, s0


def corr(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    return float(pearsonr(a[ok], b[ok])[0]), float(spearmanr(a[ok], b[ok])[0])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--target", required=True)
    a = ap.parse_args()
    rng = np.random.default_rng(20261020)
    res = {"target": a.target, "methods": {}}
    for m in METHODS:
        f = ENS / f"{a.target}__{m}.npz"
        if not f.is_file():
            continue
        z = np.load(f)
        labels = [str(x) for x in z["labels"]]
        states = [k[4:] for k in z.files if k.startswith("ref_")]
        s_a, s_b = states[0], states[1]
        ok = z[f"refmask_{s_a}"].astype(bool) & z[f"refmask_{s_b}"].astype(bool)
        xa, xb = z[f"ref_{s_a}"], z[f"ref_{s_b}"]
        # crystal displacement: superpose b on a over the target's rigid core (the frame the accumulators are in)
        from scripts.progress_report.experiment_ensembles import TARGETS, residues

        resn = np.asarray(z["resn"])
        for s, bad in TARGETS[a.target].get("bad_ref_residues", {}).items():
            if s in (s_a, s_b):
                ok &= ~np.isin(resn, bad)
        # a row at the origin is a missing atom (the cached 2SRC holds c-Src 82-83 there while masked as resolved)
        ok &= np.any(xa != 0, axis=1) & np.any(xb != 0, axis=1)
        core = ok & np.isin(resn, residues(TARGETS[a.target]["core"]))
        R, t = kabsch(xb[core], xa[core])
        disp = np.full(len(xa), np.nan)
        disp[ok] = np.linalg.norm(xb[ok] @ R.T + t - xa[ok], axis=1)
        # lever-arm baseline: distance from the core centroid, which alone makes far residues move more in this frame
        lever = np.full(len(xa), np.nan)
        lever[ok] = np.linalg.norm(xa[ok] - xa[core].mean(0), axis=1)
        moving = ok & np.isin(resn, residues(TARGETS[a.target]["measure"]))
        S0, S1, S2 = z["S0"], z["S1"], z["S2"]
        nb = S0.shape[1]
        out = {"states": [s_a, s_b], "n_res": int(ok.sum()), "n_res_measured": int(moving.sum()), "labels": {}}
        li = labels.index("all")
        mean, rmsf, s0 = moments(S0[li], S1[li], S2[li], np.ones(nb))
        r_p, r_s = corr(rmsf, disp)
        shuf = disp.copy()
        shuf[ok] = rng.permutation(disp[ok])
        c_p, c_s = corr(rmsf, shuf)
        l_p, l_s = corr(lever, disp)
        mv_p, mv_s = corr(np.where(moving, rmsf, np.nan), disp)
        lm_p, lm_s = corr(np.where(moving, lever, np.nan), disp)
        boot = []
        for _ in range(N_BOOT):
            mult = np.bincount(rng.integers(0, nb, nb), minlength=nb).astype(float)
            if (S0[li] * mult).sum() <= 0:
                continue
            boot.append(corr(moments(S0[li], S1[li], S2[li], mult)[1], disp)[1])
        out["rmsf_vs_crystal_displacement"] = {"pearson": r_p, "spearman": r_s,
                                               "spearman_q2.5_97.5": [float(np.percentile(boot, 2.5)),
                                                                      float(np.percentile(boot, 97.5))],
                                               "control_shuffled": {"pearson": c_p, "spearman": c_s},
                                               "control_lever_arm": {"pearson": l_p, "spearman": l_s},
                                               "measured_region": {"pearson": mv_p, "spearman": mv_s,
                                                                   "lever_arm": {"pearson": lm_p, "spearman": lm_s}}}
        pair = PAIRS.get(a.target)
        if pair and pair[0] in labels and pair[1] in labels:
            ia, ib = labels.index(pair[0]), labels.index(pair[1])
            if S0[ia].sum() > 0 and S0[ib].sum() > 0:
                ma = moments(S0[ia], S1[ia], S2[ia], np.ones(nb))[0]
                mb = moments(S0[ib], S1[ib], S2[ib], np.ones(nb))[0]
                d_model = np.linalg.norm(mb - ma, axis=1)
                p_, s_ = corr(d_model, disp)
                dm_p, dm_s = corr(np.where(moving, d_model, np.nan), disp)
                bootd = []
                for _ in range(N_BOOT):
                    mult = np.bincount(rng.integers(0, nb, nb), minlength=nb).astype(float)
                    if (S0[ia] * mult).sum() <= 0 or (S0[ib] * mult).sum() <= 0:
                        continue
                    da = moments(S0[ia], S1[ia], S2[ia], mult)[0]
                    db = moments(S0[ib], S1[ib], S2[ib], mult)[0]
                    bootd.append(corr(np.linalg.norm(db - da, axis=1), disp)[1])
                out["state_displacement_vs_crystal"] = {
                    "from": pair[0], "to": pair[1], "pearson": p_, "spearman": s_,
                    "spearman_q2.5_97.5": [float(np.percentile(bootd, 2.5)), float(np.percentile(bootd, 97.5))]
                    if bootd else None,
                    "n_boot_valid": len(bootd),
                    "measured_region": {"pearson": dm_p, "spearman": dm_s},
                    "model_max_A": float(np.nanmax(d_model)), "crystal_max_A": float(np.nanmax(disp))}
        res["methods"][m] = out
        print(m, json.dumps(out, default=float)[:700])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{a.target}.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
