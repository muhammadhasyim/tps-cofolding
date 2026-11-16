#!/usr/bin/env python
"""Does the mobility of Src inside its single basin point along the activation change? (15 Nov 2026)

The case figure sets the size of each residue's fluctuation (RMSF) against the size of its displacement between the
inactive 2SRC and the active-like 1Y57 crystal. Size alone does not say whether the fluctuation goes TOWARDS the active
structure. Here, for the stored independent structures (replica 0 of ``outputs/ablation_5x11_af3/kinase/iid``), every
structure is superposed on the kinase core (the frame of ``experiment_ensembles``) and the moving part (alphaC and the
activation segment, the "measure" residues, C-alpha) is compared with the crystal change D = x(1Y57) - x(2SRC):

    progress     c = (x - x_2SRC).D / |D|^2      0 at 2SRC, 1 at 1Y57
    share        variance of the fluctuation along D / total variance   (isotropic: 1 / number of coordinates)
    overlap      |cosine| between each principal component of the fluctuation and D

    PYTHONPATH=src:. .pixi/envs/default/bin/python -m scripts.progress_report.experiment_src_direction
Writes outputs/analysis/experiment_check/src_direction/src_direction.json.
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
CELL = REPO / "outputs/ablation_5x11_af3/kinase/iid"
OUT = REPO / "outputs/analysis/experiment_check/src_direction"


def kabsch(P: np.ndarray, Q: np.ndarray):
    """Rotation and translation that carry P onto Q (rows are atoms)."""
    pc, qc = P.mean(0), Q.mean(0)
    U, _s, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, qc - R @ pc


def main() -> None:
    from scripts.paper.string_drag.systems import read_cif
    from scripts.progress_report.experiment_ensembles import TARGETS, residues

    cfg = TARGETS["kinase"]
    z = np.load(REPO / "outputs/analysis/experiment_check/ensembles/kinase__iid.npz")
    resn = np.asarray(z["resn"])
    ok = z["refmask_2SRC"].astype(bool) & z["refmask_1Y57"].astype(bool) & ~np.isin(resn, cfg["bad_ref_residues"]["2SRC"])
    core = ok & np.isin(resn, residues(cfg["core"]))
    xa, xb = z["ref_2SRC"].astype(float), z["ref_1Y57"].astype(float)
    R, t = kabsch(xb[core], xa[core])
    xb = xb @ R.T + t  # 1Y57 in the frame of 2SRC's core

    files = sorted(glob.glob(str(CELL / "checkpoints/step_*/structures/all_walkers.npz")))
    X = np.concatenate([np.load(f)["coords"][np.load(f)["replica_idx"] == 0] for f in files]).astype(float)
    atoms, _ = read_cif(sorted(glob.glob(str(CELL / "checkpoints/step_*/structures/r000_w*.cif")))[0])
    ca = np.array([i for i, a in enumerate(atoms) if a[2] == "CA"])
    by_res = {int(atoms[i][0]): i for i in ca}
    C = X[:, [by_res[int(r)] for r in resn]]  # (structures, residues, 3), in the order of the references
    for k in range(len(C)):
        Rk, tk = kabsch(C[k][core], xa[core])
        C[k] = C[k] @ Rk.T + tk

    parts = {"alphaC and activation segment": cfg["measure"], "alphaC (model 221-240)": [cfg["measure"][0]],
             "activation segment (model 321-353)": [cfg["measure"][1]]}
    out = {"n_structures": int(len(C)), "frame": "kinase core of 2SRC", "c_src_numbering": "model + 81", "parts": {}}
    rng = np.random.default_rng(0)
    for name, spans in parts.items():
        m = ok & np.isin(resn, residues(spans))
        D = (xb[m] - xa[m]).ravel()
        n = D.size
        d_hat = D / np.linalg.norm(D)
        delta = (C[:, m] - xa[m]).reshape(len(C), -1)
        c = delta @ D / (D @ D)
        F = delta - delta.mean(0)
        var = F.var(0).sum()
        along = float((F @ d_hat).var())
        _u, s, Vt = np.linalg.svd(F, full_matrices=False)
        lam = s ** 2 / len(C)
        ov = np.abs(Vt @ d_hat)
        rand = np.array([float((F @ (v / np.linalg.norm(v))).var()) for v in rng.normal(size=(2000, n))])
        rmsd_a = np.sqrt((delta.reshape(len(C), -1, 3) ** 2).sum(-1).mean(-1))
        rmsd_b = np.sqrt(((C[:, m] - xb[m]) ** 2).sum(-1).mean(-1))
        out["parts"][name] = {
            "residues": int(m.sum()), "crystal_rmsd_A": float(np.sqrt((D.reshape(-1, 3) ** 2).sum(-1).mean())),
            "progress_mean": float(c.mean()), "progress_sd": float(c.std()),
            "progress_percentiles_1_50_99_max": [float(v) for v in (*np.percentile(c, [1, 50, 99]), c.max())],
            "rmsd_to_2SRC_median_A": float(np.median(rmsd_a)), "rmsd_to_1Y57_median_A": float(np.median(rmsd_b)),
            "share_of_variance_along_D": along / var, "isotropic_share": 1.0 / n,
            "share_random_direction_median_99pct": [float(np.median(rand) / var), float(np.percentile(rand, 99) / var)],
            "sd_along_D_A_per_residue": float(np.sqrt(along / m.sum())),
            "pc_share": [float(v) for v in (lam / lam.sum())[:5]], "pc_overlap_with_D": [float(v) for v in ov[:5]],
            "cumulative_overlap_first_5_pcs": float(np.sqrt((ov[:5] ** 2).sum())),
            "best_pc": int(ov.argmax()) + 1, "best_pc_overlap": float(ov.max()),
            "correlation_progress_vs_rmsd_to_1Y57": float(np.corrcoef(c, rmsd_b)[0, 1]),
        }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "src_direction.json").write_text(json.dumps(out, indent=1))
    for name, r in out["parts"].items():
        print(f"== {name}: {r['residues']} residues, crystals {r['crystal_rmsd_A']:.1f} A apart")
        print(f"   progress towards 1Y57: mean {r['progress_mean']:+.3f} (sd {r['progress_sd']:.3f}); 1%/50%/99%/max "
              + "/".join(f"{v:+.3f}" for v in r["progress_percentiles_1_50_99_max"]))
        print(f"   RMSD to 2SRC {r['rmsd_to_2SRC_median_A']:.2f} A, to 1Y57 {r['rmsd_to_1Y57_median_A']:.2f} A (medians)")
        print(f"   share of the fluctuation along D: {100 * r['share_of_variance_along_D']:.1f}% (isotropic {100 * r['isotropic_share']:.1f}%, "
              f"random direction median {100 * r['share_random_direction_median_99pct'][0]:.1f}%, 99th pct {100 * r['share_random_direction_median_99pct'][1]:.1f}%)")
        print("   principal components: share " + " ".join(f"{100 * v:.0f}%" for v in r["pc_share"]) + "; overlap with D "
              + " ".join(f"{v:.2f}" for v in r["pc_overlap_with_D"]) + f"; first five together {r['cumulative_overlap_first_5_pcs']:.2f}")


if __name__ == "__main__":
    main()
