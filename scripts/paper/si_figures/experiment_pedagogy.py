#!/usr/bin/env python
"""Teaching figure of the SI section "Comparison with Experiment and Training Data" (29 Nov 2026).

One figure, 6.5 in wide, in the family of ``diagnostics_pedagogy.py`` (render and compose helpers of
``cv_definitions.py``, the Page of ``sampling_pedagogy.py``), on the structures and data of the paper:

  fig_si_experiment.pdf   A  RMSF of a C-alpha atom in the frame of a rigid core (Src; Eqs. si:exp-rmsf, si:exp-rmsf-moments)
                          B  share of the fluctuation along the crystal change (Src; Eqs. si:exp-src-direction, si:exp-random-direction)
                          C  anisotropic network model of 2SRC (Eq. si:exp-anm)
                          D  distance of a state to the training set (EF-Tu; Eq. si:exp-training-distance)

Every quantity is computed with the functions and inputs behind the numbers of ``anc/star_experiment.tex``:

* A: the accumulators ``experiment_check/ensembles/kinase__iid.npz`` (409,173 independent structures, twenty blocks of
  rounds) read with ``experiment_flexibility.moments / corr / kabsch`` and the sets of ``experiment_ensembles.TARGETS``;
* B: the 1,243 stored independent structures of ``outputs/ablation_5x11_af3/kinase/iid`` and the steps of
  ``experiment_src_direction.main`` (lines 43-81; the function writes its output file, so its steps are repeated here);
* C: the network of ``outputs/analysis/prx_prep_20261127/calcs/consistency/c7_src/c7_src.py`` (the calculation of
  28 Nov 2026 behind the network numbers of the section; a script without importable functions, so ``anm_cov`` and
  ``null_from_cov`` are repeated here with the same random stream and checked against its stored output);
* D: the chains, the mapping and the coverage rule of ``experiment_training_states`` (``read_ca``, ``mapping``,
  ``kabsch``, ``MIN_COVER``, ``CUTOFF``) and the loop of its ``per_sample``.

Two inputs are not what the stored outputs were made from, and ``numbers.json`` says so:

* the terminal ensemble of the matrix cell ``ablation_5x11_af3/cryptic/iid`` is in cold storage (24.7 GB), and the
  archived file is damaged by the export race of ``scripts/repair_terminal_ensemble.py`` (rows 126,917 to 601,689,
  rounds 969 to 4,594). The figure of the paper was drawn from a copy restored to a folder of its own and repaired
  there from the archived ``state.pt``::

      SI_EFTU_MATRIX_ENSEMBLE=<folder with the repaired npz and a link to the cell's checkpoints> SI_EFTU_MAX_ROUND=3811

  which takes the rounds of the stored analysis and reproduces its medians exactly. Without these variables panel D
  falls back to the nucleotide-free cell of the EF-Tu study (``eftu_switch_af3/eftu_apo/iid``, same protein, 277,589
  structures on disk) with the regions of the matrix map. The stored medians of the matrix cell and the 1,572
  structures of its checkpoint dumps are compared in ``numbers.json``;
* the cached 2SRC reference (``cache/bm_targets/pilot/kinase_dfg_in_native_x1.npz``) holds c-Src 82, 83 and
  phosphotyrosine 527 at the origin although it marks them as resolved. The profile of panel A leaves these rows out
  (as ``experiment_figure.profile`` does); the rank correlations are given for both masks.

Where the code behind the section does something other than its text says (found while reproducing its numbers; the
values are in ``numbers.json``):

* A: the moments run over the whole ensemble (label ``all``), the text says over one basin; the baseline is the rank
  correlation of the lever arm with the crystal displacement (0.85, 0.56 over the element), the text reads as that of
  the RMSF with the lever arm (0.89, 0.71); the bootstrap over blocks gives an interval of the rank correlation, no
  interval of an RMSF is computed;
* C: the "softest mode of the network" is the first principal component of the fluctuation of the network over the 53
  atoms in the frame of the core (cosine 0.92 with that of the model). The softest normal mode of the Hessian gives 0.88,
  and 0.40 with the crystal change. The network holds c-Src 267-520, one core residue fewer than the model's frame, and
  its shares come from 6,000 sampled structures (2.46%; 2.42% without sampling);
* D: 181 chains are read, 161 hold 70% of the core and of domain I; at most three chains per entity and 400 structures
  per state enter; the figures of the main text draw a band at 3 A, the text classifies at 2 A and 4 A.

The text of the figure is set by LaTeX (``source /scratch/mh7373/texlive/env.sh`` first). ``diagnostics_pedagogy.py``
and ``cv_definitions.py`` set theirs with matplotlib's own math in CMU Serif (``sampling_pedagogy.setup``); the sizes
and the page are the same.

    source /scratch/mh7373/texlive/env.sh
    PYTHONPATH=src:. .pixi/envs/default/bin/python -P -m scripts.paper.si_figures.experiment_pedagogy [--stage compute render compose] [--only SCENE ...] [--out DIR]

Outputs (default ``outputs/analysis/si_pedagogy_20261129/experiment``): ``fig_si_experiment.pdf`` with a PNG preview,
``numbers.json``, ``data.pkl`` (what the scenes and the page draw), ``structures/`` and ``renders/``. A training chain
that is on disk only as C-alpha atoms is fetched once from RCSB by its PDB ID into ``refs/`` for its ribbon (4PC7).
"""
from __future__ import annotations

import argparse
import os
import glob
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.paper.si_figures import cv_definitions as CV  # noqa: E402  (render and compose helpers; not edited)
from scripts.paper.si_figures import sampling_pedagogy as SP  # noqa: E402  (Page, sizes, style)

OUT = REPO / "outputs/analysis/si_pedagogy_20261129/experiment"
CHECK = REPO / "outputs/analysis/experiment_check"
C7 = REPO / "outputs/analysis/prx_prep_20261127/calcs/consistency/c7_src"  # the calculation behind the network numbers
XTAL = REPO / "outputs/analysis/landscape_states/structures/experimental"  # deposited 2SRC and 1Y57
EFTU_MATRIX = REPO / "outputs/ablation_5x11_af3/cryptic/iid"  # the cell of the stored training distances
#: folder that holds a restored ``tps_terminal_ensemble.npz`` of that cell with a link to its ``checkpoints`` (the
#: ensemble is in cold storage); ``SI_EFTU_MAX_ROUND`` keeps the rounds of the stored analysis only
EFTU_MATRIX_ENSEMBLE = Path(os.environ.get("SI_EFTU_MATRIX_ENSEMBLE", EFTU_MATRIX))
EFTU_MAX_ROUND = int(os.environ["SI_EFTU_MAX_ROUND"]) if os.environ.get("SI_EFTU_MAX_ROUND") else None
EFTU_STUDY = REPO / "outputs/eftu_switch_af3/eftu_apo/iid"  # nucleotide-free cell of the EF-Tu study (on disk)
TRAIN_CA2 = REPO / "outputs/analysis/eftu_complexes_20261030/training_ca"  # chains fetched again after the cold-storage move
FULL_CIF = (REPO / "cache/eftu_states", REPO / "cache/rcsb")  # deposited entries with all atoms
FS, LW, W = SP.FS, {**CV.LW}, SP.W
INK, GREY = SP.INK, SP.GREY
GOLD, SLATE = CV.GOLD, CV.SLATE
SAGE_D, GOLD_D, SLATE_D = CV.SAGE_D, CV.GOLD_D, CV.SLATE_D
LEAD = CV.LEAD
DPI = CV.DPI

# ---- the definitions of the section
SRC_OFFSET = CV.SRC_OFFSET  # c-Src number minus the residue number of the sampled construct
KINASE = (267, 520)  # c-Src numbers of the kinase domain that the network holds (c7_src.py)
R_C, R_C_ALT = 15.0, 12.0  # A, cutoff of the network and the second cutoff of the section
N_NET = 6000  # Gaussian structures drawn from the network (c7_src.py)
N_RANDOM = 2000  # random directions (experiment_src_direction.py)
N_DRAWN = 12  # stored structures drawn in panel A
THRESHOLDS = (2.0, 4.0)  # A: memorized below the first, new above the second
N_PER_STATE = 400  # structures per state of panel D (default of experiment_training_states --n-per-state)
SEED_STATES = 20261020  # experiment_training_states.per_sample
PROJ_BINS = np.linspace(-2.4, 2.4, 49)  # A, bins of the projections of panel B


# ---------------------------------------------------------------------------------------------------------------------
# Src: fluctuations in the frame of the kinase core


def spearman(a, b, m):
    from scipy.stats import spearmanr

    m = m & np.isfinite(a) & np.isfinite(b)
    return float(spearmanr(a[m], b[m])[0])


def calc_src():
    """Accumulators, crystal displacement, lever arm and rank correlations (experiment_flexibility.main), then the stored
    structures in the frame of the 2SRC core (experiment_src_direction.main)."""
    from scripts.paper.string_drag.systems import read_cif
    from scripts.progress_report import experiment_ensembles as EE
    from scripts.progress_report import experiment_flexibility as EF
    from scripts.progress_report import experiment_src_direction as SD

    cfg = EE.TARGETS["kinase"]
    z = np.load(EF.ENS / "kinase__iid.npz")
    labels = [str(x) for x in z["labels"]]
    resn = np.asarray(z["resn"])
    xa, xb0 = z["ref_2SRC"].astype(float), z["ref_1Y57"].astype(float)
    # the mask of experiment_flexibility (lines 68-76) and of experiment_src_direction (line 46)
    ok_code = z["refmask_2SRC"].astype(bool) & z["refmask_1Y57"].astype(bool) & ~np.isin(resn, cfg["bad_ref_residues"]["2SRC"])
    at_origin = np.all(xa == 0, axis=1) | np.all(xb0 == 0, axis=1)  # a row at the origin is a missing atom
    ok = ok_code & ~at_origin  # the mask of experiment_figure.profile (line 54)
    core = ok_code & np.isin(resn, EE.residues(cfg["core"]))
    meas = ok_code & np.isin(resn, EE.residues(cfg["measure"]))
    R, t = EF.kabsch(xb0[core], xa[core])
    xb = xb0 @ R.T + t  # 1Y57 in the frame of the core of 2SRC
    disp = np.full(len(xa), np.nan)
    disp[ok_code] = np.linalg.norm(xb[ok_code] - xa[ok_code], axis=1)
    centroid = xa[core].mean(0)
    lever = np.full(len(xa), np.nan)
    lever[ok_code] = np.linalg.norm(xa[ok_code] - centroid, axis=1)
    nb = z["S0"].shape[1]
    li = labels.index("all")
    mean, rmsf, s0 = EF.moments(z["S0"][li], z["S1"][li], z["S2"][li], np.ones(nb))
    # Eq. si:exp-rmsf-moments is what ``moments`` evaluates; the direct form of Eq. si:exp-rmsf follows from the same sums
    s1, s2 = z["S1"][li].sum(0), z["S2"][li].sum(0)
    direct = np.sqrt(np.maximum((s2 - 2 * (s1 * mean).sum(-1) + s0 * (mean ** 2).sum(-1)) / s0, 0.0))
    rho = {}
    for key, m in (("code_mask", ok_code), ("without_rows_at_origin", ok)):
        rho[key] = {"n_residues": int(m.sum()), "rmsf_vs_displacement": spearman(rmsf, disp, m), "lever_vs_displacement": spearman(lever, disp, m),
                    "rmsf_vs_lever": spearman(rmsf, lever, m), "element": {"n_residues": int((m & meas).sum()),
                                                                           "rmsf_vs_displacement": spearman(rmsf, disp, m & meas),
                                                                           "lever_vs_displacement": spearman(lever, disp, m & meas),
                                                                           "rmsf_vs_lever": spearman(rmsf, lever, m & meas)}}
    ib = labels.index("basin1")
    rmsf_b = EF.moments(z["S0"][ib], z["S1"][ib], z["S2"][ib], np.ones(nb))[1]
    rho["basin1_instead_of_all"] = {"n_structures": float(z["S0"][ib].sum()), "rmsf_vs_displacement": spearman(rmsf_b, disp, ok_code),
                                    "element_rmsf_vs_displacement": spearman(rmsf_b, disp, ok_code & meas)}
    # the deposited entries against the cached references (the trap of the 2SRC cache)
    dep = {}
    for pdb, ref in (("2SRC", xa), ("1Y57", xb0)):
        import gemmi

        st = gemmi.read_structure(str(XTAL / f"{pdb}.cif"))
        real = {r.seqid.num - SRC_OFFSET: np.array(r.find_atom("CA", "*").pos.tolist()) for r in st[0]["A"] if r.find_atom("CA", "*") is not None}
        both = [i for i, r in enumerate(resn) if int(r) in real]
        d = np.array([np.linalg.norm(ref[i] - real[int(resn[i])]) for i in both])
        dep[pdb] = {"n_ca_in_entry": len(real), "rows_at_origin_model_numbers": resn[np.all(ref == 0, axis=1)].tolist(),
                    "marked_resolved_but_absent_from_entry": [int(r) for r in resn if int(r) not in real],
                    "rows_that_differ_by_more_than_1e-3_A": [(int(resn[i]), float(v)) for i, v in zip(both, d) if v > 1e-3],
                    "max_difference_elsewhere_A": float(d[d <= 1e-3].max())}

    # the stored independent structures, superposed on the core of 2SRC
    files = sorted(glob.glob(str(SD.CELL / "checkpoints/step_*/structures/all_walkers.npz")))
    X, src = [], []
    for f in files:
        zz = np.load(f)
        keep = zz["replica_idx"] == 0
        X.append(zz["coords"][keep])
        src += [(Path(f).parent, int(w)) for w in zz["walker_idx"][keep]]
    X = np.concatenate(X).astype(float)
    atoms, _ = read_cif(sorted(glob.glob(str(SD.CELL / "checkpoints/step_*/structures/r000_w*.cif")))[0])
    by_res = {int(a[0]): i for i, a in enumerate(atoms) if a[2] == "CA"}
    Cx = X[:, [by_res[int(r)] for r in resn]]
    moves = []
    for k in range(len(Cx)):
        Rk, tk = SD.kabsch(Cx[k][core], xa[core])
        Cx[k] = Cx[k] @ Rk.T + tk
        moves.append((Rk, tk))
    return {"resn": resn, "xa": xa, "xb": xb, "xb_move": (R, t), "ok_code": ok_code, "ok": ok, "core": core, "meas": meas, "disp": disp,
            "lever": lever, "centroid": centroid, "mean": mean, "rmsf": rmsf, "rmsf_direct_form": direct, "n_samples": float(s0), "n_blocks": int(nb),
            "rho": rho, "deposited": dep, "C": Cx, "moves": moves, "sources": src, "cfg": cfg,
            "core_fit_crystals_A": float(np.sqrt(((xb[core] - xa[core]) ** 2).sum(1).mean()))}


def calc_direction(S):
    """Share of the variance along the crystal change, random directions and principal components
    (experiment_src_direction.main, lines 62-94), for the 53 atoms and for each of the two elements."""
    from scripts.progress_report import experiment_ensembles as EE

    cfg, resn, ok, xa, xb, Cx = S["cfg"], S["resn"], S["ok_code"], S["xa"], S["xb"], S["C"]
    parts = {"element": cfg["measure"], "alphaC": [cfg["measure"][0]], "activation_segment": [cfg["measure"][1]]}
    rng = np.random.default_rng(0)
    out = {}
    for name, spans in parts.items():
        m = ok & np.isin(resn, EE.residues(spans))
        D = (xb[m] - xa[m]).ravel()
        n = D.size
        d_hat = D / np.linalg.norm(D)
        delta = (Cx[:, m] - xa[m]).reshape(len(Cx), -1)
        F = delta - delta.mean(0)
        var = F.var(0).sum()
        along = float((F @ d_hat).var())
        _u, s, Vt = np.linalg.svd(F, full_matrices=False)
        lam = s ** 2 / len(Cx)
        U = rng.normal(size=(N_RANDOM, n))
        U /= np.linalg.norm(U, axis=1, keepdims=True)
        proj_rand = F @ U.T  # (structures, directions)
        rand = proj_rand.var(0)
        out[name] = {"mask": m, "D": D, "d_hat": d_hat, "m": n, "n_atoms": int(m.sum()), "norm_D_A": float(np.linalg.norm(D)),
                     "crystal_rmsd_A": float(np.sqrt((D.reshape(-1, 3) ** 2).sum(-1).mean())), "F": F, "mean_delta": delta.mean(0),
                     "total_variance_A2": float(var), "variance_along_D_A2": along, "f_D": along / var, "one_over_m": 1.0 / n,
                     "proj_D": F @ d_hat, "proj_random_density": np.histogram(proj_rand.ravel(), PROJ_BINS, density=True)[0],
                     "sd_random_A": float(np.sqrt(rand.mean())), "share_random": rand / var,
                     "share_random_mean": float(rand.mean() / var), "share_random_median": float(np.median(rand) / var),
                     "share_random_q99": float(np.percentile(rand, 99) / var), "pc": Vt, "pc_share": lam / lam.sum(),
                     "pc_overlap_with_D": np.abs(Vt @ d_hat), "progress_mean": float((delta @ D / (D @ D)).mean()),
                     "rmsd_to_2SRC_median_A": float(np.median(np.sqrt((delta.reshape(len(Cx), -1, 3) ** 2).sum(-1).mean(-1)))),
                     "rmsd_to_1Y57_median_A": float(np.median(np.sqrt(((Cx[:, m] - xb[m]) ** 2).sum(-1).mean(-1))))}
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Src: the anisotropic network model of 2SRC (c7_src.py)


def anm_hessian(xyz, cutoff, gamma=1.0):
    """Hessian of U_net = (k/2) sum (r_ab - r0_ab)^2 at the crystal: the block of a pair closer than the cutoff is
    -k d d^T / r^2, and a diagonal block is minus the sum of its row (``anm_cov`` of c7_src.py, vectorised)."""
    N = len(xyz)
    d = xyz[None] - xyz[:, None]
    r2 = (d ** 2).sum(-1)
    con = (r2 < cutoff ** 2) & ~np.eye(N, dtype=bool)
    blk = np.where(con[..., None, None], -gamma * d[..., :, None] * d[..., None, :] / np.where(r2 > 0, r2, 1.0)[..., None, None], 0.0)
    H = blk.transpose(0, 2, 1, 3).reshape(3 * N, 3 * N).copy()
    diag = -blk.sum(1)
    for i in range(N):
        H[3 * i:3 * i + 3, 3 * i:3 * i + 3] = diag[i]
    return H, con


def anm_cov(xyz, cutoff):
    """Pseudo-inverse of the Hessian over the modes with an eigenvalue above 1e-6 of the largest (the six rigid motions
    are left out). Returns the covariance, the number of modes left out, the spectrum and the contacts."""
    H, con = anm_hessian(xyz, cutoff)
    w, U = np.linalg.eigh(H)
    keep = w > 1e-6 * w.max()
    return (U[:, keep] / w[keep]) @ U[:, keep].T, int((~keep).sum()), w, U, con


def network_fluctuation(cov, x0, cmask, mmask, rng, kabsch, scale=True):
    """Gaussian structures of the network about the crystal, each superposed on the core like a structure of the
    model; returns their centred displacements over the measured atoms (``null_from_cov`` of c7_src.py)."""
    L = np.linalg.cholesky(cov + 1e-9 * np.eye(len(cov)))
    S_ = (L @ rng.normal(size=(len(cov), N_NET))).T.reshape(N_NET, -1, 3)
    if scale:
        S_ *= 0.6 / np.sqrt((S_[:, mmask] ** 2).sum(-1).mean())  # 0.6 A RMS, the amplitude of the model (the shares do not depend on it)
    Y = x0 + S_
    for k in range(N_NET):
        Rk, tk = kabsch(Y[k][cmask], x0[cmask])
        Y[k] = Y[k] @ Rk.T + tk
    dl = (Y[:, mmask] - x0[mmask]).reshape(N_NET, -1)
    return dl - dl.mean(0)


def spectrum(G):
    cv = G.T @ G / len(G)
    lam, V = np.linalg.eigh(cv)
    return cv, lam[::-1], V[:, ::-1]


def core_frame_cov(cov, x0, cmask, sel_atoms):
    """The covariance of the network over ``sel_atoms`` in the frame of the core without sampling: a small displacement
    loses the rigid motion (three shifts, three turns) that fits it best on the core atoms."""
    N = len(x0)
    xc = x0 - x0[cmask].mean(0)
    G = np.zeros((6, N, 3))
    for a in range(3):
        G[a, :, a] = 1.0
        e = np.zeros(3)
        e[a] = 1.0
        G[3 + a] = np.cross(e, xc)
    idx_c = np.flatnonzero(cmask)
    cols = np.concatenate([[3 * i, 3 * i + 1, 3 * i + 2] for i in idx_c])
    Gf = G.reshape(6, -1)
    T = np.eye(3 * N)
    T[:, cols] -= Gf.T @ np.linalg.pinv(Gf[:, cols].T)
    sel = np.concatenate([[3 * i, 3 * i + 1, 3 * i + 2] for i in np.flatnonzero(sel_atoms)])
    return (T @ cov @ T.T)[np.ix_(sel, sel)], T, sel


def calc_network(S, Dn):
    """The network of the kinase domain of 2SRC with the random stream of c7_src.py: 15 A, whole chain (drawn and left
    out), 12 A, the isotropic variant (drawn and left out), then each element with its own principal components."""
    from scripts.progress_report import experiment_ensembles as EE
    from scripts.progress_report import experiment_src_direction as SD

    resn, xa, cfg = S["resn"], S["xa"], S["cfg"]
    ok = S["ok"]  # c7_src.py leaves the rows at the origin out
    core, meas = S["core"] & ok, S["meas"] & ok
    csrc = resn + SRC_OFFSET
    kin = (csrc >= KINASE[0]) & (csrc <= KINASE[1])
    idx = np.flatnonzero(ok & kin)
    x0, cm, mm = xa[idx], core[idx], meas[idx]
    el = Dn["element"]
    dh = el["d_hat"]
    cov_m = el["F"].T @ el["F"] / len(el["F"])
    lam_m, V_m = np.linalg.eigh(cov_m)
    lam_m, V_m = lam_m[::-1], V_m[:, ::-1]
    rng = np.random.default_rng(1)
    out = {"idx": idx, "n_atoms": len(idx), "n_core_atoms": int(cm.sum()), "model_pc1": V_m[:, 0], "model_pc_share": lam_m / lam_m.sum()}
    cov15, n_zero, w, U, con = anm_cov(x0, R_C)
    out.update(n_modes_left_out=n_zero, n_springs=int(con.sum() // 2), mean_neighbours=float(con.sum(1).mean()), contacts=con, eigenvalues=w)

    def read(G):
        cv, lam, V = spectrum(G)
        return {"f_D": float(dh @ cv @ dh / np.trace(cv)), "pc_share": lam / lam.sum(), "pc1": V[:, 0], "pc1_overlap_with_D": float(abs(V[:, 0] @ dh)),
                "model_pc1_overlap_network_pc1": float(abs(V_m[:, 0] @ V[:, 0]))}

    out["net15"] = read(network_fluctuation(cov15, x0, cm, mm, rng, SD.kabsch))
    n_all = int(ok.sum())
    rng.normal(size=(3 * n_all, N_NET))  # the whole-chain network of c7_src.py, not quoted in the section
    cov12, _nz, _w, _U, con12 = anm_cov(x0, R_C_ALT)
    out["net12"] = read(network_fluctuation(cov12, x0, cm, mm, rng, SD.kabsch))
    out["net12"]["n_springs"] = int(con12.sum() // 2)
    rng.normal(size=(3 * len(idx), N_NET))  # the isotropic (Kirchhoff) variant of c7_src.py, not quoted in the section
    out["parts"] = {}
    for name in ("alphaC", "activation_segment"):
        p = Dn[name]
        pm = p["mask"] & ok
        cvp = p["F"].T @ p["F"] / len(p["F"])
        lp, Vp = np.linalg.eigh(cvp)
        Vp = Vp[:, ::-1]
        G = network_fluctuation(cov15, x0, cm, pm[idx], rng, SD.kabsch, scale=False)
        _cv, ln, Vn = spectrum(G)
        out["parts"][name] = {"n_atoms": int(pm.sum()), "model_pc1_overlap_with_D": float(abs(Vp[:, 0] @ p["d_hat"])),
                              "network_pc1_overlap_with_D": float(abs(Vn[:, 0] @ p["d_hat"])),
                              "model_pc1_overlap_network_pc1": float(abs(Vp[:, 0] @ Vn[:, 0])), "network_pc1_share": float(ln[0] / ln.sum()),
                              "model_pc1_share": float(lp[::-1][0] / lp.sum())}
    # without sampling: the same covariance by projecting the rigid motion of the core out
    cva, T, sel = core_frame_cov(cov15, x0, cm, mm)
    la, Va = np.linalg.eigh(cva)
    la, Va = la[::-1], Va[:, ::-1]
    cva12 = core_frame_cov(cov12, x0, cm, mm)[0]
    order = np.argsort(w)
    soft = (T @ U[:, order[n_zero]])[sel]  # the softest normal mode of the Hessian, in the frame of the core, on the 53 atoms
    soft /= np.linalg.norm(soft)
    act = np.repeat(np.isin(resn[np.flatnonzero(meas)], EE.residues([cfg["measure"][1]])), 3)
    cos = lambda a, b: float(abs(a @ b) / np.linalg.norm(a) / np.linalg.norm(b))  # noqa: E731
    out["analytic"] = {"f_D_15A": float(dh @ cva @ dh / np.trace(cva)), "f_D_12A": float(dh @ cva12 @ dh / np.trace(cva12)),
                       "pc1_share": float(la[0] / la.sum()), "pc1_overlap_with_D": float(abs(Va[:, 0] @ dh)),
                       "model_pc1_overlap_network_pc1": float(abs(V_m[:, 0] @ Va[:, 0])), "pc1": Va[:, 0]}
    out["softest_normal_mode"] = {"eigenvalue_over_k": float(w[order[n_zero]]), "overlap_with_model_pc1": cos(soft, V_m[:, 0]),
                                  "overlap_with_D": cos(soft, dh), "overlap_with_network_pc1": cos(soft, Va[:, 0]),
                                  "overlap_with_model_pc1_activation_segment": cos(soft[act], V_m[act, 0]), "vector": soft}
    out["restricted_to_activation_segment"] = {"model_pc1_vs_network_pc1": cos(V_m[act, 0], out["net15"]["pc1"][act]),
                                               "model_pc1_vs_D": cos(V_m[act, 0], dh[act]), "network_pc1_vs_D": cos(out["net15"]["pc1"][act], dh[act])}
    return out


# ---------------------------------------------------------------------------------------------------------------------
# EF-Tu: the distance of a state to the training set (experiment_training_states)


def training_chains():
    """The kept chains of ``experiment_training_states.main`` (lines 209-261): entities released before the cutoff, at
    most three chains each, at least 30 residues, at least 70% of the core mapped."""
    import yaml

    from scripts.progress_report import experiment_training_states as TS

    T = TS.TARGETS["cryptic"]
    model_seq = yaml.safe_load((REPO / T["yaml"]).read_text())["sequences"][0]["protein"]["sequence"]
    z = np.load(TS.ENS / "cryptic__iid.npz")
    labels = [str(x) for x in z["labels"]]
    i = labels.index(T["states"]["compact"])
    ref = z["S1"][i].sum(0) / z["S0"][i].sum()  # the mean of the first state, whose finite rows count as core residues
    info = json.loads((TS.OUT / "cryptic_entities.json").read_text())
    pre = {k: v for k, v in info.items() if v["release"] < TS.CUTOFF}
    core_res, el_res = TS.residues(T["core"]), TS.residues(T["elements"]["domain_I"])
    kept, meta, n_read, missing = {}, {}, 0, []
    for eid, v in sorted(pre.items()):
        for asym in v["asym_ids"][:3]:
            name = f"{v['entry']}_{asym}"
            f = TS.REFS / "cryptic_ca" / f"{name}.cif"
            if not f.is_file():
                f = TRAIN_CA2 / f"{name}.cif"
            if not f.is_file():
                missing.append(name)
                continue
            seq, X = TS.read_ca(f)
            if len(seq) < 30:
                continue
            n_read += 1
            m, ident = TS.mapping(model_seq, seq)
            cr = [r for r in core_res if r in m and np.isfinite(ref[r - 1]).all()]
            if len(cr) / len(core_res) < TS.MIN_COVER:
                continue
            kept[name] = {r: X[m[r]] for r in m}
            meta[name] = {"identity": round(ident, 3), "release": v["release"], "organism": v["organism"], "index_of_residue": m, "sequence": seq,
                          "file": str(f)}
    with_el = [k for k, c in kept.items() if len([r for r in el_res if r in c]) >= TS.MIN_COVER * len(el_res)]
    counts = {"entities_found": len(info), "entities_before_cutoff": len(pre), "chains_read": n_read, "chains_with_70pct_of_core": len(kept),
              "chains_with_70pct_of_core_and_domain_I": len(with_el), "chain_files_missing": missing}
    return {"kept": kept, "meta": meta, "counts": counts, "core_res": core_res, "el_res": el_res, "model_seq": model_seq}


def nearest_chain(Xca, res, Tc):
    """Each structure (C-alpha atoms of the residues ``res``) against every kept chain: the core superposed, then the
    C-alpha RMSD of the element (the loop of ``per_sample``, lines 173-184, with the superposition vectorised over the
    structures). Returns the distance to every chain and the names of the chains."""
    from scripts.progress_report import experiment_ensembles as EE
    from scripts.progress_report import experiment_training_states as TS

    pos = {r: i for i, r in enumerate(res)}
    names, cols = [], []
    for name, cmap in Tc["kept"].items():
        cr = [r for r in Tc["core_res"] if r in cmap and r in pos]
        ee = [r for r in Tc["el_res"] if r in cmap and r in pos]
        if len(ee) < TS.MIN_COVER * len(Tc["el_res"]):
            continue
        Pc, Pe = np.array([cmap[r] for r in cr]), np.array([cmap[r] for r in ee])
        R, cp, cq = EE.kabsch_batch(Xca[:, [pos[r] for r in cr]], Pc)  # each structure onto the chain: the same distances
        Y = EE.apply(Xca[:, [pos[r] for r in ee]], R, cp, cq)
        cols.append(np.sqrt(((Y - Pe) ** 2).sum(-1).mean(-1)))
        names.append(name)
    return np.stack(cols, axis=1), names


def summary_nearest(dist, names):
    best = dist.min(1)
    who = np.array(names)[dist.argmin(1)]
    u, c = np.unique(who, return_counts=True)
    order = np.argsort(c)[::-1]
    q = np.percentile(best, [10, 50, 90])
    return {"n_structures": int(len(best)), "q10_A": float(q[0]), "median_A": float(q[1]), "q90_A": float(q[2]),
            "fraction_within_2A": float((best <= THRESHOLDS[0]).mean()), "fraction_between_2_and_4A": float(((best > THRESHOLDS[0]) & (best <= THRESHOLDS[1])).mean()),
            "fraction_beyond_4A": float((best > THRESHOLDS[1]).mean()), "fraction_within_3A": float((best <= 3).mean()),
            "nearest_chains": [(str(u[i]), int(c[i])) for i in order[:6]]}


def calc_training():
    """Independent structures of every state of nucleotide-free EF-Tu against the kept training chains."""
    import gemmi

    from scripts.progress_report import experiment_training_states as TS
    from scripts.progress_report.basin_fes_by_method import REGIONS, in_region
    from scripts.progress_report.render_paper_insets import Terminal

    Tc = training_chains()
    B = json.loads((REPO / "outputs/analysis/basin_fes/cryptic.json").read_text())
    use_matrix = (EFTU_MATRIX_ENSEMBLE / "tps_terminal_ensemble.npz").is_file()
    cell = EFTU_MATRIX_ENSEMBLE if use_matrix else EFTU_STUDY
    Tm = Terminal(cell)
    idx = Tm.atom_index()
    ca = {r: i for (c, r, at), i in idx.items() if c == "A" and at == "CA"}
    res = sorted(ca)
    n_atoms = max(idx.values()) + 1
    x = Tm.col(B["cv_x"])
    if B["cv_y"] in Tm.names:
        y = Tm.col(B["cv_y"])
    else:  # the study's cell does not store R_g: computed for the rows off the compact region, where a region reads it
        y = np.zeros(len(x))
        rows = np.flatnonzero(x >= REGIONS["cryptic"]["compact"]["x"][1])
        Xh = Tm.coords(rows)[:, :n_atoms]
        d2 = ((Xh - Xh.mean(1, keepdims=True)) ** 2).sum(-1).sum(-1)
        y[rows] = np.sqrt(d2 / (n_atoms + 9)) / 10.0  # nm, with the nine padding rows of the stored variable (cv_definitions.calc_eftu)
    xy = np.stack([x, y], 1)
    rng = np.random.default_rng(SEED_STATES)
    n_used = int(len(x) if EFTU_MAX_ROUND is None else (Tm.round <= EFTU_MAX_ROUND).sum())
    states = {}
    for state, r in REGIONS["cryptic"].items():
        rows_all = np.flatnonzero(in_region(xy, r) & (True if EFTU_MAX_ROUND is None else Tm.round <= EFTU_MAX_ROUND))
        rows = np.sort(rng.choice(rows_all, N_PER_STATE, replace=False)) if len(rows_all) > N_PER_STATE else rows_all
        Xall = Tm.coords(rows)
        dist, names = nearest_chain(Xall[:, [ca[q] for q in res]], res, Tc)
        best = dist.min(1)
        k = int(np.argmin(np.abs(best - np.median(best))))  # the structure drawn: the one at the median
        states[state] = {"n_in_state": int(len(rows_all)), "population": float(len(rows_all) / n_used), "rows": rows, "best": best,
                         "who": np.array(names)[dist.argmin(1)], "summary": summary_nearest(dist, names), "drawn_row": int(rows[k]),
                         "drawn_xyz": Xall[k][:n_atoms], "drawn_dist": dist[k], "drawn_nearest": names[int(dist[k].argmin())],
                         "drawn_distance_A": float(best[k]),
                         "cv": [float(x[rows[k]]), float(np.sqrt(((Xall[k][:n_atoms] - Xall[k][:n_atoms].mean(0)) ** 2).sum() / (n_atoms + 9)) / 10.0)]}
    # a check of the vectorised superposition against the loop of per_sample, on the drawn structure of the last state
    xs = Xall[k][[ca[q] for q in res]]
    cmap = Tc["kept"][names[0]]
    pos = {r: i for i, r in enumerate(res)}
    cr = [r for r in Tc["core_res"] if r in cmap and r in pos]
    ee = [r for r in Tc["el_res"] if r in cmap and r in pos]
    Pc, Pe = np.array([cmap[r] for r in cr]), np.array([cmap[r] for r in ee])
    R, t = TS.kabsch(Pc, xs[[pos[r] for r in cr]])
    loop = float(np.sqrt((((Pe @ R.T + t) - xs[[pos[r] for r in ee]]) ** 2).sum(1).mean()))
    assert abs(loop - dist[k][0]) < 1e-8, (loop, dist[k][0])
    out = {"chains": Tc, "states": states, "cell": str(cell), "matrix_cell_used": bool(use_matrix), "n_structures_in_cell": n_used, "max_round": EFTU_MAX_ROUND,
           "names": names, "template": str(Tm.template), "res": res, "ca": ca, "n_atoms": n_atoms}
    # the same distances over the checkpoint dumps of the matrix cell (all in the compact region)
    files = sorted(glob.glob(str(EFTU_MATRIX / "checkpoints/step_*/structures/all_walkers.npz")))
    cifs = sorted(glob.glob(str(EFTU_MATRIX / "checkpoints/step_*/structures/r000_w*.cif")))
    if files and cifs:
        st = gemmi.read_structure(cifs[0])
        cam = {r.seqid.num: i for i, (ch, r, a) in enumerate((ch, r, a) for ch in st[0] for r in ch for a in r) if ch.name == "A" and a.name == "CA"}
        Xd = np.concatenate([np.load(f)["coords"][np.load(f)["replica_idx"] == 0] for f in files]).astype(float)
        dd, nn = nearest_chain(Xd[:, [cam[q] for q in res]], res, Tc)
        out["matrix_dumps"] = {"best": dd.min(1), "summary": summary_nearest(dd, nn)}
    # how many structures of the matrix cell lie in each region: at the round of the stored analysis and now
    table = EFTU_MATRIX / "samples.csv"
    if table.is_file():
        import pandas as pd

        df = pd.read_csv(table, usecols=["mc_step", B["cv_x"], B["cv_y"]])
        cv, step = df[[B["cv_x"], B["cv_y"]]].to_numpy(), df["mc_step"].to_numpy()
        f = CHECK / "ensembles/cryptic__iid.json"
        last = int(Path(json.loads(f.read_text())["info"]["dump"]).parent.name.split("_")[1].split("-")[0]) if f.is_file() else int(step.max())
        out["matrix_counts"] = {"round_of_stored_analysis": last, "rounds_now": int(step.max()), "structures_now": int(len(step)),
                                "at_stored_round": {k: int(in_region(cv[step <= last], r).sum()) for k, r in REGIONS["cryptic"].items()},
                                "now": {k: int(in_region(cv, r).sum()) for k, r in REGIONS["cryptic"].items()}}
    return out


def calc_all():
    S = calc_src()
    Dn = calc_direction(S)
    return {"src": S, "dir": Dn, "net": calc_network(S, Dn), "train": calc_training()}


# ---------------------------------------------------------------------------------------------------------------------
# numbers


def stored():
    """The stored outputs that the section was written from."""
    out = {}
    f = CHECK / "flexibility/kinase.json"
    if f.is_file():
        out["flexibility"] = json.loads(f.read_text())["methods"]["iid"]["rmsf_vs_crystal_displacement"]
    f = CHECK / "src_direction/src_direction.json"
    if f.is_file():
        out["src_direction"] = json.loads(f.read_text())
    f = C7 / "c7_src.json"
    if f.is_file():
        d = json.loads(f.read_text())
        out["c7_src"] = {k: d[k] for k in ("nulls", "per_part", "model_fluctuation_alphaC_Aloop")}
    f = CHECK / "training/cryptic.json"
    if f.is_file():
        d = json.loads(f.read_text())
        out["training"] = {"per_sample": d["per_sample"], "n_chain_records": len(d["chains"]),
                           "n_chains_with_core": sum("elements" in c for c in d["chains"]),
                           "n_chains_with_domain_I": sum("domain_I" in c.get("elements", {}) for c in d["chains"])}
    f = CHECK / "ensembles/cryptic__iid.json"
    if f.is_file():
        d = json.loads(f.read_text())
        out["ensemble_cryptic"] = {"n_rows": d["n_rows"], "pop": d["pop"], "dump": d["info"]["dump"]}
    f = CHECK / "ensembles/kinase__iid.json"
    if f.is_file():
        d = json.loads(f.read_text())
        out["ensemble_kinase"] = {"n_rows": d["n_rows"], "dump": d["info"]["dump"]}
    # how the figure of EF-Tu with GDP picks the structures of a state (eftu_complexes_insight.members / nearest_training)
    f = REPO / "outputs/analysis/eftu_expanded_20261101/insight/gdp.json"
    if f.is_file():
        d = json.loads(f.read_text())
        out["gdp_marks"] = {"chains_read": d.get("n_training_chains"),
                            "marks": {k: {"kind": m["kind"], "members_from": m["members_from"], "n_members": m["n_members"],
                                          "n_in_training_distance": m["training"].get("n"), "chains_used": m["training"].get("n_chains_used"),
                                          "median_A": m["training"].get("median")} for k, m in d["planes"]["couple"]["marks"].items()}}
    return out


def numbers(D):
    S, Dn, N, Tr = D["src"], D["dir"], D["net"], D["train"]
    el = Dn["element"]
    st = stored()
    csrc = S["resn"] + SRC_OFFSET
    a = int(np.nanargmax(np.where(S["ok"], S["rmsf"], np.nan)))
    n = {"A_rmsf": {"source": "recomputed from outputs/analysis/experiment_check/ensembles/kinase__iid.npz with experiment_flexibility.moments",
                    "n_structures": S["n_samples"], "n_blocks": S["n_blocks"], "label": "all",
                    "core": "C-alpha of residues 186-220, 241-320, 354-440 of the construct (c-Src 267-301, 322-401, 435-521), "
                            f"{int(S['core'].sum())} atoms", "element": f"residues 221-240 and 321-353 (c-Src 302-321, 402-434), {int(S['meas'].sum())} atoms",
                    "core_rmsd_between_crystals_A": S["core_fit_crystals_A"],
                    "max_abs_difference_of_the_two_forms_of_RMSF_A": float(np.nanmax(np.abs(S["rmsf"] - S["rmsf_direct_form"]))),
                    "atom_drawn": {"model_residue": int(S["resn"][a]), "c_src": int(csrc[a]), "RMSF_A": float(S["rmsf"][a]),
                                   "lever_A": float(S["lever"][a]), "displacement_A": float(S["disp"][a])},
                    "rmsf_median_core_A": float(np.median(S["rmsf"][S["core"]])), "rmsf_median_element_A": float(np.median(S["rmsf"][S["meas"]])),
                    "rmsf_max_A": float(np.nanmax(np.where(S["ok"], S["rmsf"], np.nan))), "displacement_max_A": float(np.nanmax(np.where(S["ok"], S["disp"], np.nan))),
                    "displacement_max_element_A": float(S["disp"][S["meas"]].max()),
                    "spearman": S["rho"], "stored_flexibility_kinase_iid": st.get("flexibility"), "stored_ensemble_kinase": st.get("ensemble_kinase"),
                    "lever_arm": "distance in 2SRC from the centroid of the core of 2SRC; its rank correlation is with the crystal displacement",
                    "cached_references_against_deposited_entries": S["deposited"]},
         "B_direction": {"source": "recomputed from the stored structures of outputs/ablation_5x11_af3/kinase/iid (steps of experiment_src_direction.main)",
                         "n_structures": int(len(S["C"])), **{k: el[k] for k in ("n_atoms", "m", "norm_D_A", "crystal_rmsd_A", "f_D", "one_over_m",
                                                                                 "share_random_mean", "share_random_median", "share_random_q99",
                                                                                 "total_variance_A2", "variance_along_D_A2", "progress_mean",
                                                                                 "rmsd_to_2SRC_median_A", "rmsd_to_1Y57_median_A")},
                         "sd_along_D_A": float(np.sqrt(el["variance_along_D_A2"])), "sd_along_a_random_direction_A": el["sd_random_A"],
                         "n_random_directions": N_RANDOM, "pc_share_first_5": el["pc_share"][:5], "pc_overlap_with_D_first_5": el["pc_overlap_with_D"][:5],
                         "parts": {k: {q: Dn[k][q] for q in ("n_atoms", "m", "f_D", "one_over_m", "crystal_rmsd_A")} | {"pc1_share": float(Dn[k]["pc_share"][0]),
                                                                                                                      "pc1_overlap_with_D": float(Dn[k]["pc_overlap_with_D"][0])}
                                   for k in ("alphaC", "activation_segment")},
                         "stored_src_direction": {k: st["src_direction"]["parts"]["alphaC and activation segment"][k]
                                                  for k in ("share_of_variance_along_D", "isotropic_share", "share_random_direction_median_99pct", "pc_share",
                                                            "pc_overlap_with_D")} | {"n_structures": st["src_direction"]["n_structures"]} if "src_direction" in st else None},
         "C_network": {"source": "recomputed with the network and the random stream of outputs/analysis/prx_prep_20261127/calcs/consistency/c7_src/c7_src.py",
                       "structure": "cached 2SRC reference, C-alpha of c-Src 267-520", "n_atoms": N["n_atoms"], "n_core_atoms_in_network": N["n_core_atoms"],
                       "cutoff_A": R_C, "n_springs": N["n_springs"], "mean_neighbours": N["mean_neighbours"], "n_modes_left_out": N["n_modes_left_out"],
                       "n_gaussian_structures": N_NET, "share_along_D": {"model": el["f_D"], "network_15A": N["net15"]["f_D"], "network_12A": N["net12"]["f_D"]},
                       "share_of_leading_component": {"model": float(N["model_pc_share"][0]), "network_15A": float(N["net15"]["pc_share"][0]),
                                                      "network_12A": float(N["net12"]["pc_share"][0])},
                       "cosines_53_atoms": {"model_pc1_vs_network_pc1": N["net15"]["model_pc1_overlap_network_pc1"],
                                            "model_pc1_vs_D": float(el["pc_overlap_with_D"][0]), "network_pc1_vs_D": N["net15"]["pc1_overlap_with_D"]},
                       "cosines_activation_segment_own_components": {"model_pc1_vs_network_pc1": N["parts"]["activation_segment"]["model_pc1_overlap_network_pc1"],
                                                                     "model_pc1_vs_D": N["parts"]["activation_segment"]["model_pc1_overlap_with_D"],
                                                                     "network_pc1_vs_D": N["parts"]["activation_segment"]["network_pc1_overlap_with_D"]},
                       "cosines_alphaC_own_components": N["parts"]["alphaC"], "n_springs_12A": N["net12"]["n_springs"],
                       "check_53_atom_components_restricted_to_activation_segment": N["restricted_to_activation_segment"],
                       "check_without_sampling": {k: v for k, v in N["analytic"].items() if k != "pc1"},
                       "check_softest_normal_mode_of_the_hessian": {k: v for k, v in N["softest_normal_mode"].items() if k != "vector"},
                       "stored_c7_src": st.get("c7_src")},
         "D_training": {"source": "recomputed with experiment_training_states (read_ca, mapping, kabsch, MIN_COVER, CUTOFF; loop of per_sample)",
                        "cell": Tr["cell"], "matrix_cell_used": Tr["matrix_cell_used"], "n_structures_in_cell": Tr["n_structures_in_cell"],
                        "note": None if Tr["matrix_cell_used"] else "terminal ensemble of ablation_5x11_af3/cryptic/iid is in cold storage; structures of the "
                                                                    "nucleotide-free cell of the EF-Tu study with the regions of the matrix map",
                        "chains": Tr["chains"]["counts"], "thresholds_A": THRESHOLDS,
                        "states": {k: {"n_in_state": v["n_in_state"], "population": v["population"], **v["summary"],
                                       "drawn": {"row": v["drawn_row"], "nearest_chain": v["drawn_nearest"], "distance_A": v["drawn_distance_A"], "cv": v["cv"],
                                                 "identity_of_nearest_chain": Tr["chains"]["meta"][v["drawn_nearest"]]["identity"],
                                                 "organism": Tr["chains"]["meta"][v["drawn_nearest"]]["organism"]}} for k, v in Tr["states"].items()},
                        "check_matrix_cell_checkpoint_dumps": Tr.get("matrix_dumps", {}).get("summary"),
                        "matrix_cell_structures_per_region": Tr.get("matrix_counts"), "stored_gdp_figure_marks": st.get("gdp_marks"),
                        "stored_training_cryptic": st.get("training"), "stored_ensemble_cryptic": st.get("ensemble_cryptic")}}
    n["figure"] = printed(D)
    return n


def printed(D):
    """What the figure shows: the numbers it prints as text (A) and the values at which it draws its marks (B, C, D)."""
    S, Dn, N, Tr = D["src"], D["dir"], D["net"], D["train"]
    rho = S["rho"]["code_mask"]
    el = Dn["element"]
    act = N["parts"]["activation_segment"]
    return {"A": {"text": True, "rho_rmsf_all": f"{rho['rmsf_vs_displacement']:.2f}", "rho_rmsf_element": f"{rho['element']['rmsf_vs_displacement']:.2f}",
                  "rho_lever_all": f"{rho['lever_vs_displacement']:.2f}", "rho_lever_element": f"{rho['element']['lever_vs_displacement']:.2f}"},
            "B": {"text": False, "mark_f_D": f"{100 * el['f_D']:.1f}%", "line_1/m": f"{100 * el['one_over_m']:.1f}%", "m": el["m"],
                  "sd_along_D": f"{np.sqrt(el['variance_along_D_A2']):.2f} Å", "sd_along_random": f"{el['sd_random_A']:.2f} Å"},
            "C": {"text": False, "circle_r_c": f"{R_C:.0f} Å",
                  "cosines_53_atoms_then_activation_segment": {"model_network": [f"{N['net15']['model_pc1_overlap_network_pc1']:.2f}", f"{act['model_pc1_overlap_network_pc1']:.2f}"],
                                                               "model_D": [f"{el['pc_overlap_with_D'][0]:.2f}", f"{act['model_pc1_overlap_with_D']:.2f}"],
                                                               "network_D": [f"{N['net15']['pc1_overlap_with_D']:.2f}", f"{act['network_pc1_overlap_with_D']:.2f}"]},
                  "f_D_model_network15_network12": [f"{100 * el['f_D']:.1f}%", f"{100 * N['net15']['f_D']:.1f}%", f"{100 * N['net12']['f_D']:.1f}%"],
                  "f_1_model_network15_network12": [f"{100 * N['model_pc_share'][0]:.0f}%", f"{100 * N['net15']['pc_share'][0]:.0f}%",
                                                    f"{100 * N['net12']['pc_share'][0]:.0f}%"]},
            "D": {"text": False, "lines": [f"{v:.0f} Å" for v in THRESHOLDS],
                  "states": {k: {"bar_d_train": f"{v['summary']['median_A']:.1f} Å", "dots": v["summary"]["n_structures"], "ringed_structure_nearest_chain": v["drawn_nearest"],
                                 "ringed_structure_distance": f"{v['drawn_distance_A']:.1f} Å"} for k, v in Tr["states"].items()}}}


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return x.item()
    if isinstance(x, Path):
        return str(x)
    return x


# ---------------------------------------------------------------------------------------------------------------------
# PyMOL scenes (the helpers of cv_definitions: one camera per whole view, close-ups by ``zoom_view``)

#: slots (inches, width by height) that the renders fill; compose() lays the figure out with the same numbers
SLOT = {"rmsf_whole": (1.95, 1.72), "rmsf_zoom": (1.30, 1.30), "kinase": (1.50, 1.75), "train": (1.42, 1.30)}
ZOOM_PAD = 2.5  # A around the positions of the drawn atom in the close-up of panel A
XTAL2 = "#a9b8d2"  # the second crystal: a tint of the slate of the first
TRAIN_VIEWS = ("open", "half_open")  # the states drawn over their nearest training chain


def size_of(slot):
    return (CV.px(SLOT[slot][0]), CV.px(SLOT[slot][1]))


def zoom_shot(stem, view, size, box, slot, **layers):
    """The pixel box of a whole view rendered again as a close-up of the height of ``slot``: the same camera, enlarged."""
    k = CV.px(SLOT[slot][1]) / (box[3] - box[1])
    zsize = (int(round((box[2] - box[0]) * k)), int(round((box[3] - box[1]) * k)))
    return CV.shot(stem, CV.zoom_view(view, size, box), zsize, **layers)


def drawn_atom(S):
    """The C-alpha atom of panel A: the largest RMSF among the residues that both crystals resolve."""
    return int(np.nanargmax(np.where(S["ok"], S["rmsf"], np.nan)))


def scene_rmsf(D):
    """Stored structures of Src superposed on the kinase core: one solid, the others as a pale envelope; close-up of the
    atom with the largest RMSF."""
    S = D["src"]
    cmd, rpi = CV.cmd, CV.rpi
    CV.reset()
    resn, core = S["resn"], S["core"]
    picks = np.linspace(0, len(S["C"]) - 1, N_DRAWN).round().astype(int)
    core_sel = CV.resi_sel([int(r) for r in resn[core]])
    for k, i in enumerate(picks):
        folder, walker = S["sources"][i]
        rpi.load(str(folder / f"r000_w{walker:03d}.cif"), f"s{k}")
        CV.move(f"s{k}", *S["moves"][i])
        ca = rpi.xyz(f"s{k} and name CA")
        assert np.abs(ca - S["C"][i]).max() < 2e-3, np.abs(ca - S["C"][i]).max()  # the mmCIF is the stored structure
    cmd.orient("s0 and name CA")
    m = np.array(cmd.get_view()[:9]).reshape(3, 3)
    ia = drawn_atom(S)
    # the drawn atom towards the reader and to the right of the core: the lever arm runs across the page to the close-up
    z = m[:, 2]
    if (S["mean"][ia] - S["centroid"]) @ z < 0:
        z = -z
    right = m[:, 0]
    if (S["mean"][ia] - S["centroid"]) @ right < 0:
        right = -right
    up = np.cross(z, right)
    whole = size_of("rmsf_whole")
    # the close-up holds the drawn atom of every stored structure; the whole view holds the box of the close-up
    pts = np.vstack([S["C"][:, ia], S["mean"][ia][None]])
    lo, hi = (pts @ right).min() - ZOOM_PAD, (pts @ right).max() + ZOOM_PAD
    reach = S["mean"][ia] + np.array([[(hi - S["mean"][ia] @ right) * right + s_ * 0.5 * (hi - lo) * up] for s_ in (-1, 1)]).reshape(2, 3)
    view, _h = CV.fit_view(right, up, np.vstack([rpi.xyz(f"s{k} and name CA") for k in range(N_DRAWN)] + [reach]), whole[0] / whole[1], pad=2.0)
    rest = f"not ({core_sel})"
    layers = dict(ghost=[(f"s{k} and {rest}", "cartoon", "gold") for k in range(1, N_DRAWN)], top=[(f"s0 and {rest}", "cartoon", "gold")], ghost_alpha=0.42)
    CV.shot("rmsf_whole", view, whole, under=[(f"s0 and {core_sel}", "cartoon", "sage")], under_alpha=0.50, **layers)
    box = CV.box_around(pts, view, whole, ZOOM_PAD, SLOT["rmsf_zoom"][0] / SLOT["rmsf_zoom"][1])
    CV.SHOTS["rmsf_whole"].update(box=box, picks=[int(i) for i in picks], atom=ia)
    zoom_shot("rmsf_zoom", view, whole, box, "rmsf_zoom", under=layers["ghost"] + layers["top"], under_alpha=0.42)


def load_src_crystal(name, pdb):
    """Chain A of a deposited Src entry with the residue numbers of the sampled construct, kinase domain only."""
    cmd = CV.cmd
    cmd.load(str(XTAL / f"{pdb}.cif"), name)
    cmd.remove(f"{name} and not (chain A and polymer)")
    cmd.remove(f"{name} and hydro")
    cmd.alter(name, f"resi=str(int(resi)-{SRC_OFFSET})")
    cmd.sort(name)
    cmd.remove(f"{name} and not (resi 186-440)")


def src_camera(S):
    """The displacements of the 53 atoms between the crystals in the plane of the page, the element towards the reader."""
    xa, xb, core, meas = S["xa"], S["xb"], S["core"], S["meas"]
    ax = CV.pca_axes(xb[meas] - xa[meas])
    z = ax[2]
    if (np.vstack([xa[meas], xb[meas]]).mean(0) - xa[core | meas].mean(0)) @ z < 0:
        z = -z
    right = ax[0]
    return right, np.cross(z, right)


def scene_kinase(D):
    """The kinase domain of 2SRC with one camera, twice: with the element of 1Y57 after superposing the core (the
    crystal change of panel B), and alone and faded under the network of panel C."""
    S = D["src"]
    cmd, rpi = CV.cmd, CV.rpi
    CV.reset()
    cmd.set_color("xtal2", CV.st.rgb(XTAL2))
    load_src_crystal("a2", "2SRC")
    load_src_crystal("b1", "1Y57")
    CV.move("b1", *S["xb_move"])
    resn, core, meas = S["resn"], S["core"], S["meas"]
    sel_c, sel_m = CV.resi_sel([int(r) for r in resn[core]]), CV.resi_sel([int(r) for r in resn[meas]])
    for obj, ref in (("a2", S["xa"]), ("b1", S["xb"])):  # the deposited entries are the references of the analysis
        got = np.array([cmd.get_coords(f"{obj} and name CA and resi {int(r)}")[0] for r in resn[meas]], float)
        assert np.abs(got - ref[meas]).max() < 2e-3, np.abs(got - ref[meas]).max()
    right, up = src_camera(S)
    size = size_of("kinase")
    pts = np.vstack([rpi.xyz("a2 and name CA"), S["xb"][meas]])
    view, _h = CV.fit_view(right, up, pts, size[0] / size[1], pad=2.0)
    CV.shot("kinase_change", view, size, under=[(f"a2 and {sel_c}", "cartoon", "sage")],
            top=[(f"b1 and {sel_m}", "cartoon", "xtal2"), (f"a2 and {sel_m}", "cartoon", "slate")], under_alpha=0.32)
    CV.shot("kinase_net", view, size, under=[(f"a2 and {sel_c}", "cartoon", "sage"), (f"a2 and {sel_m}", "cartoon", "slate")], under_alpha=0.36)


def full_entry(entry, out):
    """The deposited entry with all atoms: from the caches, or fetched once from RCSB by its ID."""
    for folder in FULL_CIF + (out / "refs",):
        f = folder / f"{entry}.cif"
        if f.is_file():
            return f
    import urllib.request

    f = out / "refs" / f"{entry}.cif"
    f.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(f"https://files.rcsb.org/download/{entry}.cif", timeout=120) as r:
        f.write_bytes(r.read())
    return f


def chain_cif(name, Tc, out):
    """One training chain with all atoms, its residues renumbered to those of the model by the alignment of the
    analysis (unmapped residues left out), written to ``structures/``. Its C-alpha atoms are those of the analysis."""
    import gemmi

    from scripts.progress_report import experiment_training_states as TS

    entry, asym = name.split("_")
    st = gemmi.read_structure(str(full_entry(entry, out)))
    st.setup_entities()
    st.remove_alternative_conformations()
    st.remove_hydrogens()
    res = []
    for ch in st[0]:
        for r in ch:
            info = gemmi.find_tabulated_residue(r.name)
            if r.subchain == asym and r.find_atom("CA", "*") is not None and info is not None and info.is_amino_acid():
                res.append(r)
    X = np.array([r.find_atom("CA", "*").pos.tolist() for r in res])
    seq, Xca = TS.read_ca(Path(Tc["meta"][name]["file"]))
    assert len(res) == len(seq) and np.abs(X - Xca).max() < 2e-3, (len(res), len(seq))
    model_of = {i: r for r, i in Tc["meta"][name]["index_of_residue"].items()}
    new = gemmi.Structure()
    new.add_model(gemmi.Model("1"))
    chain = new[0].add_chain(gemmi.Chain("A"))
    for i, r in enumerate(res):
        if i in model_of:
            q = chain.add_residue(r)
            q.seqid = gemmi.SeqId(int(model_of[i]), " ")
    new.setup_entities()
    f = out / "structures" / f"{name}.cif"
    f.parent.mkdir(parents=True, exist_ok=True)
    new.make_mmcif_document().write_file(str(f))
    return f


def model_cif(template, X, path):
    """A generated structure as mmCIF: the atoms of a dumped structure of the cell with the stored coordinates."""
    import gemmi

    st = gemmi.read_structure(str(template))
    for i, a in enumerate(a for ch in st[0] for r in ch for a in r):
        a.pos = gemmi.Position(*map(float, X[i]))
    path.parent.mkdir(parents=True, exist_ok=True)
    st.make_mmcif_document().write_file(str(path))
    return path


def scene_train(D):
    """Generated structures of two states of EF-Tu over their nearest training chains, superposed on domains II-III, in
    the orientation of the nucleotide-free figure of the main text (the swing of domain I in the plane of the page)."""
    from scripts.progress_report import experiment_training_states as TS

    Tr = D["train"]
    Tc = Tr["chains"]
    cmd, rpi = CV.cmd, CV.rpi
    out = rpi.OUT.parent
    CV.reset()
    core_res, el_res = Tc["core_res"], Tc["el_res"]
    core, dom1 = f"resi {core_res[0]}-{core_res[-1]}", f"resi {el_res[0]}-{el_res[-1]}"
    rpi.load(str(model_cif(Tr["template"], Tr["states"]["compact"]["drawn_xyz"], out / "structures" / "eftu_compact.cif")), "ref")
    info = {}
    for k, state in enumerate(TRAIN_VIEWS):
        s = Tr["states"][state]
        obj, cobj = f"m{k}", f"c{k}"
        rpi.load(str(model_cif(Tr["template"], s["drawn_xyz"], out / "structures" / f"eftu_{state}.cif")), obj)
        cmd.remove(f"{obj} and not polymer")
        rpi.fit(f"{obj} and {core}", f"ref and {core}")  # every model in the frame of the compact structure, on domains II-III
        name = s["drawn_nearest"]
        rpi.load(str(chain_cif(name, Tc, out)), cobj)
        cmd.dss(cobj)
        cmap = Tc["kept"][name]
        cr = [r for r in core_res if r in cmap]
        ee = [r for r in el_res if r in cmap]
        P = np.array([cmd.get_coords(f"{cobj} and name CA and resi {r}")[0] for r in cr], float)
        Q = np.array([cmd.get_coords(f"{obj} and name CA and resi {r}")[0] for r in cr], float)
        R, t = TS.kabsch(P, Q)  # the chain onto the core of the structure
        CV.move(cobj, R, t)
        a = np.array([cmd.get_coords(f"{cobj} and name CA and resi {r}")[0] for r in ee], float)
        b = np.array([cmd.get_coords(f"{obj} and name CA and resi {r}")[0] for r in ee], float)
        d = float(np.sqrt(((a - b) ** 2).sum(1).mean()))
        assert abs(d - s["drawn_distance_A"]) < 2e-3, (d, s["drawn_distance_A"])  # the picture is the number
        info[state] = {"chain": name, "distance": d, "model_I": b.tolist(), "chain_I": a.tolist(),
                       "core": rpi.xyz(f"{obj} and name CA and {core}").tolist()}
    cmd.orient("ref and polymer")
    rpi.in_plane(rpi.centroid(f"ref and name CA and {dom1}"), rpi.centroid(f"m0 and name CA and {dom1}"))
    m = np.array(cmd.get_view()[:9]).reshape(3, 3)
    size = size_of("train")
    objs = [(f"m{k}", f"c{k}") for k in range(len(TRAIN_VIEWS))]
    pts = [np.vstack([rpi.xyz(f"{o} and name CA"), rpi.xyz(f"{c} and name CA and {dom1}")]) for o, c in objs]
    need = max(CV.fit_view(m[:, 0], m[:, 1], p, size[0] / size[1], pad=1.5)[1] for p in pts)
    for state, (o, c), p in zip(TRAIN_VIEWS, objs, pts):
        view = CV.fit_view(m[:, 0], m[:, 1], p, size[0] / size[1], height=need)[0]
        CV.shot(f"train_{state}", view, size, under=[(f"{o} and {core}", "cartoon", "sage")], ghost=[(f"{c} and {dom1}", "cartoon", "slate")],
                top=[(f"{o} and {dom1}", "cartoon", "gold")], under_alpha=0.45, ghost_alpha=0.95)
        CV.SHOTS[f"train_{state}"].update(info[state])


SCENES = {"rmsf": scene_rmsf, "kinase": scene_kinase, "train": scene_train}


def render(D, out, only=None):
    doc = out / "renders/render.json"
    CV.SHOTS = json.loads(doc.read_text()) if doc.exists() else {}
    CV.start_pymol(out)
    for name, fn in SCENES.items():
        if only and name not in only:
            continue
        print("scene", name, flush=True)
        fn(D)
        doc.write_text(json.dumps(CV.SHOTS, indent=1))
    from scripts.paper import perfect_look

    perfect_look.uninstall(CV.st)


# ---------------------------------------------------------------------------------------------------------------------
# the figure


def setup():
    """The style of the SI teaching figures (``sampling_pedagogy.setup``) with the text set by LaTeX."""
    plt = SP.setup()
    from matplotlib import _type1font
    from matplotlib.backend_bases import RendererBase

    # matplotlib 3.11.0: path effects on LaTeX text call _draw_text_as_path without ``mtext``, and the subset of a Type 1
    # font maps code 0 to .notdef, which drops the minus of cmsy (the guards of prx_figures/evals/combined_evaluations.py)
    if not getattr(RendererBase._draw_text_as_path, "_guarded", False):
        orig = RendererBase._draw_text_as_path

        def draw_text_as_path(self, gc, x, y, s, prop, angle, ismath, mtext=None):
            return orig(self, gc, x, y, s, prop, angle, ismath, mtext)

        draw_text_as_path._guarded = True
        RendererBase._draw_text_as_path = draw_text_as_path
        subset = _type1font.Type1Font.subset

        def subset_keeping_code0(self, characters, name_prefix):
            if 0 in characters and self.prop["Encoding"].get(0, ".notdef") != ".notdef":
                return self
            return subset(self, characters, name_prefix)

        _type1font.Type1Font.subset = subset_keeping_code0
    plt.rcParams.update({"text.usetex": True, "font.family": "serif", "font.serif": ["Computer Modern Roman"],
                         "text.latex.preamble": r"\usepackage{amsmath,amssymb,bm}"})
    return plt


class Page(SP.Page):
    """The page of ``sampling_pedagogy`` (inches from the bottom-left corner) with text helpers; renders keep their pixels."""

    def letter(self, x, y, s, title=""):
        self.fig.text(x / W, y / self.H, rf"\textbf{{{s}}}", fontsize=FS["letter"], va="baseline", ha="left", color=INK)

    def text(self, x, y, s, **kw):
        kw = {"fontsize": FS["note"], "color": INK, "ha": "left", "va": "baseline", **kw}
        return self.fig.text(x / W, y / self.H, s, **kw)

    def width(self, s, **kw):
        t = self.text(0, 0, s, **kw)
        w = t.get_window_extent(self.fig.canvas.get_renderer()).width / self.fig.dpi
        t.remove()
        return w

    def fit(self, x, y, s, room, sizes=(FS["label"], 10.0, 9.6, 9.4), **kw):
        """A formula at the largest of ``sizes`` at which it is no wider than ``room``."""
        fs = next((f for f in sizes if self.width(s, fontsize=f) <= room), sizes[-1])
        self.text(x, y, s, fontsize=fs, **kw)
        return fs

    def mark(self, x, y, **kw):
        from matplotlib.lines import Line2D

        self.fig.add_artist(Line2D([x / W] if np.isscalar(x) else [v / W for v in x], [(y + 0.045) / self.H] * (1 if np.isscalar(x) else len(x)), **kw))

    def save(self, path):
        import pymupdf

        from scripts.paper.prx_figures.evals import truetype_fonts

        self.fig.savefig(path, dpi=DPI)  # the renders are embedded at their own resolution
        truetype_fonts.fix(str(path))  # as SP.Page.save: any CFF font declared as TrueType is converted for the viewer of Overleaf
        pymupdf.open(path)[0].get_pixmap(dpi=170).save(path.with_suffix(".png"))  # the preview is the PDF as a viewer draws it


def show(pg, x, y, w, h, shot, frame=False):
    """``cv_definitions.show`` with the render embedded pixel for pixel (resampling leaves a hairline at an edge)."""
    ax = CV.show(pg, x, y, w, h, shot, frame=frame)
    ax.images[0].set_interpolation("none")
    return ax


def arrow(ax, p, q, color, lw=1.0, ms=6.0, z=7, outline=1.2):
    """A thin arrow over a white outline, in the pixel coordinates of a render."""
    from matplotlib.patches import FancyArrowPatch

    for col, w_, zz in ((("white", lw + outline, z),) if outline else ()) + ((color, lw, z + 1),):
        ax.add_patch(FancyArrowPatch(tuple(p), tuple(q), arrowstyle="-|>", mutation_scale=ms, color=col, lw=w_, shrinkA=0, shrinkB=0,
                                     joinstyle="miter", capstyle="butt", zorder=zz))


def line(ax, p, q, color, lw, z=5, outline=1.4, **kw):
    ax.plot([p[0], q[0]], [p[1], q[1]], color="white", lw=lw + outline, solid_capstyle="round", zorder=z)
    ax.plot([p[0], q[0]], [p[1], q[1]], color=color, lw=lw, solid_capstyle="round", zorder=z + 1, **kw)


def oriented(N, Dn):
    """The leading components of the network and of the model over the 53 atoms, signed along the crystal change."""
    dh = Dn["element"]["d_hat"]
    e = N["net15"]["pc1"] * np.sign(N["net15"]["pc1"] @ dh)
    v = N["model_pc1"] * np.sign(N["model_pc1"] @ e)
    return v.reshape(-1, 3), e.reshape(-1, 3)


def fig_experiment(plt, D, S, out):
    from matplotlib.patches import Circle

    Sr, Dn, N, Tr = D["src"], D["dir"], D["net"], D["train"]
    el = Dn["element"]
    P = printed(D)
    H = 6.96
    pg = Page(plt, H)
    proj, leader = CV.proj, CV.leader
    csrc = Sr["resn"] + SRC_OFFSET

    # ---- A: the RMSF of a C-alpha atom in the frame of the core
    yT = H - 0.27
    pg.letter(0.10, yT, "A")
    pg.text(0.40, yT, r"$\mathrm{RMSF}_a^2=\sum_n W_n\,\Vert\mathbf{x}_a^{(n)}-\bar{\mathbf{x}}_a\Vert^2\big/\sum_n W_n"
                      r"=\sum_n W_n\,\Vert\mathbf{x}_a^{(n)}\Vert^2\big/\sum_n W_n-\Vert\bar{\mathbf{x}}_a\Vert^2$", fontsize=FS["label"])
    pg.text(6.40, yT, "Src", ha="right")
    sh, shz = S["rmsf_whole"], S["rmsf_zoom"]
    ww, wh = SLOT["rmsf_whole"]
    zw, zh = SLOT["rmsf_zoom"]
    yA = yT - 0.14 - wh
    ax = show(pg, 0.10, yA, ww, wh, sh)
    Wp, Hp = sh["size"]
    ia, picks = sh["atom"], sh["picks"]
    pc, pa = proj(sh, Sr["centroid"])[0], proj(sh, Sr["xa"][ia])[0]  # the lever arm is measured in 2SRC
    line(ax, pc, pa, INK, LW["thin"])
    ax.plot(*pc, "o", ms=6.4, mfc="white", mec=INK, mew=1.2, zorder=8)
    ax.plot(*pc, "o", ms=1.9, mfc=INK, mec=INK, zorder=9)
    mid = pc + 0.52 * (pa - pc)
    ax.text(*mid, r"$\ell_a$", fontsize=FS["label"], ha="center", va="center", color=INK, zorder=10,
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.9))
    core_px = proj(sh, Sr["C"][picks[0]][Sr["core"]])
    leader(ax, "core", CV.nearest(core_px, (0.22 * Wp, 0.30 * Hp)), (0.01 * Wp, 0.05 * Hp), ha="left", color=SAGE_D, shrink=1.0)
    CV.dashed_box(ax, sh["box"])
    xz = 0.10 + ww + 0.22
    axz = show(pg, xz, yA + wh - zh, zw, zh, shz, frame=True)
    CV.link(pg, ax, sh["box"], axz, "right")
    k = CV.scale_of(shz)
    cloud = proj(shz, Sr["C"][:, ia])
    pm = proj(shz, Sr["mean"][ia])[0]
    axz.plot(cloud[:, 0], cloud[:, 1], "o", ms=1.7, mfc=GOLD_D, mec="none", alpha=0.40, zorder=4)
    some = proj(shz, Sr["C"][picks][:, ia])
    for q in some:
        axz.plot([pm[0], q[0]], [pm[1], q[1]], color=INK, lw=LW["vec"], solid_capstyle="round", zorder=5)
    axz.plot(some[:, 0], some[:, 1], "o", ms=3.9, mfc=GOLD, mec=INK, mew=0.6, zorder=6)
    axz.add_patch(Circle(pm, Sr["rmsf"][ia] * k, fill=False, ec=INK, lw=LW["thin"], ls=(0, (4, 2)), zorder=7))
    axz.plot(*pm, "o", ms=5.6, mfc="white", mec=INK, mew=1.2, zorder=8)
    yk = yA + wh - zh - 0.21
    pg.mark(xz + 0.07, yk, ls="", marker="o", ms=3.9, mfc=GOLD, mec=INK, mew=0.6)
    pg.text(xz + 0.16, yk, r"$\mathbf{x}_a^{(n)}$")
    pg.mark(xz + 0.70, yk, ls="", marker="o", ms=5.6, mfc="white", mec=INK, mew=1.2)
    pg.text(xz + 0.80, yk, r"$\bar{\mathbf{x}}_a$")
    pg.mark((xz + 0.02, xz + 0.24), yk - 0.22, color=INK, lw=LW["thin"], ls=(0, (4, 2)))
    pg.text(xz + 0.31, yk - 0.22, r"$\mathrm{RMSF}_a$")
    # the profiles along the chain: crystal displacement and lever arm above, RMSF below
    ok = Sr["ok"]
    x0p, wp = 4.42, 1.96
    y_hi, h_hi, h_lo, gap = yT - 0.60 - 0.58, 0.58, 0.54, 0.12
    a_hi = pg.ax(x0p, y_hi, wp, h_hi)
    a_lo = pg.ax(x0p, y_hi - gap - h_lo, wp, h_lo)
    res = csrc.astype(float)
    spans = [(int(a) + SRC_OFFSET, int(b) + SRC_OFFSET) for a, b in Sr["cfg"]["measure"]]
    for a_ in (a_hi, a_lo):
        for lo, hi in spans:
            a_.axvspan(lo - 0.5, hi + 0.5, color=GOLD, alpha=0.28, lw=0, zorder=0)
        a_.set_xlim(res[ok].min() - 2, res[ok].max() + 2)
        a_.set_xticks([100, 200, 300, 400, 500])
        a_.tick_params(pad=2)
    a_hi.plot(res, np.where(ok, Sr["lever"], np.nan), color=GREY, lw=LW["thin"], zorder=2)
    a_hi.plot(res, np.where(ok, Sr["disp"], np.nan), color=SLATE_D, lw=LW["line"], zorder=3)
    a_hi.set_ylim(0, 150)
    a_hi.set_yticks([0, 50, 100])
    a_hi.set_xticklabels([])
    a_hi.set_ylabel(r"\AA", labelpad=2)
    a_lo.plot(res, np.where(ok, Sr["rmsf"], np.nan), color=GOLD_D, lw=LW["line"], zorder=3)
    a_lo.set_ylim(0, 3.4)
    a_lo.set_yticks([0, 1, 2])
    a_lo.set_ylabel(r"\AA", labelpad=6.6)
    a_lo.set_xlabel(r"$a$", labelpad=1)
    a_hi.text(0.985, 0.97, r"$\Delta_a$", transform=a_hi.transAxes, ha="right", va="top", fontsize=FS["label"], color=SLATE_D)
    a_hi.text(0.985, 0.70, rf"$\ell_a$,\ \ $\rho={P['A']['rho_lever_all']}$ ({P['A']['rho_lever_element']})", transform=a_hi.transAxes, ha="right", va="top",
              fontsize=FS["note"], color="#5f5f5f")
    a_lo.text(0.985, 0.97, rf"$\mathrm{{RMSF}}_a$,\ \ $\rho={P['A']['rho_rmsf_all']}$ ({P['A']['rho_rmsf_element']})", transform=a_lo.transAxes, ha="right", va="top",
              fontsize=FS["note"], color=GOLD_D)
    # the domains of c-Src over the profiles (cell_figures.SRC_DOMAINS)
    for name, lo, hi in (("SH3", 82, 142), ("SH2", 148, 245), ("kinase", 267, 520)):
        lo_ = max(lo, res[ok].min())
        a_hi.plot([lo_, hi], [1.10, 1.10], transform=a_hi.get_xaxis_transform(), color="0.45", lw=2.6, solid_capstyle="butt", clip_on=False)
        a_hi.text((lo_ + hi) / 2, 1.17, name, transform=a_hi.get_xaxis_transform(), ha="center", va="bottom", fontsize=FS["note"])
    yA_bot = y_hi - gap - h_lo - 0.36

    # ---- B: the share of the variance along the crystal change
    yB = min(yA, yA_bot) - 0.30
    kw_, kh_ = SLOT["kinase"]
    y0 = yB - 0.14 - kh_
    pg.letter(0.10, yB, "B")
    pg.text(0.40, yB, r"$f_D=\mathrm{Var}_n\bigl[\bm{\delta}^{(n)}\!\cdot\hat{\mathbf{D}}\bigr]\big/\sum_q\mathrm{Var}_n\bigl[\delta_q^{(n)}\bigr]$", fontsize=FS["label"])
    shb = S["kinase_change"]
    axb = show(pg, 0.10, y0, kw_, kh_, shb)
    Wp, Hp = shb["size"]
    meas = Sr["meas"]
    a2, b1 = proj(shb, Sr["xa"][meas]), proj(shb, Sr["xb"][meas])
    for u, v in zip(a2, b1):
        if np.linalg.norm(v - u) > 2.0 * CV.scale_of(shb):  # displacements below 2 A in the page are left out of the drawing
            arrow(axb, u, v, INK, lw=LW["vec"], ms=5.0, outline=0)
    far = int(np.argmax(np.linalg.norm(b1 - a2, axis=1)))
    leader(axb, r"$\mathbf{D}$", (a2[far] + b1[far]) / 2, (0.98 * Wp, 0.07 * Hp), ha="right", fontsize=FS["label"], shrink=1.0)
    leader(axb, "2SRC", CV.nearest(a2, (0.10 * Wp, 0.45 * Hp)), (0.01 * Wp, 0.60 * Hp), ha="left", color=SLATE_D, shrink=1.5)
    leader(axb, "1Y57", b1[far], (0.99 * Wp, 0.40 * Hp), ha="right", color="#44557f", shrink=2.5)
    # the fluctuation of the stored structures along the crystal change and along random directions
    xh, wh_ = 1.86, 1.12
    axh = pg.ax(xh, y0 + 1.10, wh_, 0.64)
    lim, bins = PROJ_BINS[-1], PROJ_BINS
    axh.stairs(el["proj_random_density"], bins, fill=True, fc="#cfcfcf", ec="#8a8a8a", lw=LW["thin"], zorder=2)  # pooled over the random directions
    axh.hist(el["proj_D"], bins, density=True, histtype="stepfilled", fc=GOLD, ec=GOLD_D, lw=LW["thin"], alpha=0.85, zorder=3)
    axh.set_xlim(-lim, lim)
    axh.set_yticks([])
    axh.spines["left"].set_visible(False)
    axh.set_xticks([-2, 0, 2])
    axh.tick_params(pad=2)
    axh.set_xlabel(r"$(\bm{\delta}-\bar{\bm{\delta}})\cdot\hat{\mathbf{u}}$ (\AA)", labelpad=2.5)
    top = axh.get_ylim()[1]
    axh.annotate(r"$\hat{\mathbf{u}}$", xy=(0.22, 0.80 * top), xytext=(1.25, 0.90 * top), fontsize=FS["label"], ha="left", va="center", color="#5f5f5f",
                 arrowprops=dict(arrowstyle="-", color=LEAD, lw=LW["lead"], shrinkA=1.5, shrinkB=1.0))
    axh.annotate(r"$\hat{\mathbf{D}}$", xy=(-1.0, 0.13 * top), xytext=(-2.2, 0.52 * top), fontsize=FS["label"], ha="left", va="center", color=GOLD_D,
                 arrowprops=dict(arrowstyle="-", color=LEAD, lw=LW["lead"], shrinkA=1.5, shrinkB=1.0))
    axs = pg.ax(xh, y0 + 0.27, wh_, 0.24)
    sr = 100 * el["share_random"]
    axs.hist(sr, np.logspace(-1.0, 0.5, 31), histtype="stepfilled", fc="#cfcfcf", ec="#8a8a8a", lw=LW["thin"], zorder=2)
    axs.axvline(100 * el["one_over_m"], color=INK, lw=LW["thin"], ls=(0, (4, 2)), zorder=4)
    ys = 0.5 * axs.get_ylim()[1]
    axs.plot(100 * el["f_D"], ys, "o", ms=5.6, mfc=GOLD, mec=INK, mew=0.8, zorder=5, clip_on=False)
    axs.set_xscale("log")
    axs.set_xlim(0.1, 20)
    axs.set_xticks([0.1, 1, 10], ["0.1", "1", "10"])
    axs.set_yticks([])
    axs.spines["left"].set_visible(False)
    axs.tick_params(pad=2)
    axs.set_xlabel(r"$f_{\hat{\mathbf{u}}}$ (\%)", labelpad=1)
    axs.annotate(r"$1/m$", xy=(100 * el["one_over_m"], 1.95 * ys), xytext=(1.25, 2.45 * ys), fontsize=FS["note"], ha="left", va="center", annotation_clip=False,
                 arrowprops=dict(arrowstyle="-", color=LEAD, lw=LW["lead"], shrinkA=1.0, shrinkB=0.5))
    axs.text(1.45 * 100 * el["f_D"], ys, r"$f_D$", fontsize=FS["note"], ha="left", va="center", color=GOLD_D)

    # ---- C: the anisotropic network model of 2SRC
    xC = 3.14
    pg.letter(xC, yB, "C")
    fs_c = pg.fit(xC + 0.30, yB, r"$U_{\mathrm{net}}=\tfrac{k}{2}\sum_{r_{ab}^{0}<r_c}(r_{ab}-r_{ab}^{0})^2,\;\mathrm{Cov}[\mathbf{x}_a,\mathbf{x}_b]\propto\mathbf{H}^{+}_{ab}$",
           6.42 - xC - 0.30)
    shc = S["kinase_net"]
    axc = show(pg, xC, y0, kw_, kh_, shc)
    Wp, Hp = shc["size"]
    x_net = Sr["xa"][N["idx"]]
    pn = proj(shc, x_net)
    v, e = oriented(N, Dn)
    kc = CV.scale_of(shc)
    # the springs of one atom: the atom of the C-lobe whose sphere of radius r_c lies in the view, under the element
    js = int(np.argmin(np.linalg.norm(pn - np.array([0.50 * Wp, Hp - 1.10 * R_C * kc]), axis=1)))
    for b in np.flatnonzero(N["contacts"][js]):
        axc.plot([pn[js, 0], pn[b, 0]], [pn[js, 1], pn[b, 1]], color="#7d7d7d", lw=LW["lead"], solid_capstyle="round", zorder=3)
    axc.plot(pn[N["contacts"][js], 0], pn[N["contacts"][js], 1], "o", ms=1.9, mfc="#7d7d7d", mec="none", zorder=4)
    axc.add_patch(Circle(pn[js], R_C * kc, fill=False, ec=INK, lw=LW["thin"], ls=(0, (4, 2)), zorder=5, clip_on=False))
    ang = np.radians(-28.0)
    edge = pn[js] + R_C * kc * np.array([np.cos(ang), -np.sin(ang)])
    line(axc, pn[js], edge, INK, LW["vec"], z=5)
    axc.text(*(pn[js] + 0.60 * (edge - pn[js]) + np.array([0, 0.045 * Hp])), r"$r_c$", fontsize=FS["label"], ha="center", va="center", zorder=10,
             bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.85))
    amp = 9.0 / np.linalg.norm(e, axis=1).max()  # the longest arrow of the network spans 9 A
    o = proj(shc, Sr["xa"][meas])
    for vec, col, lw_, ms_, z_ in ((e, SLATE, 2.3, 7.5, 6), (v, GOLD_D, 0.9, 5.0, 8)):  # the thin arrow of the model lies in the wide one of the network
        tip = proj(shc, Sr["xa"][meas] + amp * vec)
        for u, w_ in zip(o, tip):
            if np.linalg.norm(w_ - u) > 1.5 * kc:
                arrow(axc, u, w_, col, lw=lw_, ms=ms_, z=z_, outline=0)
    axc.plot(*pn[js], "o", ms=4.6, mfc="white", mec=INK, mew=1.1, zorder=11)
    ykc = y0 - 0.20
    for x_, col, lw_, ms_, txt in ((xC + 0.05, GOLD_D, 0.9, 5.0, "model"), (xC + 0.80, SLATE, 2.3, 7.5, "network")):
        pg.fig.patches.append(__import__("matplotlib.patches", fromlist=["FancyArrowPatch"]).FancyArrowPatch(
            (x_ / W, (ykc + 0.045) / H), ((x_ + 0.26) / W, (ykc + 0.045) / H), arrowstyle="-|>", mutation_scale=ms_, color=col, lw=lw_,
            transform=pg.fig.transFigure, figure=pg.fig))
        pg.text(x_ + 0.30, ykc, txt)
    # cosines between the leading components and the crystal change; shares of the variance
    xq, wq = 5.42, 0.96
    axq = pg.ax(xq, y0 + 1.05, wq, 0.69)
    act = N["parts"]["activation_segment"]
    rows = [(r"$\mathbf{v}\!\cdot\!\mathbf{e}$", N["net15"]["model_pc1_overlap_network_pc1"], act["model_pc1_overlap_network_pc1"]),
            (r"$\mathbf{v}\!\cdot\!\hat{\mathbf{D}}$", float(el["pc_overlap_with_D"][0]), act["model_pc1_overlap_with_D"]),
            (r"$\mathbf{e}\!\cdot\!\hat{\mathbf{D}}$", N["net15"]["pc1_overlap_with_D"], act["network_pc1_overlap_with_D"])]
    for i, (lab, c53, cact) in enumerate(rows):
        y_ = len(rows) - 1 - i
        axq.plot([0, 1], [y_, y_], color="0.85", lw=0.7, zorder=1)
        axq.plot(cact, y_, "o", ms=5.4, mfc="white", mec=INK, mew=1.1, zorder=3)
        axq.plot(c53, y_, "o", ms=5.4, mfc=INK, mec=INK, mew=1.1, zorder=4)
    axq.set_xlim(0, 1.04)
    axq.set_ylim(-0.6, len(rows) - 0.4)
    axq.set_yticks(range(len(rows))[::-1], [r[0] for r in rows], fontsize=FS["label"])
    axq.tick_params(axis="y", length=0, pad=3)
    axq.spines["left"].set_visible(False)
    axq.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
    axq.tick_params(axis="x", pad=2)
    axq.set_xlabel(r"$|\cos|$", labelpad=1)
    axf = pg.ax(xq, y0 + 0.27, wq, 0.38)
    shares = [(r"$f_D$", el["f_D"], N["net15"]["f_D"], N["net12"]["f_D"]),
              (r"$f_1$", float(N["model_pc_share"][0]), float(N["net15"]["pc_share"][0]), float(N["net12"]["pc_share"][0]))]
    for i, (lab, fm, f15, f12) in enumerate(shares):
        y_ = len(shares) - 1 - i
        axf.plot([0.3, 60], [y_, y_], color="0.85", lw=0.7, zorder=1)
        axf.plot(100 * f12, y_, "o", ms=5.4, mfc="white", mec=SLATE_D, mew=1.1, zorder=3)
        axf.plot(100 * f15, y_, "o", ms=5.4, mfc=SLATE, mec=SLATE_D, mew=1.1, zorder=4)
        axf.plot(100 * fm, y_, "o", ms=5.4, mfc=GOLD, mec=GOLD_D, mew=1.1, zorder=5)
    axf.axvline(100 * el["one_over_m"], color=INK, lw=LW["thin"], ls=(0, (4, 2)), zorder=2)
    axf.set_xscale("log")
    axf.set_xlim(0.4, 45)
    axf.set_ylim(-0.6, len(shares) - 0.4)
    axf.set_xticks([1, 10], ["1", "10"])
    axf.set_yticks(range(len(shares))[::-1], [r[0] for r in shares], fontsize=FS["label"])
    axf.tick_params(axis="y", length=0, pad=3)
    axf.tick_params(axis="x", pad=2)
    axf.spines["left"].set_visible(False)
    axf.set_xlabel(r"\%", labelpad=1)

    # ---- D: the distance of a state to the training set
    yD = y0 - 0.20 - 0.36
    pg.letter(0.10, yD, "D")
    pg.text(0.40, yD, r"$d_{\mathrm{train}}=\operatorname{median}_n\,\min_{c\in\mathcal{C}}\,\mathrm{RMSD}^{c}_{\mathrm{I}\mid\mathrm{II\text{--}III}}\bigl(\mathbf{x}^{(n)}\bigr)$",
            fontsize=FS["label"])
    pg.text(6.40, yD, "EF-Tu", ha="right")
    tw, th = SLOT["train"]
    yv = yD - 0.14 - th
    tag = {"compact": "compact", "half_open": "half-open", "open": "open"}
    for i, state in enumerate(TRAIN_VIEWS):
        sht = S[f"train_{state}"]
        x0 = 0.10 + i * (tw + 0.10)
        axt = show(pg, x0, yv, tw, th, sht)
        Wp, Hp = sht["size"]
        pcn, pmd, pco = (proj(sht, np.array(sht[k_])) for k_ in ("chain_I", "model_I", "core"))
        gapv = np.linalg.norm(pcn - pmd, axis=1)
        far = int(np.argmax(gapv + 0.35 * (pcn[:, 0] - pcn[:, 0].mean())))
        leader(axt, sht["chain"].split("_")[0], pcn[far], (0.99 * Wp, 0.06 * Hp), ha="right", color=SLATE_D, shrink=1.5)
        if i == 0:
            leader(axt, "I", CV.nearest(pmd, (0.75 * Wp, 0.92 * Hp)), (0.97 * Wp, 0.97 * Hp), ha="right", color=GOLD_D, fontsize=FS["label"], shrink=1.5)
            leader(axt, "II–III", CV.nearest(pco, (0.08 * Wp, 0.80 * Hp)), (0.01 * Wp, 0.97 * Hp), ha="left", color=SAGE_D, fontsize=FS["label"], shrink=1.5)
        pg.text(x0 + tw / 2, yv - 0.17, tag[state], ha="center")
    order = ["compact", "half_open", "open"]
    cls = lambda d: "memorized" if d <= THRESHOLDS[0] else ("seen" if d <= THRESHOLDS[1] else "new")  # noqa: E731
    xd, wd = 3.98, 1.74
    axd = pg.ax(xd, yv + 0.22, wd, 1.02)
    xmax = 12.0
    axd.axvspan(0, THRESHOLDS[0], color=SLATE, alpha=0.16, lw=0, zorder=0)
    axd.axvspan(THRESHOLDS[0], THRESHOLDS[1], color=SLATE, alpha=0.07, lw=0, zorder=0)
    rng = np.random.default_rng(3)
    for i, state in enumerate(order):
        s = Tr["states"][state]
        y_ = len(order) - 1 - i
        b = s["best"]
        jit = rng.uniform(-0.30, 0.30, len(b)) if len(b) > 12 else np.linspace(-0.18, 0.18, len(b))
        axd.plot(np.minimum(b, xmax), y_ + jit, "o", ms=2.3, mfc="#767676", mec="none", alpha=0.75 if len(b) > 100 else 1.0, zorder=3)
        if state in TRAIN_VIEWS:
            kdr = int(np.flatnonzero(s["rows"] == s["drawn_row"])[0])
            axd.plot(b[kdr], y_ + jit[kdr], "o", ms=5.6, mfc="none", mec=GOLD_D, mew=1.3, zorder=6)
        med = s["summary"]["median_A"]
        axd.plot([med, med], [y_ - 0.42, y_ + 0.42], color=INK, lw=1.8, solid_capstyle="butt", zorder=5)
        axd.text(1.03, y_, cls(med), transform=axd.get_yaxis_transform(), ha="left", va="center", fontsize=FS["note"])
    for thr in THRESHOLDS:
        axd.axvline(thr, color=SLATE_D, lw=LW["thin"], ls=(0, (4, 2)), zorder=2)
    axd.set_xlim(0, xmax)
    axd.set_ylim(-0.62, len(order) - 0.38)
    axd.set_yticks(range(len(order))[::-1], [tag[s_] for s_ in order])
    axd.tick_params(axis="y", length=0, pad=4)
    axd.spines["left"].set_visible(False)
    axd.set_xticks([0, 2, 4, 6, 8, 10, 12])
    axd.tick_params(axis="x", pad=2)
    axd.set_xlabel(r"$\min_c\mathrm{RMSD}^{c}$ (\AA)", labelpad=1)
    mh = Tr["states"]["half_open"]["summary"]["median_A"]
    axd.annotate(r"$d_{\mathrm{train}}$", xy=(mh, 1.44), xytext=(mh + 1.5, 2.05), fontsize=FS["label"], ha="left", va="center", annotation_clip=False,
                 arrowprops=dict(arrowstyle="-", color=LEAD, lw=LW["lead"], shrinkA=1.5, shrinkB=0.5), zorder=9)
    pg.save(out / "fig_si_experiment.pdf")
    print("height", H, "bottom of D", round(yv - 0.17, 2), "bottom of the plot of D", round(yv + 0.22 - 0.36, 2), "formula size of C", fs_c, flush=True)


def compose(D, out):
    plt = setup()
    S = json.loads((out / "renders/render.json").read_text())
    fig_experiment(plt, D, S, out)
    print("wrote", out / "fig_si_experiment.pdf", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--stage", nargs="+", default=["compute", "render", "compose"], choices=["compute", "render", "compose"])
    ap.add_argument("--only", nargs="*", default=None, help="scenes to render (default: all)")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    data = a.out / "data.pkl"
    if "compute" in a.stage or not data.is_file():
        t0 = time.time()
        D = calc_all()
        data.write_bytes(pickle.dumps(D))
        (a.out / "numbers.json").write_text(json.dumps(jsonable(numbers(D)), indent=1, ensure_ascii=False))
        print("wrote", a.out / "numbers.json", f"({time.time() - t0:.0f} s)")
        print(json.dumps(jsonable(printed(D)), indent=1, ensure_ascii=False))
    else:
        D = pickle.loads(data.read_bytes())
    if "render" in a.stage:
        render(D, a.out, a.only)
    if "compose" in a.stage:
        compose(D, a.out)


if __name__ == "__main__":
    main()
