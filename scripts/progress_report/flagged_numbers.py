"""Re-measure, on the i.i.d. draws behind Figs. 3 and 4, the structural numbers of the Results text that the 19-20 Oct
figure rebuild did not recompute: the MAP2K1-FZC amine shift between basins 1 and 2 (with the rest of the ligand and
the protein), and the EF-Tu domain-I conformation (domain-I C-alpha RMSD to 1TUI and 1EXM, effector-region positions)
in the three regions of the swing.

Every structure is an i.i.d. draw read from the cell's terminal ensemble (``render_paper_insets.Terminal``); basins
are those of ``outputs/analysis/basin_fes/<target>.json`` (``convergence_basins.basin_of``) and the EF-Tu regions
those of ``basin_fes_by_method.REGIONS``. Large basins are subsampled (seeded); every draw of a small one is used.
Writes ``outputs/analysis/flagged_numbers/flagged_numbers.json``.

    PYTHONPATH=src:. python -m scripts.progress_report.flagged_numbers [--n 400]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.progress_report.basin_fes_by_method import REGIONS, in_region
from scripts.progress_report.convergence_basins import basin_of
from scripts.progress_report.render_paper_insets import (EFTU_DOM, EFTU_EFFECTOR, LIVE, Terminal, _REPO,
                                                         _eftu_crystal, dihedral)

OUT = _REPO / "outputs/analysis/flagged_numbers"
#: MAP2K1 pocket (UniProt; any atom within 4.5 A of FZC in 7XLP), model numbering = UniProt - 35; the
#: aminocyclohexyl ring with its amine (N24) and the ether oxygen (O18) that joins it to the core (as in
#: outputs/analysis/bio_insights/scripts/mek_measure.py).
MEK_POCKET = [74, 75, 76, 78, 82, 95, 96, 97, 115, 118, 127, 141, 143, 144, 145, 146, 149, 150, 153, 194, 195, 197,
              207, 208, 209, 211]
MEK_OFFSET = 35
MEK_RING = ["C19", "C20", "C21", "C22", "C23", "C25", "N24"]
#: EF-Tu model numbering (Thermus = model + 2): the first turn of the effector helix (Thermus 47-50) and the stretch
#: that refolds into the GDP-form beta-hairpin (Thermus 56-63).
EFTU_HELIX_TURN, EFTU_HAIRPIN = (45, 48), (54, 61)
EFTU_OFFSET = 2


def kabsch(P: np.ndarray, Q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rotation R and translation t with P @ R.T + t closest to Q."""
    pc, qc = P.mean(0), Q.mean(0)
    U, _s, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, qc - R @ pc


def fit_all(X: np.ndarray, sel: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Every structure of X (n, atoms, 3) superposed on ``ref`` by the atoms ``sel``."""
    out = np.empty_like(X)
    for i, x in enumerate(X):
        R, t = kabsch(x[sel], ref)
        out[i] = x @ R.T + t
    return out


def q(v, p=(10, 50, 90)) -> list[float]:
    return [round(float(x), 3) for x in np.percentile(v, p)]


def sample(rows: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    return np.sort(rng.choice(rows, n, replace=False)) if len(rows) > n else rows


def mek1(n: int, rng: np.random.Generator) -> dict:
    T = Terminal(LIVE / "mek1/iid")
    B = json.loads((_REPO / "outputs/analysis/basin_fes/mek1.json").read_text())
    lab, _flat = basin_of(T.cv, T.names, B)
    idx = T.atom_index()
    lig_chain = next(c for (c, _r, a) in idx if a == "N24")
    lig = {a: i for (c, _r, a), i in idx.items() if c == lig_chain}
    prot_ca = {r: i for (c, r, a), i in idx.items() if c != lig_chain and a == "CA"}
    pocket = np.array([prot_ca[p - MEK_OFFSET] for p in MEK_POCKET])
    rows = {k: sample(np.flatnonzero(lab == k), n, rng) for k in (1, 2)}
    X = {k: T.coords(r) for k, r in rows.items()}
    ref = X[1][0][pocket]
    for _ in range(2):  # superpose on the pocket, then on the pocket of the basin-1 mean
        X = {k: fit_all(x, pocket, ref) for k, x in X.items()}
        ref = X[1][:, pocket].mean(0)
    core = [a for a in lig if a not in MEK_RING + ["O18"] and not a.startswith("H")]
    resn = sorted(prot_ca)
    ca = np.array([prot_ca[r] for r in resn])
    M = {k: x.mean(0) for k, x in X.items()}
    tors = {k: [dihedral(*(x[lig[a]] for a in ("C17", "O18", "C19", "C20"))) for x in X[k]] for k in X}
    n24 = lig["N24"]
    d_prot = np.linalg.norm(M[2][ca] - M[1][ca], axis=1)
    half = X[1][: len(X[1]) // 2].mean(0), X[1][len(X[1]) // 2:].mean(0)  # noise floor of a basin mean
    d_noise = np.linalg.norm(half[1][ca] - half[0][ca], axis=1)
    pk = np.isin(resn, [p - MEK_OFFSET for p in MEK_POCKET])
    top = np.argsort(d_prot)[::-1][:5]
    return {
        "cell": str(T.cell.relative_to(_REPO)), "n_draws": int(len(lab)),
        "n_basin": {k: int((lab == k).sum()) for k in (1, 2)}, "n_measured": {k: int(len(r)) for k, r in rows.items()},
        "frame": "C-alpha of the 26 pocket residues, onto the basin-1 mean",
        "torsion_C17_O18_C19_C20_deg_q10_50_90": {k: q(np.mod(v, 360)) for k, v in tors.items()},
        "amine_N24_shift_between_basin_means_A": round(float(np.linalg.norm(M[2][n24] - M[1][n24])), 3),
        "amine_N24_basin2_to_basin1_mean_A_q10_50_90": q(np.linalg.norm(X[2][:, n24] - M[1][n24], axis=1)),
        "amine_N24_basin1_to_own_mean_A_q10_50_90": q(np.linalg.norm(X[1][:, n24] - M[1][n24], axis=1)),
        "core_atoms": core,
        "core_max_atom_shift_between_means_A": round(float(max(np.linalg.norm(M[2][lig[a]] - M[1][lig[a]])
                                                               for a in core)), 3),
        "core_rmsd_between_means_A": round(float(np.sqrt(np.mean([np.sum((M[2][lig[a]] - M[1][lig[a]]) ** 2)
                                                                  for a in core]))), 3),
        "protein_ca_max_shift_between_means_A": round(float(d_prot.max()), 3),
        "protein_ca_largest_uniprot": {int(resn[i] + MEK_OFFSET): round(float(d_prot[i]), 3) for i in top},
        "pocket_ca_max_shift_between_means_A": round(float(d_prot[pk].max()), 3),
        "noise_floor_ca_max_between_basin1_halves_A": round(float(d_noise.max()), 3),
    }


def eftu(n: int, rng: np.random.Generator) -> dict:
    T = Terminal(LIVE / "cryptic/iid")
    B = json.loads((_REPO / "outputs/analysis/basin_fes/cryptic.json").read_text())
    xy = np.stack([T.col(B["cv_x"]), T.col(B["cv_y"])], 1)
    idx = T.atom_index()
    ca_model = {r: i for (c, r, a), i in idx.items() if c == "A" and a == "CA"}
    refs = {pid: _eftu_crystal(pid) for pid in ("1EXM", "1TUI")}
    dI = [m for m in range(EFTU_DOM["I"][0], EFTU_DOM["I"][1] + 1) if m in ca_model]
    eff = set(range(EFTU_EFFECTOR[0], EFTU_EFFECTOR[1] + 1))
    out = {"cell": str(T.cell.relative_to(_REPO)), "n_draws": int(len(xy)),
           "domain_I_model": list(EFTU_DOM["I"]), "effector_model": list(EFTU_EFFECTOR),
           "numbering": f"Thermus = model + {EFTU_OFFSET}", "regions": {}}
    for name, r in REGIONS["cryptic"].items():
        rows = np.flatnonzero(in_region(xy, r))
        use = sample(rows, n, rng)
        X = T.coords(use)
        res = {"n_region": int(len(rows)), "n_measured": int(len(use))}
        for pid, ref in refs.items():
            c = [m for m in dI if m in ref and "CA" in ref[m]]
            sel = np.array([ca_model[m] for m in c])
            Q = np.array([ref[m]["CA"] for m in c])
            rmsd = [float(np.sqrt(((x[sel] @ kabsch(x[sel], Q)[0].T + kabsch(x[sel], Q)[1] - Q) ** 2).sum(1).mean()))
                    for x in X]
            res[f"domain_I_ca_rmsd_{pid}_A_q10_50_90"] = q(rmsd)
            res[f"n_ca_domain_I_{pid}"] = len(c)
            if pid == "1EXM":  # effector positions in the frame of the rest of domain I
                core = [m for m in c if m not in eff]
                csel = np.array([ca_model[m] for m in core])
                Qc = np.array([ref[m]["CA"] for m in core])
                per = {}
                for lo, hi in (EFTU_HELIX_TURN, EFTU_HAIRPIN):
                    ms = [m for m in range(lo, hi + 1) if m in ref and "CA" in ref[m]]
                    D = []
                    for x in X:
                        R, t = kabsch(x[csel], Qc)
                        D.append(np.linalg.norm(x[[ca_model[m] for m in ms]] @ R.T + t
                                                - np.array([ref[m]["CA"] for m in ms]), axis=1))
                    D = np.array(D)
                    key = f"thermus_{lo + EFTU_OFFSET}_{hi + EFTU_OFFSET}"
                    per[key] = {"median_per_residue_A": {int(m + EFTU_OFFSET): round(float(v), 2)
                                                         for m, v in zip(ms, np.median(D, 0))},
                                "max_over_residues_A_q10_50_90": q(D.max(1))}
                res["effector_ca_shift_from_1EXM_domainI_frame"] = per
        out["regions"][name] = res
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--n", type=int, default=400, help="draws measured per basin or region (all if fewer)")
    ap.add_argument("--seed", type=int, default=20261020)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    res = {"n_per_set": a.n, "seed": a.seed, "mek1": mek1(a.n, rng), "eftu": eftu(a.n, rng)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "flagged_numbers.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
