"""Structural features of the chignolin walker structures kept on disk (10 Nov 2026): the hydrogen bonds, turn dihedrals
and side-chain arrangement that the MD literature uses to define the native and the misfolded hairpin, compactness,
and stereochemical checks (peptide omega, C-alpha chirality, closest non-bonded contact).

    PYTHONPATH=. nice pixi run python scripts/paper/chignolin_states/features.py
"""
import glob, json, re
from pathlib import Path
import numpy as np, pandas as pd, gemmi

HERE = Path(__file__).resolve().parents[3] / "outputs/analysis/chignolin_state2_20261110"  # outputs
ROOT = Path("outputs/ablation_5x11_af3/chignolin")
RING = {"TYR": ["CG", "CD1", "CD2", "CE1", "CE2", "CZ"], "TRP": ["CD2", "CE2", "CE3", "CZ2", "CZ3", "CH2"]}


def dih(p0, p1, p2, p3):
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    b1n = b1 / np.linalg.norm(b1); v = b0 - (b0 @ b1n) * b1n; w = b2 - (b2 @ b1n) * b1n
    return float(np.degrees(np.arctan2(np.cross(b1n, v) @ w, v @ w)))


def kabsch(A, B):
    A = A - A.mean(0); B = B - B.mean(0); U, S, Vt = np.linalg.svd(A.T @ B); d = np.sign(np.linalg.det(U @ Vt))
    return float(np.sqrt(((A @ (U @ np.diag([1, 1, d]) @ Vt) - B) ** 2).sum() / len(A)))


def feats(f, ref=None):
    st = gemmi.read_structure(f)
    R = [r for r in st[0][0]]
    if len(R) != 10:
        return None
    at = lambda i, n: (lambda a: None if a is None else np.array([a.pos.x, a.pos.y, a.pos.z]))(R[i].find_atom(n, "*"))
    N = [at(i, "N") for i in range(10)]; CA = np.array([at(i, "CA") for i in range(10)]); C = [at(i, "C") for i in range(10)]; O = [at(i, "O") for i in range(10)]
    d = lambda a, b: float(np.linalg.norm(a - b))
    out = {"N3_O8": d(N[2], O[7]), "N3_O7": d(N[2], O[6]), "O1_N10": d(O[0], N[9]), "O1_N9": d(O[0], N[8]), "O3_N6": d(O[2], N[5]),
           "O3_N7": d(O[2], N[6]), "O3_N8": d(O[2], N[7])}
    og6, og8 = at(5, "OG1"), at(7, "OG1")
    out["OG6_OG8"] = d(og6, og8) if og6 is not None and og8 is not None else np.nan
    for i in range(2, 8):
        out[f"phi{i+1}"] = dih(C[i - 1], N[i], CA[i], C[i]); out[f"psi{i+1}"] = dih(N[i], CA[i], C[i], N[i + 1])
    out["omega_max_dev"] = max(abs(abs(dih(CA[i], C[i], N[i + 1], CA[i + 1])) - 180) for i in range(9))
    out["n_cis"] = sum(abs(dih(CA[i], C[i], N[i + 1], CA[i + 1])) < 90 for i in range(9))
    chir = []
    for i in range(10):
        cb = at(i, "CB")
        if cb is not None:
            chir.append(float(np.dot(np.cross(N[i] - CA[i], C[i] - CA[i]), cb - CA[i])))  # > 0 for L residues
    out["n_D"] = int(sum(c < 0 for c in chir))
    ty = np.mean([at(1, n) for n in RING["TYR"]], axis=0); tr = np.mean([at(8, n) for n in RING["TRP"]], axis=0)
    out["ring_dist"] = d(ty, tr)
    # side of the hairpin: sign of the CA->CB direction of Tyr2 and Trp9 along the normal of the plane through the strands
    nrm = np.cross(CA[2] - CA[1], CA[8] - CA[1]); nrm /= np.linalg.norm(nrm)
    out["same_side"] = float(np.sign((at(1, "CB") - CA[1]) @ nrm) == np.sign((at(8, "CB") - CA[8]) @ nrm))
    out["e2e_ca"] = d(CA[0], CA[9]); out["rg_ca"] = float(np.sqrt(((CA - CA.mean(0)) ** 2).sum(1).mean()))
    heavy = [(i, a.name, np.array([a.pos.x, a.pos.y, a.pos.z])) for i, r in enumerate(R) for a in r if a.element.name != "H"]
    P = np.array([h[2] for h in heavy]); ri = np.array([h[0] for h in heavy])
    D = np.linalg.norm(P[:, None] - P[None], axis=-1); far = np.abs(ri[:, None] - ri[None]) >= 2
    out["min_contact"] = float(D[far].min())
    out["ca"] = CA
    return out


def region(r):
    if r.N3_O8 < 3.5: return "native"
    if r.N3_O7 < 3.5 and r.N3_O8 > 4.5: return "Gly7-bonded"
    if 4.0 <= r.N3_O7 <= 5.6 and 6.0 <= r.N3_O8 <= 7.5: return "state 2"
    if 4.0 <= r.N3_O8 <= 6.2 and 5.8 <= r.N3_O7 <= 7.2: return "flat land"
    if r.N3_O7 > 9 and r.N3_O8 > 9: return "open"
    return "other"


if __name__ == "__main__":
    ref = feats("outputs/analysis/paper_insets/structures/chignolin_path_b1_frayed_s000.cif")["ca"]
    rows = []
    for m in ("iid", "opes_metad", "opes_explore", "composite_metad", "composite_explore"):
        for f in sorted(glob.glob(str(ROOT / m / "checkpoints" / "step_*" / "structures" / "r000_w*.cif"))):
            x = feats(f)
            if x is None:
                continue
            x["rmsd_native"] = kabsch(x.pop("ca"), ref)
            x["cell"] = m; x["step"] = int(re.search(r"step_0*(\d+)", f).group(1)); x["file"] = f
            rows.append(x)
    D = pd.DataFrame(rows); D["region"] = D.apply(region, axis=1)
    D.to_csv(HERE / "features.csv", index=False)
    print(len(D), "structures;", D.groupby(["cell", "region"]).size().unstack(fill_value=0).to_string())
