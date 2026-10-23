"""3HVC (current entry) against 2P5A (obsoleted 30 Jun 2009, which our lipid-site CV reference was built from): protein
C-alpha RMSD after superposition, the position of each 4-FPP (GG5) copy, and the Trp197 side-chain rotamer.

    python -m scripts.progress_report.xtal_3hvc_vs_2p5a
Writes outputs/analysis/experiment_check/xtal_3hvc_vs_2p5a.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import gemmi
import numpy as np

_REPO = Path(__file__).resolve().parents[2]
NEW = _REPO / "outputs/analysis/experiment_check/refs/3HVC.cif"
OLD = _REPO / "cache/twosite/2P5A.cif"
OUT = _REPO / "outputs/analysis/experiment_check/xtal_3hvc_vs_2p5a.json"


def kabsch(P: np.ndarray, Q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pc, qc = P.mean(0), Q.mean(0)
    U, _s, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, qc - R @ pc


def load(path: Path) -> tuple[dict, list]:
    st = gemmi.read_structure(str(path))
    st.remove_alternative_conformations()
    ca, lig = {}, []
    model = st[0]
    for ch in model:
        for r in ch:
            if r.name == "GG5":
                lig.append({"chain": ch.name, "seq": r.seqid.num,
                            "xyz": np.array([a.pos.tolist() for a in r if a.element.name != "H"]),
                            "names": [a.name for a in r if a.element.name != "H"]})
            elif ch.name == "A" and r.find_atom("CA", "*") is not None and gemmi.find_tabulated_residue(r.name) \
                    and gemmi.find_tabulated_residue(r.name).is_amino_acid():
                ca[r.seqid.num] = {"CA": np.array(r["CA"][0].pos.tolist()),
                                   "atoms": {a.name: np.array(a.pos.tolist()) for a in r}}
    return ca, lig


def chi1(atoms: dict) -> float | None:
    try:
        p = [atoms[n] for n in ("N", "CA", "CB", "CG")]
    except KeyError:
        return None
    b0, b1, b2 = p[0] - p[1], p[2] - p[1], p[3] - p[2]
    b1n = b1 / np.linalg.norm(b1)
    v, w = b0 - (b0 @ b1n) * b1n, b2 - (b2 @ b1n) * b1n
    return float(np.degrees(np.arctan2(np.cross(b1n, v) @ w, v @ w)))


def main() -> None:
    new_ca, new_lig = load(NEW)
    old_ca, old_lig = load(OLD)
    common = sorted(set(new_ca) & set(old_ca))
    P = np.array([old_ca[k]["CA"] for k in common])
    Q = np.array([new_ca[k]["CA"] for k in common])
    R, t = kabsch(P, Q)
    rmsd = float(np.sqrt((((P @ R.T + t) - Q) ** 2).sum(1).mean()))
    per_res = np.linalg.norm((P @ R.T + t) - Q, axis=1)
    out = {"n_ca_common": len(common), "ca_rmsd_A": rmsd, "ca_max_A": float(per_res.max()),
           "ca_max_residue": int(common[int(per_res.argmax())]),
           "trp197_chi1_deg": {"3HVC": chi1(new_ca.get(197, {}).get("atoms", {})),
                               "2P5A": chi1(old_ca.get(197, {}).get("atoms", {}))},
           "ligands": []}
    for ln in new_lig:
        cen_new = ln["xyz"].mean(0)
        best = None
        for lo in old_lig:
            cen_old = lo["xyz"].mean(0) @ R.T + t
            d = float(np.linalg.norm(cen_new - cen_old))
            if best is None or d < best[0]:
                best = (d, lo)
        rec = {"3HVC_chain": ln["chain"], "3HVC_seq": ln["seq"], "n_atoms": len(ln["names"])}
        if best is not None:
            lo = best[1]
            common_names = [n for n in ln["names"] if n in lo["names"]]
            a = np.array([ln["xyz"][ln["names"].index(n)] for n in common_names])
            b = np.array([lo["xyz"][lo["names"].index(n)] for n in common_names]) @ R.T + t
            rec.update({"2P5A_chain": lo["chain"], "2P5A_seq": lo["seq"], "centroid_shift_A": best[0],
                        "ligand_rmsd_A_same_names": float(np.sqrt(((a - b) ** 2).sum(1).mean())) if len(a) else None})
        # which site: distance of the ligand centroid to Trp197 and Met109 C-alpha (lipid pocket vs ATP site)
        for nm, res in (("d_trp197_CA_A", 197), ("d_met109_CA_A", 109)):
            rec[nm] = float(np.linalg.norm(cen_new - new_ca[res]["CA"])) if res in new_ca else None
        out["ligands"].append(rec)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
