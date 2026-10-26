#!/usr/bin/env python
"""Structures at the states and transition states found by ``landscape_states``: for each marked point, the
representative (medoid) of the draws that lie near it on the CV plane, written as mmCIF for the figure insets.

Draws come from the cells' terminal ensembles (every replica-0 draw with its coordinates; ``render_paper_insets.Terminal``),
located by their own stored CVs, so no reweighting is involved: a point on the plane is a set of structures, whatever
the method that produced them. The i.i.d. cell is used when it holds at least MIN_IID draws within R_PICK bins of the
point, otherwise the cell with the most such draws. Among at most N_CAND nearest draws the medoid is the one with the
least summed RMSD to the others over the target's focus atoms after superposing its core atoms (``FOCUS``).

    python -m scripts.paper.path_structures --targets mek1 chignolin

Writes ``outputs/analysis/landscape_states/structures/{target}_{mark}.cif`` and ``{target}_structures.json``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.paper.landscape_states import OUT, log

R_PICK = 2.0  # bins of the analysis grid
MIN_IID = 10
N_CAND = 120
#: Two states whose medoids differ by less than this at every focus atom (largest displacement after superposing the
#: core) are one conformation: the CV separates them without a structural difference, so the later one is marked
#: ``same_as`` the earlier. The largest displacement, not an RMSD: a ring flip or a ligand rotation moves a few atoms
#: by angstroms, which an RMSD over the pocket dilutes (MAP2K1: 3.2 A ring motion, 0.28 A RMSD; 8A3A: a Phe77 flip of
#: 2.5 A under one ligand pose separates two states, a Lys26 side-chain shift of 0.9 A does not).
SAME_A = 1.0
STD = {"ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE", "LEU", "LYS", "MET", "PHE", "PRO", "SER",
       "THR", "TRP", "TYR", "VAL"}
#: Per target, residues (model numbering) whose heavy atoms define the structure compared (focus) and the residues the
#: draws are superposed on (core). "ligand" means every non-standard residue; "near:R" protein residues within R A of it.
FOCUS = {
    "chignolin": dict(focus="all", core="all"),
    "mek1": dict(focus="ligand+near:6", core="near:12"),
    "1a9u": dict(focus="ligand+near:6", core="near:12"),
    "p38_gg5": dict(focus="ligand", core="protein"),
    "p38_sb2_gg5": dict(focus="ligand", core="protein"),
    "p38_apo": dict(focus=(25, 40), core=(110, 300)),
    "kinase": dict(focus=((216, 240), (338, 353)), core=((186, 215), (241, 320), (354, 440))),
    "cryptic": dict(focus="protein_ca", core=((211, 403),)),
    "rnp_8a3a_kyr": dict(focus="ligand+near:6", core="near:12"),
    "rnp_8c3u_t9c": dict(focus="ligand+near:6", core="near:12"),
    "rnp_8cjg_uv3": dict(focus="ligand+near:6", core="near:12"),
}


def _ranges(spec) -> list[tuple[int, int]]:
    if isinstance(spec, tuple) and len(spec) == 2 and all(isinstance(v, int) for v in spec):
        return [spec]
    return [tuple(r) for r in spec]


def atom_sets(term, t: str) -> tuple[np.ndarray, np.ndarray]:
    """Columns of the focus and core atoms (heavy atoms; C-alpha only for 'protein_ca')."""
    idx = term.atom_index()
    keys = list(idx)
    X0 = term.coords([0])[0]
    is_lig = np.array([False] * len(keys))
    resn = {}
    import gemmi

    st = gemmi.read_structure(str(term.template))
    for ch in st[0]:
        for r in ch:
            resn[(ch.name, r.seqid.num)] = r.name
    lig = np.array([resn[(c, n)] not in STD for c, n, _a in keys])
    prot = ~lig
    col = np.array([idx[k] for k in keys])
    ca = np.array([a == "CA" for _c, _n, a in keys]) & prot
    num = np.array([n for _c, n, _a in keys])

    def near(R: float) -> np.ndarray:
        L = X0[col[lig]]
        d = np.min(np.linalg.norm(X0[col][:, None, :] - L[None, :, :], axis=2), axis=1)
        res = {(keys[i][0], keys[i][1]) for i in np.flatnonzero(prot & (d <= R))}
        return np.array([(c, n) in res for c, n, _a in keys]) & prot

    def sel(spec) -> np.ndarray:
        if spec == "all":
            return np.ones(len(keys), dtype=bool)
        if spec == "protein":
            return prot.copy()
        if spec == "protein_ca":
            return ca.copy()
        if spec == "ligand":
            return lig.copy()
        if isinstance(spec, str) and spec.startswith("ligand+near:"):
            return lig | near(float(spec.split(":")[1]))
        if isinstance(spec, str) and spec.startswith("near:"):
            return near(float(spec.split(":")[1]))
        m = np.zeros(len(keys), dtype=bool)
        for a, b in _ranges(spec):
            m |= prot & (num >= a) & (num <= b)
        return m

    cfg = FOCUS[t]
    return col[sel(cfg["focus"])], col[sel(cfg["core"])]


def kabsch_maxdisp(P: np.ndarray, Q: np.ndarray, Pc: np.ndarray, Qc: np.ndarray) -> float:
    """Largest displacement between P and Q after superposing P's core Pc on Q's core Qc."""
    pc, qc = Pc.mean(0), Qc.mean(0)
    u, _s, vt = np.linalg.svd((Pc - pc).T @ (Qc - qc))
    d = np.sign(np.linalg.det(u @ vt))
    R = u @ np.diag([1, 1, d]) @ vt
    return float(np.max(np.linalg.norm((P - pc) @ R + qc - Q, axis=1)))


def kabsch_rmsd(P: np.ndarray, Q: np.ndarray, Pc: np.ndarray, Qc: np.ndarray) -> float:
    """RMSD of P to Q after superposing P's core Pc on Q's core Qc."""
    pc, qc = Pc.mean(0), Qc.mean(0)
    u, _s, vt = np.linalg.svd((Pc - pc).T @ (Qc - qc))
    d = np.sign(np.linalg.det(u @ vt))
    R = u @ np.diag([1, 1, d]) @ vt
    return float(np.sqrt(np.mean(np.sum(((P - pc) @ R + qc - Q) ** 2, axis=1))))


def marks_of(doc: dict) -> list[dict]:
    """Every state and every transition state of a landscape_states document, with a stable key."""
    out = [{"key": f"S{s['id']}", "kind": "state", "xy": s["xy"], "id": s["id"], "layer": s.get("layer"),
            "scale": s.get("scale")} for s in doc["states"]]
    for e in doc["edges"]:
        for j, ts in enumerate(e.get("transition_states", [])):
            out.append({"key": f"T{e['from']}-{e['to']}-{j}", "kind": "ts", "xy": ts["xy"], "edge": [e["from"], e["to"]],
                        "F": ts["F"], "s": ts["s"], "layer": e.get("layer"), "scale": e.get("scale")})
        for j, it in enumerate(e.get("intermediates", [])):
            if it.get("is_2d_minimum") and it.get("persistence", 0.0) >= 0.8:  # a robust hollow that is not a state
                out.append({"key": f"I{e['from']}-{e['to']}-{j}", "kind": "intermediate", "xy": it["xy"],
                            "edge": [e["from"], e["to"]], "F": it["F"], "s": it["s"], "layer": e.get("layer"),
                            "scale": e.get("scale")})
    return out


def pick(t: str, tag: str = "") -> dict:
    from scripts.progress_report import paper_target_panels as ptp
    from scripts.progress_report.render_paper_insets import Terminal

    doc = json.loads((OUT / f"{t}{tag}.json").read_text())
    bx = (doc["x"][1] - doc["x"][0]) / doc["nb"]
    by = (doc["y"][1] - doc["y"][0]) / doc["nb"]
    cv_ = doc.get("core_view")  # marks of the core-view scale are picked within R_PICK of its (finer) bins
    cbx, cby = ((cv_["x"][1] - cv_["x"][0]) / cv_["nb"], (cv_["y"][1] - cv_["y"][0]) / cv_["nb"]) if cv_ else (bx, by)
    cells = []
    for c in doc["cells"]:
        z = np.load(OUT / "cells" / f"{t}__{c['method']}.npz")
        cell = Path(str(z["cell"]))
        if not (cell / "tps_terminal_ensemble.npz").is_file():
            log(f"{t}: no terminal ensemble in {cell}")
            continue
        term = Terminal(cell)
        if doc["cv_x"] not in term.names or doc["cv_y"] not in term.names:
            log(f"{t}: {cell.name} terminal ensemble lacks {doc['cv_x']} / {doc['cv_y']}")
            continue
        xy = np.column_stack([term.col(doc["cv_x"]) * ptp.sc(doc["cv_x"]), term.col(doc["cv_y"]) * ptp.sc(doc["cv_y"])])
        cells.append({"method": c["method"], "term": term, "xy": xy, "last_round": int(z["step"].max())})
    out_dir = OUT / "structures"
    out_dir.mkdir(parents=True, exist_ok=True)
    res = {"target": t, "reading": tag or "pooled", "r_pick_bins": R_PICK, "marks": []}
    sets = None
    medoid_xyz = {}  # state key -> (focus, core) coordinates of its medoid
    for mk in marks_of(doc):
        cand = []
        mbx, mby = (cbx, cby) if mk.get("scale") == "core" else (bx, by)
        for c in cells:
            d = np.hypot((c["xy"][:, 0] - mk["xy"][0]) / mbx, (c["xy"][:, 1] - mk["xy"][1]) / mby)
            near = np.flatnonzero((d <= R_PICK) & (c["term"].round <= c["last_round"]))
            cand.append((c, near, d))
        iid = next(((c, n, d) for c, n, d in cand if c["method"] == "iid" and len(n) >= MIN_IID), None)
        c, near, d = iid or max(cand, key=lambda x: len(x[1]))
        if len(near) == 0:
            res["marks"].append({**mk, "n": 0, "why": "no draw within the radius"})
            continue
        near = near[np.argsort(d[near])][:N_CAND]
        term = c["term"]
        if sets is None:
            sets = atom_sets(term, t)
        foc, core = sets
        X = term.coords(near)
        F, C = X[:, foc], X[:, core]
        n = len(near)
        D = np.zeros((n, n))
        for i in range(n):
            for j in range(i + 1, n):
                D[i, j] = D[j, i] = kabsch_rmsd(F[i], F[j], C[i], C[j])
        m = int(np.argmin(D.sum(1)))
        row = int(near[m])
        cif = term.cif(row, f"{t}{tag}_{mk['key']}")
        out = out_dir / f"{t}{tag}_{mk['key']}.cif"
        Path(cif).replace(out)
        res["marks"].append({**mk, "cif": str(out), "method": c["method"], "n": int(len(near)),
                             "medoid_rmsd_median_A": float(np.median(D[m])), "ident": term.ident(row)})
        if mk["kind"] == "state":
            medoid_xyz[mk["key"]] = (F[m], C[m])
        log(f"{t}{tag} {mk['key']}: {c['method']} draw (round {term.round[row]}, walker {term.walker[row]}), "
            f"{len(near)} draws within {R_PICK} bins, median RMSD to the medoid {np.median(D[m]):.2f} A")
    # states that are the same conformation (in id order: the lower -ln p state stands for both)
    kept = []
    for mk in res["marks"]:
        if mk["key"] not in medoid_xyz:
            continue
        Fk, Ck = medoid_xyz[mk["key"]]
        same = next(((k2, r) for k2 in kept for r in [kabsch_maxdisp(Fk, medoid_xyz[k2][0], Ck, medoid_xyz[k2][1])]
                     if r < SAME_A), None)
        if same:
            mk["same_as"], mk["same_maxdisp_A"] = same[0], float(same[1])
            log(f"{t}{tag} {mk['key']} is the conformation of {same[0]} ({same[1]:.2f} A < {SAME_A} A)")
        else:
            kept.append(mk["key"])
    (OUT / f"{t}{tag}_structures.json").write_text(json.dumps(res, indent=1, default=float))
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--targets", nargs="+", required=True)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    for t in a.targets:
        pick(t, a.tag)


if __name__ == "__main__":
    main()
