#!/usr/bin/env python
"""Structures along the lowest -ln p path of each case study, and the order of structural events (the mechanism).

Reads the paths and saddles of ``landscape_saddles.py`` (on the surface named in ``PATH_METHOD``), places
``N_POINTS`` points evenly along each step plus its saddle, and at each point gathers the draws of every cell of the
target whose map CVs lie within ``RADIUS`` bins of it (the cells' terminal ensembles, all replica-0 draws). Within so
small a neighbourhood the samplers' biases, which act on these CVs, do not change which structures appear, so the
draws of all methods are pooled without weights. For each point it reports the median and interquartile range of a
few descriptors of the motion, and writes the draw nearest the descriptor medians as an mmCIF
(``paper_insets/structures/{target}_saddle_{from}_{to}.cif`` at the saddle, ``..._path_{from}_{to}_s{100 s}.cif`` elsewhere).

Descriptors (model numbering):
* chignolin: the three cross-strand backbone hydrogen-bond distances (Asp3 N-Thr8 O, Asp3 N-Gly7 O, Asp3 O-Gly7 N),
  Ca1-Ca10, and the Tyr2-Trp9 ring contact;
* MAP2K1-FZC: the ligand's ring torsion C17-O18-C19-C20 and the amine N24 to its partners of basin 1 (Ser194 O,
  Asn195 OD1) and basin 2 (Ser150 OG, Asp152 OD1/OD2) (UniProt names; model = UniProt - 35);
* EF-Tu: the rotation of domain I against 1EXM after superposing domains II-III, the domain I-II centroid distance,
  the Ca RMSD to 1TUI (open, GDP) and the switch-I hairpin hydrogen bonds;
* p38alpha without ligand: the Tyr35 gate (model 32): chi1 (with the share of draws in each chi1 range, since the
  angle wraps), chi2, and its hydroxyl and C-alpha to the C-alpha of Lys53 (model 50).

Each saddle is also tested structurally (``between``, MIN_BETWEEN): its draws must form one population between the
two states, not a mixture of them; the verdict is written into the consensus of ``{target}.json``, whose ``clear``
then requires both the -ln p test and this one. Writes ``outputs/analysis/landscape_saddles/{target}_mechanism.json``.

    python -m scripts.paper.saddle_structures [--targets chignolin mek1 cryptic]
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from scripts.paper.landscape_saddles import OUT

METHODS = ("iid", "opes_metad", "opes_explore", "composite_metad", "composite_explore")
#: The surface whose path is followed (the one that joins every state of the case).
PATH_METHOD = {"chignolin": "iid", "mek1": "opes_metad", "cryptic": "composite_metad", "p38_apo": "iid"}
N_POINTS = 9
RADIUS = 1.5  # bins of the 120 x 120 map
#: A saddle is a *transition structure* only if its draws form one population between the two states: on the
#: descriptor that best separates the states (largest change between the end points over their spread), at
#: least MIN_BETWEEN of the saddle's draws lie between the two end points' interquartile ranges (outside both).
#: A saddle whose draws are a mixture of the two end states is a barrier on the plane with no structure across it.
MIN_BETWEEN = 0.5
MAX_PER_POINT = 80


def _d(X, idx, a, b):
    return np.linalg.norm(X[:, idx[a]] - X[:, idx[b]], axis=1)


def chignolin_desc(X: np.ndarray, idx: dict) -> dict:
    r = {(k[1], k[2]): v for k, v in idx.items()}
    ring_y = [r[(2, n)] for n in ("CG", "CD1", "CD2", "CE1", "CE2", "CZ")]
    ring_w = [r[(9, n)] for n in ("CG", "CD1", "CD2", "NE1", "CE2", "CE3", "CZ2", "CZ3", "CH2")]
    return {"Asp3 N–Thr8 O": _d(X, r, (3, "N"), (8, "O")), "Asp3 N–Gly7 O": _d(X, r, (3, "N"), (7, "O")),
            "Asp3 O–Gly7 N": _d(X, r, (3, "O"), (7, "N")), "Cα1–Cα10": _d(X, r, (1, "CA"), (10, "CA")),
            "Tyr2–Trp9 rings": np.min(np.linalg.norm(X[:, ring_y][:, :, None] - X[:, ring_w][:, None], axis=3),
                                      axis=(1, 2))}


def _dihedral(p0, p1, p2, p3):
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    b1n = b1 / np.linalg.norm(b1, axis=1, keepdims=True)
    v = b0 - (b0 * b1n).sum(1, keepdims=True) * b1n
    w = b2 - (b2 * b1n).sum(1, keepdims=True) * b1n
    return np.degrees(np.arctan2((np.cross(b1n, v) * w).sum(1), (v * w).sum(1)))


def mek1_desc(X: np.ndarray, idx: dict) -> dict:
    lig = {k[2]: v for k, v in idx.items() if k[0] != "A"}
    prot = {(k[1], k[2]): v for k, v in idx.items() if k[0] == "A"}
    tors = np.abs(_dihedral(*(X[:, lig[n]] for n in ("C17", "O18", "C19", "C20"))))

    def amine(res, atoms):
        return np.min([np.linalg.norm(X[:, lig["N24"]] - X[:, prot[(res, a)]], axis=1) for a in atoms], axis=0)

    return {"ring torsion |C17–O18–C19–C20| (°)": tors, "N24–Ser194 O": amine(159, ("O",)),
            "N24–Asn195 OD1": amine(160, ("OD1",)), "N24–Ser150 OG": amine(115, ("OG",)),
            "N24–Asp152 OD": amine(117, ("OD1", "OD2"))}


def p38_apo_desc(X: np.ndarray, idx: dict) -> dict:
    """Tyr35 (model 32) chi1 in [0, 360) and chi2, its hydroxyl and its C-alpha to the C-alpha of the catalytic Lys53
    (model 50), which places the gate and the glycine-rich loop's backbone."""
    r = {(k[1], k[2]): v for k, v in idx.items() if k[0] == "A"}
    a = {n: X[:, r[(32, n)]] for n in ("N", "CA", "CB", "CG", "CD1", "OH")}
    return {"Tyr35 χ1 (°)": np.mod(_dihedral(a["N"], a["CA"], a["CB"], a["CG"]), 360.0),
            "Tyr35 χ2 (°)": _dihedral(a["CA"], a["CB"], a["CG"], a["CD1"]),
            "Tyr35 OH–Lys53 Cα (Å)": np.linalg.norm(a["OH"] - X[:, r[(50, "CA")]], axis=1),
            "Tyr35 Cα–Lys53 Cα (Å)": np.linalg.norm(a["CA"] - X[:, r[(50, "CA")]], axis=1)}


def _kabsch(P, Q):
    pc, qc = P.mean(0), Q.mean(0)
    U, _s, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, qc - R @ pc


def cryptic_desc(X: np.ndarray, idx: dict, refs: dict) -> dict:
    from scipy.spatial.transform import Rotation

    from scripts.progress_report.render_paper_insets import EFTU_DOM

    ca = {k[1]: v for k, v in idx.items() if k[0] == "A" and k[2] == "CA"}
    bb = {(k[1], k[2]): v for k, v in idx.items() if k[0] == "A"}
    ref = refs["1EXM"]
    dI = [m for m in range(EFTU_DOM["I"][0], EFTU_DOM["I"][1] + 1) if m in ca and m in ref and "CA" in ref[m]]
    d23 = [m for m in range(EFTU_DOM["II"][0], EFTU_DOM["III"][1] + 1) if m in ca and m in ref and "CA" in ref[m]]
    c1 = [m for m in ca if m in refs["1TUI"] and "CA" in refs["1TUI"][m]]
    RI, R23 = np.array([ref[m]["CA"] for m in dI]), np.array([ref[m]["CA"] for m in d23])
    R1 = np.array([refs["1TUI"][m]["CA"] for m in c1])
    out = {k: [] for k in ("domain I rotation vs 1EXM (°)", "domain I–II distance (Å)", "Cα RMSD to 1TUI (Å)",
                           "switch-I hairpin H-bonds")}
    for x in X:
        R, tv = _kabsch(x[[ca[m] for m in d23]], R23)
        R2, _ = _kabsch(x[[ca[m] for m in dI]] @ R.T + tv, RI)
        out["domain I rotation vs 1EXM (°)"].append(np.degrees(np.linalg.norm(Rotation.from_matrix(R2).as_rotvec())))
        cen = {k: x[[ca[m] for m in range(a, b + 1) if m in ca]].mean(0) for k, (a, b) in EFTU_DOM.items()}
        out["domain I–II distance (Å)"].append(np.linalg.norm(cen["I"] - cen["II"]))
        P = x[[ca[m] for m in c1]]
        R, tv = _kabsch(P, R1)
        out["Cα RMSD to 1TUI (Å)"].append(np.sqrt(((P @ R.T + tv - R1) ** 2).sum(1).mean()))
        n = 0
        for i in range(53, 59):
            for j in range(59, 63):
                if abs(i - j) >= 3:
                    n += int(np.linalg.norm(x[bb[(i, "N")]] - x[bb[(j, "O")]]) < 3.5)
                    n += int(np.linalg.norm(x[bb[(j, "N")]] - x[bb[(i, "O")]]) < 3.5)
        out["switch-I hairpin H-bonds"].append(n)
    return {k: np.asarray(v, dtype=float) for k, v in out.items()}


def between(pts: list[dict], raw: dict | None) -> dict:
    """The structural test of a saddle (MIN_BETWEEN): on the descriptor that best separates the end points (largest
    |change of median| over the mean IQR, among those whose end-point IQRs do not overlap), the share of the
    saddle's draws strictly between the two IQRs."""
    if not raw:
        return {"ok": False, "why": "no draws at the saddle"}
    a, b = pts[0]["desc"], pts[-1]["desc"]
    best = None
    for k, v in raw.items():
        (a1, am, a3), (b1, bm, b3) = a[k], b[k]
        lo, hi = (a3, b1) if am < bm else (b3, a1)
        if not lo < hi:
            continue  # the end states overlap on this descriptor
        score = abs(bm - am) / max(0.5 * ((a3 - a1) + (b3 - b1)), 1e-6)
        if best is None or score > best[0]:
            best = (score, k, lo, hi)
    if best is None:
        return {"ok": False, "why": "no descriptor separates the end states"}
    _sc, k, lo, hi = best
    share = float(np.mean((raw[k] > lo) & (raw[k] < hi)))
    return {"ok": share >= MIN_BETWEEN, "descriptor": k, "between": [float(lo), float(hi)], "share_between": share,
            "share_like_start": float(np.mean(raw[k] <= lo) if a[k][1] < b[k][1] else np.mean(raw[k] >= hi)),
            "share_like_end": float(np.mean(raw[k] >= hi) if a[k][1] < b[k][1] else np.mean(raw[k] <= lo))}


def run(t: str) -> dict:
    from scripts.progress_report import paper_target_panels as ptp
    from scripts.progress_report.basin_fes_by_method import SEL, cell_dir
    from scripts.progress_report.render_paper_insets import Terminal, _eftu_crystal

    S = json.loads((OUT / f"{t}.json").read_text())
    B = json.loads((ptp.BFES / f"{t}.json").read_text())
    T = json.loads(SEL.read_text())[t]
    sx, sy = ptp.sc(B["cv_x"]), ptp.sc(B["cv_y"])
    nx = len(B["cells"][PATH_METHOD[t]]["f_hi"][0])
    bw = np.array([(B["x"][1] - B["x"][0]) * sx, (B["y"][1] - B["y"][0]) * sy]) / nx  # bin widths
    refs = {p: _eftu_crystal(p) for p in ("1EXM", "1TUI")} if t == "cryptic" else None
    terms = {}
    for m in METHODS:
        c = cell_dir(t, m, T.get("archived") or [])
        if (c / "tps_terminal_ensemble.npz").is_file():
            tm = Terminal(c)
            terms[m] = (tm, np.column_stack([tm.col(B["cv_x"]) * sx, tm.col(B["cv_y"]) * sy]))
    doc = {"target": t, "path_method": PATH_METHOD[t], "radius_bins": RADIUS, "steps": []}
    for st in S["methods"][PATH_METHOD[t]]["steps"]:
        if not st["connected"]:
            continue
        P, s_ = np.array(st["path"]), np.array(st["s"])
        ss = np.unique(np.concatenate([np.linspace(0, 1, N_POINTS), [st["saddle"]["s"]]]))
        pts = []
        raw_saddle = None  # the saddle's draws, for the structural test of the step
        for s in ss:
            xy = np.array([np.interp(s, s_, P[:, 0]), np.interp(s, s_, P[:, 1])])
            rows = []
            for m, (tm, cv) in terms.items():
                dd = np.hypot(*((cv - xy) / bw).T)
                near = np.flatnonzero(dd <= RADIUS)
                near = near[np.argsort(dd[near])][:MAX_PER_POINT]
                rows += [(float(dd[i]), m, int(i)) for i in near]
            rows = sorted(rows)[:MAX_PER_POINT]
            desc, ids = {}, []
            for m in {r[1] for r in rows}:
                tm = terms[m][0]
                ii = np.sort([r[2] for r in rows if r[1] == m])
                X = tm.coords(ii)
                idx = tm.atom_index()
                f = (chignolin_desc(X, idx) if t == "chignolin" else mek1_desc(X, idx) if t == "mek1"
                     else p38_apo_desc(X, idx) if t == "p38_apo" else cryptic_desc(X, idx, refs))
                for k, v in f.items():
                    desc.setdefault(k, []).extend(v.tolist())
                ids += [(m, int(i)) for i in ii]
            pt = {"s": float(s), "xy": xy.tolist(), "f": float(np.interp(s, s_, st["f"])), "n": len(ids),
                  "by_method": {m: sum(1 for r in rows if r[1] == m) for m in terms},
                  "desc": {k: [float(np.percentile(v, q)) for q in (25, 50, 75)] for k, v in desc.items()}}
            if "Tyr35 χ1 (°)" in desc:  # chi1 wraps: the share of draws in each range says which way the ring turns
                c1 = np.asarray(desc["Tyr35 χ1 (°)"])
                pt["chi1_share"] = {"near 0 (eclipsed, -30..30)": float(np.mean((c1 < 30) | (c1 > 330))),
                                    "g+ (30..120)": float(np.mean((c1 >= 30) & (c1 < 120))),
                                    "trans (120..240)": float(np.mean((c1 >= 120) & (c1 < 240))),
                                    "g- (240..330)": float(np.mean((c1 >= 240) & (c1 <= 330)))}
            pt["saddle"] = bool(abs(s - st["saddle"]["s"]) < 1e-9)
            if pt["saddle"]:
                raw_saddle = {k: np.asarray(v, dtype=float) for k, v in desc.items()}
            if ids:
                # the point's representative: the draw nearest the descriptor medians, each over its IQR
                A = np.column_stack([np.asarray(v) for v in desc.values()])
                med = np.median(A, 0)
                iqr = np.maximum(np.subtract(*np.percentile(A, [75, 25], 0)), 1e-6)
                k = int(np.argmin((((A - med) / iqr) ** 2).sum(1)))
                m, i = ids[k]
                tm = terms[m][0]
                stem = (f"{t}_saddle_{st['from']}_{st['to']}" if pt["saddle"]
                        else f"{t}_path_{st['from']}_{st['to']}_s{int(round(100 * s)):03d}")
                pt["rep"] = {**tm.ident(i), "cif": tm.cif(i, stem)}
            pts.append(pt)
            print(f"{t} {st['from']}->{st['to']} s={s:.2f} -ln p {pt['f']:.2f} n={pt['n']} "
                  + " ".join(f"{k.split(' (')[0]}={v[1]:.1f}" for k, v in pt["desc"].items()), flush=True)
        doc["steps"].append({"from": st["from"], "to": st["to"], "saddle": st["saddle"], "points": pts,
                             "transition_structure": between(pts, raw_saddle)})
        ts = doc["steps"][-1]["transition_structure"]
        print(f"{t} {st['from']}->{st['to']}: saddle draws between the states on {ts.get('descriptor')}: "
              f"{ts.get('share_between', float('nan')):.2f} -> {'transition structure' if ts.get('ok') else 'no'}",
              flush=True)
    (OUT / f"{t}_mechanism.json").write_text(json.dumps(doc))
    # a saddle is clear only if it is also a transition structure (landscape_saddles.consensus holds the -ln p test)
    S["consensus"] = [{**c, "clear_lnp": c.get("clear_lnp", c["clear"]),
                       "transition_structure": next((d["transition_structure"] for d in doc["steps"]
                                                     if (d["from"], d["to"]) == (c["from"], c["to"])), None)}
                      for c in S["consensus"]]
    for c in S["consensus"]:
        c["clear"] = bool(c["clear_lnp"] and (c["transition_structure"] or {}).get("ok", False))
    (OUT / f"{t}.json").write_text(json.dumps(S))
    return doc


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--targets", nargs="*", default=["chignolin", "mek1", "cryptic"])
    for t in ap.parse_args().targets:
        run(t)


if __name__ == "__main__":
    main()
