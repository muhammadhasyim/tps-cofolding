#!/usr/bin/env python
"""Starting structures for the basin-persistence MD (energetics part 4, preliminary).

Two starts per basin, the dumped model structures nearest each basin's centre on the paper's maps
(``basin_structures/selection.json``), plus two states the maps do not separate as basins:

- chignolin: folded (Asp3 N - Thr8 O under 3.2 Å, the basin's hydrogen bond) and C-strand frayed (over 6.5 Å),
  read off every dumped structure of the five cells;
- EF-Tu (``cryptic``): compact (basin 1) and open (basin 2) from the map, and half-open, a structure whose domain I
  sits about midway between them (Cα RMSD to the compact and open representatives, after superposing domains II-III);
- MAP2K1-FZC (``mek1``): the three ligand-pose basins.

Writes ``outputs/analysis/energetics/md/starts.json``.

    python -m scripts.energetics.md_starts
"""
from __future__ import annotations

import json
from pathlib import Path

import gemmi
import numpy as np

REPO = Path(__file__).resolve().parents[2]
SEL = REPO / "outputs/analysis/basin_structures/selection.json"
OUT = REPO / "outputs/analysis/energetics/md"
CELLS = REPO / "outputs/ablation_5x11_af3"
METHODS = ("iid", "opes_metad", "opes_explore", "composite_metad", "composite_explore")
EFTU_CORE = (211, 403)  # domains II-III (label_seq), the frame for domain I's swing
PER_BASIN = 2


def atoms(cif: str) -> list[tuple[int, str, str]]:
    st = gemmi.read_structure(cif)
    return [(r.seqid.num, r.name, a.name) for ch in st[0] for r in ch for a in r]


def kabsch_rmsd(a: np.ndarray, b: np.ndarray, fit: np.ndarray) -> float:
    """RMSD of all rows after superposing a on b over the rows in ``fit``."""
    ca, cb = a[fit].mean(0), b[fit].mean(0)
    u, _, vt = np.linalg.svd((a[fit] - ca).T @ (b[fit] - cb))
    d = np.sign(np.linalg.det(u @ vt))
    r = u @ np.diag([1, 1, d]) @ vt
    x = (a - ca) @ r + cb
    return float(np.sqrt(((x - b) ** 2).sum(1).mean()))


def dumps(target: str):
    for m in METHODS:
        for npz in sorted((CELLS / target / m / "checkpoints").glob("step_*/structures/all_walkers.npz")):
            if npz.parent.parent.name.count("-"):
                continue
            yield m, npz


def nearest(S: dict, t: str, k: int, n: int) -> list[dict]:
    T = S[t]
    b = T["basins"][k]
    c = np.array(b["centre"])
    sc = np.array([T["x"][1] - T["x"][0], T["y"][1] - T["y"][0]])
    ms = sorted(b["members"], key=lambda s: (np.hypot(*(np.array(s["cv"]) - c) / sc), s["method"] != "iid"))
    out = []
    for s in ms:
        if Path(s["npz"]).is_file() and Path(s["cif"]).is_file():
            out.append({"source": s["id"], "cif": s["cif"], "npz": s["npz"], "row": s["row"],
                        "cv": {T["cv_x"]: s["cv"][0], T["cv_y"]: s["cv"][1]}})
        if len(out) == n:
            break
    return out


def main() -> None:
    S = json.loads(SEL.read_text())
    starts = []
    # MAP2K1-FZC: the three ligand-pose basins
    for k, name in enumerate(("pose1_crystal", "pose2_flipped", "pose3_rare")):
        for i, s in enumerate(nearest(S, "mek1", k, PER_BASIN)):
            starts.append({"target": "mek1", "state": name, "basin": k + 1, "name": f"mek1_{name}_{i}", **s})
    # EF-Tu: compact and open from the map, half-open from the dumps
    comp = nearest(S, "cryptic", 0, PER_BASIN)
    opn = nearest(S, "cryptic", 1, PER_BASIN)
    for i, s in enumerate(comp):
        starts.append({"target": "cryptic", "state": "compact", "basin": 1, "name": f"eftu_compact_{i}", **s})
    for i, s in enumerate(opn):
        starts.append({"target": "cryptic", "state": "open", "basin": 2, "name": f"eftu_open_{i}", **s})
    A = atoms(comp[0]["cif"])
    ca = np.array([j for j, (_, _, an) in enumerate(A) if an == "CA"])
    resi = np.array([A[j][0] for j in ca])
    core = (resi >= EFTU_CORE[0]) & (resi <= EFTU_CORE[1])
    xc = np.load(comp[0]["npz"])["coords"][comp[0]["row"]][ca]
    xo = np.load(opn[0]["npz"])["coords"][opn[0]["row"]][ca]
    d_co = kabsch_rmsd(xc, xo, core)
    half = []
    for m, npz in dumps("cryptic"):
        z = np.load(npz)
        X = z["coords"][:, ca]
        for row in range(len(X)):
            if int(z["replica_idx"][row]) != 0:  # tempered replicas of a ladder are not the model's distribution
                continue
            dc, do = kabsch_rmsd(X[row], xc, core), kabsch_rmsd(X[row], xo, core)
            if abs(dc - do) < 0.25 * d_co and dc + do < 1.25 * d_co:
                half.append((abs(dc - do), m, str(npz), row, dc, do, int(z["mc_step"][row]), int(z["walker_idx"][row])))
    half.sort()
    print(f"EF-Tu: compact-open {d_co:.1f} Å; {len(half)} half-open candidates")
    used = set()
    for h in half:
        if len(used) == PER_BASIN:
            break
        key = (h[1], h[6])
        if key in used:
            continue
        used.add(key)
        npz = Path(h[2])
        starts.append({"target": "cryptic", "state": "half_open", "basin": None, "name": f"eftu_half_open_{len(used) - 1}",
                       "source": f"cryptic|{h[1]}|{h[6]}|0|{h[7]}", "cif": str(npz.parent / f"r000_w{h[7]:03d}.cif"),
                       "npz": str(npz), "row": h[3], "cv": {"d_compact_A": h[4], "d_open_A": h[5]}})
    # chignolin: folded and C-strand frayed, by the basin's own CVs
    first = next(dumps("chignolin"))[1]
    A = atoms(str(first.parent / "r000_w000.cif"))
    idx = {(r, an): j for j, (r, _, an) in enumerate(A)}
    i_n3, i_o7, i_o8 = idx[(3, "N")], idx[(7, "O")], idx[(8, "O")]
    cand = {"folded": [], "frayed": []}
    for m, npz in dumps("chignolin"):
        z = np.load(npz)
        X = z["coords"]
        d7 = np.linalg.norm(X[:, i_n3] - X[:, i_o7], axis=1)
        d8 = np.linalg.norm(X[:, i_n3] - X[:, i_o8], axis=1)
        for row in range(len(X)):
            if int(z["replica_idx"][row]) != 0:
                continue
            st = "folded" if d8[row] < 3.2 else "frayed" if d8[row] > 6.5 else None
            if st:
                cand[st].append((m != "iid", m, str(npz), row, float(d7[row]), float(d8[row]), int(z["mc_step"][row]),
                                 int(z["walker_idx"][row])))
    for st, cs in cand.items():
        # folded: the tightest hydrogen bond; frayed: the C strand peeled off (Thr8 O near 7.5 Å, as in Figure 1E),
        # not a fully unfolded chain; unbiased samples first
        cs.sort(key=lambda c: (c[0], abs(c[5] - 7.5) if st == "frayed" else c[5]))
        print(f"chignolin {st}: {len(cs)} candidates")
        for i, c in enumerate(cs[:PER_BASIN]):
            npz = Path(c[2])
            starts.append({"target": "chignolin", "state": st, "basin": 1 if st == "folded" else None,
                           "name": f"chignolin_{st}_{i}", "source": f"chignolin|{c[1]}|{c[6]}|0|{c[7]}",
                           "cif": str(npz.parent / f"r000_w{c[7]:03d}.cif"), "npz": str(npz), "row": c[3],
                           "cv": {"d_asp3n_gly7o": c[4], "d_asp3n_thr8o": c[5]}})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "starts.json").write_text(json.dumps(starts, indent=1))
    for s in starts:
        print(s["name"], s["source"], {k: round(v, 3) for k, v in s["cv"].items()}, Path(s["cif"]).is_file())


if __name__ == "__main__":
    main()
