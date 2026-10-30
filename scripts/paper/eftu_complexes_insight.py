#!/usr/bin/env python
"""Structural reading of the states and transition states that ``eftu_complexes`` finds on each plane of each
EF-Tu input: what changes between them, in the terms of the main-text EF-Tu panels (domain-I rotation and its
per-residue motion against the crystals, the model's flexibility, distance to the training set) and of the
molecular context (switch I/II and Mg2+ geometry, nucleotide, tRNA and aurodox contacts by domain), with the AMARO
energy of the structures there.

Members of a mark: the generated structures within R_MEM bins of it on its plane (full-view grid), the i.i.d. cell's
when it holds at least MIN_IID of them, otherwise the cell with the most, at most N_MEM nearest. They are structures
near a point of the CV plane, not a reweighted ensemble: the numbers describe what the model generates there.

Frames: domain coordinates superpose C-alpha atoms of domains II-III (model 211-403) on 1EXM; the switch and the
nucleotide site are read in the domain-I frame (model 1-210). Residues are model numbers (UniProt = model + 3,
Thermus literature numbering = model + 2).

    PYTHONPATH=src:. python -m scripts.paper.eftu_complexes_insight --conds ternary
Writes ``outputs/analysis/eftu_complexes_20261030/insight/{cond}.json``.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from scripts.paper import eftu_complexes as E

REPO = E.REPO
INS = E.OUT / "insight"
R_MEM = 2.0
MIN_IID = 20
N_MEM = 200
CORE = (211, 403)
DOM_I = (1, 210)
SW1 = (40, 66)
REF_1EXM = REPO / "cache/bm_targets/pilot/cryptic_apo_native_x1.npz"
REF_1TUI = REPO / "cache/bm_targets/pilot/cryptic_gdp_form_native_x1.npz"
REF_1TTT = REPO / "cache/xtal_refs/eftu_switch/eftu_ternary_trna_1TTT.npz"
REF_1HA3 = REPO / "cache/xtal_refs/eftu_switch/eftu_aurodox_mau_1HA3.npz"
TRAIN = REPO / "outputs/analysis/experiment_check/training"
TRAIN_CA = REPO / "outputs/analysis/experiment_check/refs/cryptic_ca"
TRAIN_CA2 = E.OUT / "training_ca"
CUTOFF = "2023-06-01"
#: Named training chains every mark is compared with (domain I after superposing II-III): free GTP-form EF-Tu (1EXM
#: Thermus thermophilus, 1EFT T. aquaticus), the free ternary complex (1TTT), EF-Tu on the ribosome with aminoacyl-tRNA
#: and a GTP analogue (4V5L, Voorhees 2010; 7A5G, human mitochondrial EF-Tu), and the GDP/aurodox complex (1HA3).
NAMED = ("1EXM_A", "1EFT_A", "1TTT_D", "4V5L_Z", "7A5G_LC", "1HA3_A", "1TUI_A")
#: tRNA elements (1TTT yeast tRNA-Phe numbering of chain B)
TRNA = {"acceptor_stem": [(1, 7), (66, 72)], "CCA_end": [(73, 76)], "T_arm": [(49, 65)], "D_arm": [(10, 25)],
        "anticodon_arm": [(27, 43)]}
DOMAINS = {"I": (1, 210), "II": (211, 300), "III": (301, 403)}
CONTACT_A = 4.0


def log(msg: str) -> None:
    print(time.strftime("[%H:%M:%S] ") + msg, flush=True)


def kabsch(P: np.ndarray, Q: np.ndarray):
    """R, t with P @ R.T + t ~ Q (least squares)."""
    pc, qc = P.mean(0), Q.mean(0)
    U, _s, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, qc - R @ pc


def angle_of(R: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def rmsd(A: np.ndarray, B: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.sum((A - B) ** 2, axis=1))))


class Frame:
    """Atom columns of one input's structures and the crystal C-alpha references in model numbering."""

    def __init__(self, term):
        import gemmi

        from scripts.progress_report import basin_contacts as bc

        self.term = term
        idx = term.atom_index()
        self.ca = {r: i for (c, r, a), i in idx.items() if c == "A" and a == "CA"}
        self.res = np.array(sorted(self.ca))
        self.ca_cols = np.array([self.ca[r] for r in self.res])
        st = gemmi.read_structure(str(term.template))
        self.chains = {ch.name: [r.name for r in ch] for ch in st[0]}
        self.idx = idx
        self.topo = bc.read_topology(term.template)
        refs = {}
        for name, f in (("1EXM", REF_1EXM), ("1TUI", REF_1TUI)):
            z = np.load(f)
            x, ok = z["x1"][0], z["atom_mask"][0].astype(bool)
            # the native_x1 arrays hold chain A's atoms in the model's order (3127 rows)
            refs[name] = {r: x[i] for r, i in zip(self.res, self.ca_cols) if i < len(ok) and ok[i]}
        z = np.load(REF_1TTT)
        refs["1TTT"] = {int(r): xyz for r, xyz in zip(range(1, 404), z["align_ref"])}
        self.refs = refs

    def ca_of(self, X: np.ndarray) -> np.ndarray:
        return X[:, self.ca_cols]

    def sel(self, chain: str, lo: int, hi: int, heavy: bool = True) -> np.ndarray:
        return np.array([i for (c, r, a), i in self.idx.items() if c == chain and lo <= r <= hi
                         and (not heavy or not a.startswith("H"))])

    def chain_atoms(self, chain: str) -> np.ndarray:
        return np.array([i for (c, _r, a), i in self.idx.items() if c == chain and not a.startswith("H")])


def mask_res(res: np.ndarray, span) -> np.ndarray:
    return (res >= span[0]) & (res <= span[1])


def domain_geometry(F: Frame, CA: np.ndarray) -> dict:
    """Per structure: domain-I RMSD and rotation relative to 1EXM and 1TUI after superposing II-III on that crystal,
    and domain I's internal RMSD (after fitting domain I itself), against 1EXM."""
    out = {}
    core, dom = mask_res(F.res, CORE), mask_res(F.res, DOM_I)
    for name in ("1EXM", "1TUI"):
        ref = F.refs[name]
        keep = np.array([r in ref for r in F.res])
        Rf = np.array([ref.get(r, np.full(3, np.nan)) for r in F.res])
        rot, rm, internal = [], [], []
        for x in CA:
            c, d = core & keep, dom & keep
            R, t = kabsch(x[c], Rf[c])
            y = x @ R.T + t
            rm.append(rmsd(y[d], Rf[d]))
            R2, t2 = kabsch(y[d], Rf[d])
            rot.append(angle_of(R2))
            internal.append(rmsd(y[d] @ R2.T + t2, Rf[d]))
        out[f"domI_rmsd_{name}"] = np.array(rm)
        out[f"domI_rotation_{name}"] = np.array(rot)
        out[f"domI_internal_{name}"] = np.array(internal)
    return out


def mean_structure(F: Frame, CA: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean C-alpha positions and RMSF of a set after superposing II-III on 1EXM (one common frame for every set)."""
    ref = F.refs["1EXM"]
    core = mask_res(F.res, CORE) & np.array([r in ref for r in F.res])
    Rf = np.array([ref.get(r, np.full(3, np.nan)) for r in F.res])
    Y = []
    for x in CA:
        R, t = kabsch(x[core], Rf[core])
        Y.append(x @ R.T + t)
    Y = np.array(Y)
    mu = Y.mean(0)
    return mu, np.sqrt(np.mean(np.sum((Y - mu) ** 2, axis=2), axis=0))


def crystal_displacement(F: Frame, a: str, b: str) -> np.ndarray:
    """Per-residue C-alpha displacement between two crystals after superposing their II-III C-alpha atoms."""
    A, B = F.refs[a], F.refs[b]
    both = [r for r in F.res if r in A and r in B]
    core = [r for r in both if CORE[0] <= r <= CORE[1]]
    R, t = kabsch(np.array([A[r] for r in core]), np.array([B[r] for r in core]))
    d = np.full(len(F.res), np.nan)
    for k, r in enumerate(F.res):
        if r in A and r in B:
            d[k] = float(np.linalg.norm(A[r] @ R.T + t - B[r]))
    return d


def contacts_by_domain(F: Frame, X: np.ndarray, partner: np.ndarray) -> dict:
    """Protein residues of each domain with a heavy atom within CONTACT_A of any partner atom (mean count), and the
    fraction of structures with at least one such contact."""
    out = {}
    for dn, (lo, hi) in DOMAINS.items():
        cols = F.sel("A", lo, hi)
        resn = np.array([r for (c, r, a), i in F.idx.items() if c == "A" and lo <= r <= hi and not a.startswith("H")])
        counts = []
        for x in X:
            d = np.min(np.linalg.norm(x[cols][:, None, :] - x[partner][None, :, :], axis=2), axis=1)
            counts.append(len(np.unique(resn[d <= CONTACT_A])))
        counts = np.array(counts)
        out[f"contacts_{dn}"] = {"mean": float(counts.mean()), "frac_any": float((counts > 0).mean())}
    return out


def trna_geometry(F: Frame, X: np.ndarray) -> dict:
    """tRNA element contacts with each protein domain; Phe (chain E) and A76 to the domain II pocket; the tRNA
    phosphorus RMSD to 1TTT after superposing the protein on 1TTT."""
    out = {}
    for el, spans in TRNA.items():
        cols = np.concatenate([F.sel("B", lo, hi) for lo, hi in spans])
        out[el] = contacts_by_domain(F, X, cols)
    phe = F.chain_atoms("E")
    if len(phe):
        out["Phe"] = contacts_by_domain(F, X, phe)
    return out


def ligand_geometry(F: Frame, X: np.ndarray, chain: str) -> dict:
    cols = F.chain_atoms(chain)
    return contacts_by_domain(F, X, cols) if len(cols) else {}


def named(F: Frame, X: np.ndarray, cond: str) -> dict:
    """The named EF-Tu features of ``data/paper/basin_features.yaml`` (switch I/II, P loop, Mg2+, nucleotide)."""
    import yaml

    from scripts.progress_report import basin_contacts as bc

    cfg = bc.resolve_config(yaml.safe_load(bc.DEFAULT_FEATURES.read_text()), f"eftu_{cond}")
    vals, info, _skipped = bc.named_features(cfg["features"], F.topo, X, int(cfg["offset"]))
    return {k: {"mean": float(np.nanmean(v)), "q10_50_90": [float(q) for q in np.nanpercentile(v, [10, 50, 90])],
                "unit": info.get(k, {}).get("unit", "")} for k, v in vals.items() if np.isfinite(v).any()}


def summary(v: np.ndarray) -> dict:
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    if not len(v):
        return {}
    return {"median": float(np.median(v)), "q10": float(np.percentile(v, 10)), "q90": float(np.percentile(v, 90)),
            "n": int(len(v))}


# ---------------------------------------------------------------------------------------------------- training
_TRAIN = None


def training_chains(model_seq: str) -> dict:
    """Pre-cutoff EF-Tu training chains (C-alpha, model residue -> position) from the cached survey."""
    global _TRAIN
    if _TRAIN is not None:
        return _TRAIN
    from scripts.progress_report.experiment_training_states import mapping, read_ca

    info = json.loads((TRAIN / "cryptic_entities.json").read_text())
    kept = {}
    for eid, v in sorted(info.items()):
        if v["release"] >= CUTOFF:
            continue
        for asym in v["asym_ids"][:3]:
            f = TRAIN_CA / f"{v['entry']}_{asym}.cif"
            if not f.is_file():  # chains moved to cold storage were fetched again from RCSB into TRAIN_CA2
                f = TRAIN_CA2 / f"{v['entry']}_{asym}.cif"
            if not f.is_file():
                continue
            seq, Xc = read_ca(f)
            if len(seq) < 30:
                continue
            m, _ident = mapping(model_seq, seq)
            kept[f"{v['entry']}_{asym}"] = {r: Xc[i] for r, i in m.items()}
    _TRAIN = kept
    return kept


def nearest_training(F: Frame, CA: np.ndarray, chains: dict) -> dict:
    """Domain-I C-alpha RMSD of each structure to the nearest training chain after superposing II-III (chains
    covering at least 70% of both)."""
    core_r = [r for r in F.res if CORE[0] <= r <= CORE[1]]
    dom_r = [r for r in F.res if DOM_I[0] <= r <= DOM_I[1]]
    pos = {r: k for k, r in enumerate(F.res)}
    best = np.full(len(CA), np.inf)
    who = np.full(len(CA), "", dtype=object)
    used = 0
    for name, cmap in chains.items():
        cr = [r for r in core_r if r in cmap]
        dr = [r for r in dom_r if r in cmap]
        if len(cr) < 0.7 * len(core_r) or len(dr) < 0.7 * len(dom_r):
            continue
        used += 1
        Pc, Pd = np.array([cmap[r] for r in cr]), np.array([cmap[r] for r in dr])
        ic, idd = [pos[r] for r in cr], [pos[r] for r in dr]
        for j, x in enumerate(CA):
            R, t = kabsch(Pc, x[ic])
            d = rmsd(Pd @ R.T + t, x[idd])
            if d < best[j]:
                best[j], who[j] = d, name
    ok = np.isfinite(best)
    names, counts = np.unique(who[ok].astype(str), return_counts=True)
    order = np.argsort(counts)[::-1]
    return {**summary(best), "n_chains_used": used, "frac_within_3A": float((best[ok] <= 3).mean()) if ok.any() else None,
            "nearest": [(str(names[i]), int(counts[i])) for i in order[:5]]}


# ---------------------------------------------------------------------------------------------------- driver
def members(cells: dict, doc: dict, xy, cx: str, cy: str) -> tuple[str, np.ndarray]:
    bx = (doc["x"][1] - doc["x"][0]) / doc["nb"]
    by = (doc["y"][1] - doc["y"][0]) / doc["nb"]
    cand = []
    for m, (term, last) in cells.items():
        d = np.hypot((term.col(cx) - xy[0]) / bx, (term.col(cy) - xy[1]) / by)
        near = np.flatnonzero((d <= R_MEM) & (term.round <= last))
        cand.append((m, near[np.argsort(d[near])]))
    iid = next(((m, n) for m, n in cand if m == "iid" and len(n) >= MIN_IID), None)
    m, near = iid or max(cand, key=lambda c: len(c[1]))
    return m, near[:N_MEM]


def amaro_near(cond: str, doc: dict, xy, cx: str, cy: str) -> dict:
    p = E.OUT / "amaro" / f"{cond}_amaro.npz"
    if not p.is_file():
        return {}
    z = np.load(p)
    bx = (doc["x"][1] - doc["x"][0]) / doc["nb"]
    by = (doc["y"][1] - doc["y"][0]) / doc["nb"]
    d = np.hypot((z[f"cv:{cx}"] - xy[0]) / bx, (z[f"cv:{cy}"] - xy[1]) / by)
    v = z["energy"][(d <= E.R_E) & np.isfinite(z["energy"])]
    return summary(v)


def run(cond: str, planes: list[str] | None) -> None:
    import yaml

    E.point_out()
    cells = E._cells_of(cond)
    any_term = next(iter(cells.values()))[0]
    F = Frame(any_term)
    yml = REPO / ("data/boltz_yamls/pilot/eftu_cryptic.yaml" if cond == "apo" else f"data/boltz_yamls/eftu_switch/eftu_{cond}.yaml")
    seq = yaml.safe_load(yml.read_text())["sequences"][0]
    model_seq = seq["protein"]["sequence"]
    chains = training_chains(model_seq)
    path = INS / f"{cond}.json"
    doc_out = json.loads(path.read_text()) if path.is_file() else {"cond": cond, "planes": {}}
    doc_out["crystal_displacement"] = {
        "residues": F.res.tolist(),
        "1EXM->1TUI": crystal_displacement(F, "1EXM", "1TUI").tolist(),
        "1EXM->1TTT": crystal_displacement(F, "1EXM", "1TTT").tolist()}
    doc_out["n_training_chains"] = len(chains)
    for name, cx, cy in E.PLANES[cond]:
        if planes and name not in planes:
            continue
        t = f"{cond}-{name}"
        dp, sp = E.OUT / f"{t}.json", E.OUT / f"{t}_structures.json"
        if not dp.is_file() or not sp.is_file():
            log(f"{t}: no analysis yet")
            continue
        doc = json.loads(dp.read_text())
        marks = json.loads(sp.read_text())["marks"]
        rec = {"cv_x": cx, "cv_y": cy, "marks": {}}
        means = {}
        for mk in marks:
            m, rows = members(cells, doc, mk["xy"], cx, cy)
            if not len(rows):
                continue
            term = cells[m][0]
            X = term.coords(rows)
            CA = F.ca_of(X)
            r = {"kind": mk["kind"], "xy": mk["xy"], "F": mk.get("F"), "same_as": mk.get("same_as"),
                 "members_from": m, "n_members": int(len(rows))}
            r.update({k: summary(v) for k, v in domain_geometry(F, CA).items()})
            r["cv"] = {n: summary(term.col(n)[rows]) for n in term.names}
            r["named"] = named(F, X, cond)
            if cond == "ternary":
                r["trna"] = trna_geometry(F, X)
            if cond == "aurodox":
                r["aurodox"] = ligand_geometry(F, X, "E")
            if cond in ("gdp", "gnp", "ternary", "aurodox"):
                r["nucleotide"] = ligand_geometry(F, X, "C")
            r["amaro"] = amaro_near(cond, doc, mk["xy"], cx, cy)
            r["training"] = nearest_training(F, CA[: min(len(CA), 100)], chains)
            r["named_chains"] = {n: nearest_training(F, CA[: min(len(CA), 100)], {n: chains[n]}).get("median")
                                 for n in NAMED if n in chains}
            mu, rmsf = mean_structure(F, CA)
            means[mk["key"]] = mu
            r["rmsf"] = rmsf.tolist()
            rec["marks"][mk["key"]] = r
            log(f"{t} {mk['key']}: {len(rows)} {m} structures, domain I rotation from 1EXM "
                f"{r['domI_rotation_1EXM'].get('median', float('nan')):.1f} deg, AMARO "
                f"{r['amaro'].get('median', float('nan')):.0f}")
        states = [k for k in rec["marks"] if k.startswith("S")]
        Fs = {f"S{st['id']}": st["F"] for st in doc["states"]}
        for k in states:
            rec["marks"][k]["F"] = Fs.get(k)
        if states:
            ref = min(states, key=lambda k: Fs.get(k, 1e9))
            rec["reference_state"] = ref
            for k, mu in means.items():
                rec["marks"][k]["displacement_from_reference"] = np.linalg.norm(mu - means[ref], axis=1).tolist()
        doc_out["planes"][name] = rec
        INS.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(doc_out, indent=1, default=float))
    log(f"{cond}: insight written to {path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--conds", nargs="+", default=list(E.CONDS))
    ap.add_argument("--planes", nargs="+", default=None)
    a = ap.parse_args()
    for c in a.conds:
        run(c, a.planes)


if __name__ == "__main__":
    main()
