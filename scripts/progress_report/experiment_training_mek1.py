"""Part B3 for MAP2K1-FZC: are the model's two basins poses that its training set already holds?

Basin 1 (the crystal pose of 7XLP) puts the amine of FZC on the backbone carbonyl of Ser194 and the side chain of
Asn195; basin 2 turns the terminal ring so the amine reaches the hydroxyl of Ser150 and the carboxylate of Asp152.
For every MEK1 entry released before Boltz-2's training cutoff (1 Jun 2023; >= 90% sequence identity in the
Runs N' Poses neighbour table of 7XLP), each non-additive ligand of at least 8 heavy atoms is tested for the two
contact signatures (heavy-atom distances, the paper's 3.5 A for hydrogen bonds and 4.0 A for the salt bridge), and
for occupancy of the ATP site (any atom within 4 A of the hinge Met146 N). Residue identities are checked before use.

    python -m scripts.progress_report.experiment_training_mek1 [--download]
Writes outputs/analysis/experiment_check/training/mek1.json; entries are cached under
outputs/analysis/experiment_check/refs/mek1_pdb/.
"""
from __future__ import annotations

import argparse
import csv
import json
import urllib.request
from pathlib import Path

import gemmi
import numpy as np

_REPO = Path(__file__).resolve().parents[2]
NEIGH = _REPO / "data/sucos_refs/7xlp__1__1.A__1.B.rnp_neighbours.csv"
PDB = _REPO / "outputs/analysis/experiment_check/refs/mek1_pdb"
OUT = _REPO / "outputs/analysis/experiment_check/training/mek1.json"
CUTOFF = "2023-06-01"
MIN_FIDENT = 90.0
EXPECT = {144: "GLU", 146: "MET", 150: "SER", 152: "ASP", 194: "SER", 195: "ASN"}
ADDITIVES = {"HOH", "SO4", "GOL", "EDO", "PEG", "PGE", "PG4", "1PE", "P6G", "MPD", "DMS", "ACT", "FMT", "IPA", "EOH",
             "MOH", "BME", "TRS", "EPE", "MES", "CIT", "PO4", "CL", "NA", "MG", "MN", "ZN", "K", "CA"}
#: nucleotides are ATP-site ligands but not inhibitors; they are reported, not scored as a memorised inhibitor pose
NUCLEOTIDES = {"ATP", "ADP", "ANP", "ACP", "AGS", "AMP"}
HB, SALT = 3.5, 4.0
#: the target entry and its same-series sibling (same release date), left out to test the conclusion without them
LEAVE_OUT = {"7XLP", "7XNC"}


def entries() -> dict[str, str]:
    """PDB id -> release date, MEK1 entries before the cutoff."""
    out: dict[str, str] = {}
    with NEIGH.open() as fh:
        for row in csv.DictReader(fh):
            if row["target_release_date"] < CUTOFF and float(row["protein_fident_max"]) >= MIN_FIDENT:
                out[row["target_system"][:4].upper()] = row["target_release_date"]
    return out


def fetch(pid: str) -> Path:
    f = PDB / f"{pid}.cif.gz"
    if not f.is_file():
        PDB.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(f"https://files.rcsb.org/download/{pid}.cif.gz", f)
    return f


def polar(res) -> list:
    return [a for a in res if a.element.name in ("N", "O")]


def score(path: Path) -> dict:
    st = gemmi.read_structure(str(path))
    st.setup_entities()
    model = st[0]
    rec = {"resolution": st.resolution, "chains": [], "ligands": []}
    for ch in model:
        prot = {r.seqid.num: r for r in ch if gemmi.find_tabulated_residue(r.name) is not None
                and gemmi.find_tabulated_residue(r.name).is_amino_acid()}
        ok = all(prot.get(k) is not None and prot[k].name == v for k, v in EXPECT.items())
        rec["chains"].append({"chain": ch.name, "numbering_ok": ok})
        if not ok:
            continue
        hinge = prot[146].find_atom("N", "*")
        targets = {"S194_O": [prot[194].find_atom("O", "*")],
                   "N195_side": [prot[195].find_atom(n, "*") for n in ("OD1", "ND2")],
                   "S150_OG": [prot[150].find_atom("OG", "*")],
                   "D152_OD": [prot[152].find_atom(n, "*") for n in ("OD1", "OD2")]}
        # ligands are matched to this chain by distance, since they may carry a different chain name
        for lch in model:
            for r in lch:
                if r.het_flag != "H" or r.name in ADDITIVES:
                    continue
                heavy = [a for a in r if a.element.name != "H"]
                if len(heavy) < 8:
                    continue
                d_hinge = min(a.pos.dist(hinge.pos) for a in heavy) if hinge else np.inf
                if d_hinge > 12.0:
                    continue  # another chain's ligand, or a site far from this chain's ATP pocket
                pol = polar(r)
                nit = [a for a in r if a.element.name == "N"]

                def dmin(atoms, cand):
                    vals = [a.pos.dist(t.pos) for a in cand for t in atoms if t is not None]
                    return float(min(vals)) if vals else None

                d = {k: dmin(v, pol) for k, v in targets.items()}
                d["D152_OD_by_N"] = dmin(targets["D152_OD"], nit)
                rec["ligands"].append({
                    "code": r.name, "ligand_chain": lch.name, "protein_chain": ch.name, "n_heavy": len(heavy),
                    "nucleotide": r.name in NUCLEOTIDES, "d_hinge_min_A": float(d_hinge),
                    "atp_site": bool(d_hinge <= 4.0), "altlocs": sorted({a.altloc for a in r if a.altloc != "\0"}),
                    "d_min_A": d,
                    "basin1_signature": bool(d["S194_O"] is not None and d["S194_O"] <= HB
                                             and d["N195_side"] is not None and d["N195_side"] <= HB),
                    "basin1_partial": bool(d["S194_O"] is not None and d["S194_O"] <= HB),
                    "basin2_signature": bool(d["S150_OG"] is not None and d["S150_OG"] <= HB
                                             and d["D152_OD_by_N"] is not None and d["D152_OD_by_N"] <= SALT),
                    "basin2_partial": bool((d["S150_OG"] is not None and d["S150_OG"] <= HB)
                                           or (d["D152_OD_by_N"] is not None and d["D152_OD_by_N"] <= SALT)),
                })
    return rec


def kabsch(P: np.ndarray, Q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pc, qc = P.mean(0), Q.mean(0)
    U, _s, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, qc - R @ pc


def model_basins(n: int, seed: int) -> dict:
    """Basin mean structures of the i.i.d. cell in the frame of the basin-1 mean pocket: pocket C-alpha (UniProt
    numbers) and FZC heavy atoms. Rows as in ``flagged_numbers.mek1`` (seeded draws per basin)."""
    from scripts.progress_report.convergence_basins import basin_of
    from scripts.progress_report.flagged_numbers import MEK_OFFSET, MEK_POCKET, fit_all, sample
    from scripts.progress_report.render_paper_insets import LIVE, Terminal

    rng = np.random.default_rng(seed)
    T = Terminal(LIVE / "mek1/iid")
    B = json.loads((_REPO / "outputs/analysis/basin_fes/mek1.json").read_text())
    lab, _flat = basin_of(T.cv, T.names, B)
    idx = T.atom_index()
    lig_chain = next(c for (c, _r, a) in idx if a == "N24")
    lig = {a: i for (c, _r, a), i in idx.items() if c == lig_chain and not a.startswith("H")}
    prot_ca = {r: i for (c, r, a), i in idx.items() if c != lig_chain and a == "CA"}
    pocket = np.array([prot_ca[p - MEK_OFFSET] for p in MEK_POCKET])
    rows = {k: sample(np.flatnonzero(lab == k), n, rng) for k in (1, 2)}
    X = {k: T.coords(r) for k, r in rows.items()}
    ref = X[1][0][pocket]
    for _ in range(2):
        X = {k: fit_all(x, pocket, ref) for k, x in X.items()}
        ref = X[1][:, pocket].mean(0)
    names = sorted(lig)
    return {"pocket_uniprot": MEK_POCKET, "pocket_ca": ref, "lig_names": names,
            "lig": {k: x.mean(0)[[lig[a] for a in names]] for k, x in X.items()},
            "n_rows": {k: int(len(r)) for k, r in rows.items()}, "n_basin": {k: int((lab == k).sum()) for k in (1, 2)}}


def site_overlap(path: Path, mb: dict) -> list[dict]:
    """Each ligand of an entry, superposed on the model's mean pocket: distance from the model's amine (N24) in each
    basin to the ligand's nearest heavy and polar atom, and the fraction of FZC heavy atoms with a ligand atom within
    1.5 A (per basin)."""
    st = gemmi.read_structure(str(path))
    model = st[0]
    out = []
    for ch in model:
        ca = {r.seqid.num: r.find_atom("CA", "*") for r in ch if r.find_atom("CA", "*") is not None}
        if not all(p in ca for p in mb["pocket_uniprot"]):
            continue
        P = np.array([ca[p].pos.tolist() for p in mb["pocket_uniprot"]])
        R, t = kabsch(P, mb["pocket_ca"])
        rmsd = float(np.sqrt((((P @ R.T + t) - mb["pocket_ca"]) ** 2).sum(1).mean()))
        for lch in model:
            for r in lch:
                if r.het_flag != "H" or r.name in ADDITIVES:
                    continue
                heavy = [a for a in r if a.element.name != "H"]
                if len(heavy) < 8:
                    continue
                L = np.array([a.pos.tolist() for a in heavy]) @ R.T + t
                pol = np.array([a.element.name in ("N", "O") for a in heavy])
                if np.linalg.norm(L[:, None] - mb["lig"][1][None], axis=-1).min() > 6.0:
                    continue  # not in this chain's FZC site
                rec = {"code": r.name, "protein_chain": ch.name, "ligand_chain": lch.name, "pocket_ca_rmsd_A": rmsd,
                       "nucleotide": r.name in NUCLEOTIDES}
                i24 = mb["lig_names"].index("N24")
                for k in (1, 2):
                    n24 = mb["lig"][k][i24]
                    d = np.linalg.norm(L - n24, axis=1)
                    dd = np.linalg.norm(mb["lig"][k][:, None] - L[None], axis=-1)
                    ip = np.flatnonzero(pol)
                    rec[f"basin{k}"] = {"n24_nearest_heavy_A": float(d.min()),
                                        "n24_nearest_polar_A": float(d[pol].min()) if pol.any() else None,
                                        "n24_nearest_polar_atom": heavy[ip[d[ip].argmin()]].name if pol.any() else None,
                                        "fzc_atoms_covered_1p5A": float((dd.min(1) <= 1.5).mean())}
                out.append(rec)
    return out


def site_summary(sites: list, suffix: str) -> dict:
    """Per basin and ligand kind (inhibitor or nucleotide): how close training ligands come to the model's amine."""
    out = {}
    for k in (1, 2):
        for kind, nuc in (("inhibitor", False), ("nucleotide", True)):
            v = [(p, s[f"basin{k}"]) for p, s in sites if s["nucleotide"] == nuc]
            if not v:
                continue
            pol = [x["n24_nearest_polar_A"] for _p, x in v if x["n24_nearest_polar_A"] is not None]
            best = min(v, key=lambda e: e[1]["n24_nearest_heavy_A"])
            near = [f"{p}:{x['n24_nearest_polar_atom']}" for p, x in v
                    if x["n24_nearest_polar_A"] is not None and x["n24_nearest_polar_A"] <= 1.5]
            cov = max(v, key=lambda e: e[1]["fzc_atoms_covered_1p5A"])
            out[f"basin{k}_{kind}{suffix}"] = {
                "n_ligands": len(v), "polar_within_1p5A": near,
                "n24_nearest_heavy_A_min": best[1]["n24_nearest_heavy_A"], "n24_nearest_heavy_entry": best[0],
                "n24_nearest_polar_A_q10_50": [float(np.percentile(pol, 10)), float(np.percentile(pol, 50))]
                if pol else None,
                "n_within_1A_polar": int(sum(x <= 1.0 for x in pol)),
                "n_within_1p5A_polar": int(sum(x <= 1.5 for x in pol)),
                "fzc_covered_max": cov[1]["fzc_atoms_covered_1p5A"], "fzc_covered_max_entry": cov[0]}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--download", action="store_true", help="fetch missing entries from RCSB")
    ap.add_argument("--model-sites", action="store_true",
                    help="also superpose every entry on the model's basin means (needs the i.i.d. terminal ensemble)")
    ap.add_argument("--n", type=int, default=2000, help="i.i.d. draws per basin for the basin means")
    a = ap.parse_args()
    mb = model_basins(a.n, 20261020) if a.model_sites else None
    ids = entries()
    res = {"cutoff": CUTOFF, "min_fident": MIN_FIDENT, "thresholds_A": {"hbond": HB, "salt_bridge": SALT},
           "n_entries": len(ids), "entries": {}, "missing": []}
    for pid, date in sorted(ids.items()):
        f = PDB / f"{pid}.cif.gz"
        if a.download:
            f = fetch(pid)
        if not f.is_file():
            res["missing"].append(pid)
            continue
        rec = score(f)
        rec["release_date"] = date
        if mb is not None:
            rec["model_sites"] = site_overlap(f, mb)
        res["entries"][pid] = rec
    inhib = [(p, l) for p, r in res["entries"].items() for l in r["ligands"] if l["atp_site"] and not l["nucleotide"]]
    res["summary"] = {
        "n_scored": len(res["entries"]),
        "n_entries_with_atp_site_inhibitor": len({p for p, _ in inhib}),
        "basin1_signature": sorted({p for p, l in inhib if l["basin1_signature"]}),
        "basin1_partial": sorted({p for p, l in inhib if l["basin1_partial"]}),
        "basin2_signature": sorted({p for p, l in inhib if l["basin2_signature"]}),
        "basin2_partial": sorted({p for p, l in inhib if l["basin2_partial"]}),
        "numbering_failed": sorted(p for p, r in res["entries"].items() if not any(c["numbering_ok"] for c in r["chains"])),
    }
    if mb is not None:
        res["model"] = {"cell": "outputs/ablation_5x11_af3/mek1/iid", "n_rows": mb["n_rows"], "n_basin": mb["n_basin"],
                        "frame": "pocket C-alpha (26 residues) of the basin-1 mean"}
        sites_all = [(p, s) for p, r in res["entries"].items() for s in r.get("model_sites", [])]
        for suffix, excl in (("", set()), ("_leave_out_7XLP_7XNC", LEAVE_OUT)):
            res["summary"].update(site_summary([(p, s) for p, s in sites_all if p not in excl], suffix))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1))
    print(json.dumps(res["summary"], indent=1))
    print("missing", res["missing"])


if __name__ == "__main__":
    main()
