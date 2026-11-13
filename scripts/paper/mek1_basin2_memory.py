"""Is the second MAP2K1-FZC basin a pose that some training structure holds?

FZC itself occurs in one PDB entry (7XLP), so the test is made on every training system that Runs N' Poses lists as
similar to 7XLP (``data/sucos_refs/7xlp__1__1.A__1.B.rnp_neighbours.csv``, released before Boltz-2's cutoff of
1 Jun 2023; 4,289 systems, mostly other kinases). Each system's protein is aligned onto the model's MEK1 (state 2)
with the structure-refined alignment of the SuCOS bundle builder, superposed on the pocket residues, and its ligand
is carried into the model frame. State 1 is superposed onto state 2 through the same pocket residues, so the two
poses are compared with every training ligand in one frame. Per ligand we record how close a nitrogen, a polar atom
and any heavy atom come to the amine of each state, and how much of the aminocyclohexyl ring and of the whole of FZC
its atoms cover.

    PYTHONPATH=src pixi run python -m scripts.paper.mek1_basin2_memory scan [--workers 4]
    PYTHONPATH=src pixi run python -m scripts.paper.mek1_basin2_memory report
Writes outputs/analysis/mek1_basin2_memory_20261113/{scan.csv, ligands.npz, frame.json, report.json}.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
NEIGH = REPO / "data/sucos_refs/7xlp__1__1.A__1.B.rnp_neighbours.csv"
STRUCT = REPO / "outputs/analysis/landscape_states/structures"
OUT = REPO / "outputs/analysis/mek1_basin2_memory_20261113"
CUTOFF = "2023-06-01"
RING = ["C19", "C20", "C21", "C22", "C23", "C25", "N24"]  # 3-aminocyclohexyl ring of FZC with its amine
AMINE = "N24"
POCKET_R = 10.0  # model residues with a C-alpha this close to FZC define the superposition frame
COVER_R = 1.5


def _sr():
    from tps_cofolding.physics.cv import sucos_reference as sr  # noqa: PLC0415

    return sr


def model_frame() -> dict:
    """State 2 as the frame; state 1's ligand carried into it through the pocket C-alphas."""
    sr = _sr()
    (c2,), (l2,) = sr.read_system(STRUCT / "mek1_S2.cif", ligand_code="FZC")
    (c1,), (l1,) = sr.read_system(STRUCT / "mek1_S1.cif", ligand_code="FZC")
    assert c1.seq == c2.seq and l1.names == l2.names
    d = np.linalg.norm(c2.ca[:, None] - l2.xyz[None], axis=-1).min(1)
    pocket = np.where(d < POCKET_R)[0]
    rot, cm, ct = sr._kabsch(c1.ca[pocket], c2.ca[pocket])
    l1_in2 = (l1.xyz - cm) @ rot.T + ct
    ca1_in2 = (c1.ca - cm) @ rot.T + ct
    return {"chain": c2, "pocket": pocket, "names": l2.names, "elements": l2.elements, "S2": l2.xyz, "S1": l1_in2,
            "pocket_rmsd_S1_S2": float(np.sqrt(((ca1_in2[pocket] - c2.ca[pocket]) ** 2).sum(1).mean()))}


_F: dict = {}


def _init() -> None:
    _F.update(model_frame())


def _one_entry(job: tuple[str, list[dict]]) -> list[dict]:
    """All systems of one PDB entry (one download)."""
    sr = _sr()
    pdb, rows = job
    out = []
    try:
        path = sr.entry_path(pdb)
    except Exception as exc:  # noqa: BLE001
        return [{"system": r["target_system"], "status": f"fetch: {type(exc).__name__}"} for r in rows]
    q = _F["chain"]
    pocket = set(_F["pocket"].tolist())
    names = _F["names"]
    ring = [names.index(n) for n in RING]
    am = names.index(AMINE)
    for r in rows:
        sid = r["target_system"]
        base = {"system": sid, "pdb": pdb.upper(), "release": r["target_release_date"],
                "protein_fident": float(r["protein_fident_max"]), "tanimoto": float(r["topological_tanimoto"] or "nan"),
                "sucos_shape_xtal": float(r["sucos_shape"] or "nan")}
        try:
            _, _, rec, lig = sr.rnp_system_parts(sid)
            chains, ligs = sr.read_system(path, receptor_subchains=rec, ligand_subchains=lig)
        except Exception as exc:  # noqa: BLE001
            out.append({**base, "status": f"read: {type(exc).__name__}"})
            continue
        best = None
        for rc in chains:
            pairs, tm = sr.structure_refined_alignment(q, rc)
            if best is None or tm > best[1]:
                best = (pairs, tm, rc)
        if best is None or best[1] < 0.3 or not ligs:
            out.append({**base, "status": "no alignment" if ligs else "no ligand"})
            continue
        pairs, tm, rc = best
        pp = [(a, b) for a, b in pairs if a in pocket]
        if len(pp) < 8:
            out.append({**base, "status": "pocket not aligned", "tm": tm})
            continue
        qi = np.asarray([a for a, _ in pp])
        ri = np.asarray([b for _, b in pp])
        # two rounds: drop pairs further than 3 A after the first superposition (loops that differ between kinases)
        for _ in range(2):
            rot, cm, ct = sr._kabsch(rc.ca[ri], q.ca[qi])
            dev = np.linalg.norm((rc.ca[ri] - cm) @ rot.T + ct - q.ca[qi], axis=1)
            keep = dev < 3.0
            if keep.sum() < 8 or keep.all():
                break
            qi, ri = qi[keep], ri[keep]
        rot, cm, ct = sr._kabsch(rc.ca[ri], q.ca[qi])
        dev = np.linalg.norm((rc.ca[ri] - cm) @ rot.T + ct - q.ca[qi], axis=1)
        for k, lg in enumerate(ligs):
            heavy = [i for i, e in enumerate(lg.elements) if e not in {"H", "D"}]
            if len(heavy) < 4:
                continue
            xyz = (lg.xyz[heavy] - cm) @ rot.T + ct
            el = [lg.elements[i] for i in heavy]
            nm = [lg.names[i] for i in heavy]
            isn = np.asarray([e == "N" for e in el])
            ispol = np.asarray([e in {"N", "O"} for e in el])
            row = {**base, "status": "ok", "tm": round(tm, 3), "n_pocket_pairs": int(len(qi)),
                   "pocket_rmsd": round(float(np.sqrt((dev ** 2).mean())), 3), "ligand": lg.code, "lig_index": k,
                   "n_heavy": len(heavy)}
            for s in ("S1", "S2"):
                P = _F[s]
                d = np.linalg.norm(P[:, None] - xyz[None], axis=-1)  # (33, n)
                da = d[am]
                row[f"d_any_{s}"] = round(float(da.min()), 3)
                row[f"d_N_{s}"] = round(float(da[isn].min()), 3) if isn.any() else 99.0
                row[f"d_polar_{s}"] = round(float(da[ispol].min()), 3) if ispol.any() else 99.0
                j = int(np.argmin(np.where(ispol, da, 99.0))) if ispol.any() else -1
                row[f"polar_atom_{s}"] = f"{el[j]}:{nm[j]}" if j >= 0 else ""
                row[f"ring_cover_{s}"] = round(float((d[ring].min(1) < COVER_R).mean()), 3)
                row[f"full_cover_{s}"] = round(float((d.min(1) < COVER_R).mean()), 3)
            row["_xyz"] = xyz.astype(np.float32)
            row["_el"] = el
            row["_nm"] = nm
            out.append(row)
    return out


def scan(workers: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    jobs: dict[str, list[dict]] = defaultdict(list)
    with NEIGH.open() as fh:
        for row in csv.DictReader(fh):
            if row["target_release_date"] < CUTOFF:
                jobs[row["target_system"][:4]].append(row)
    print(f"{sum(map(len, jobs.values()))} systems in {len(jobs)} entries", flush=True)
    rows = []
    with Pool(workers, initializer=_init) as pool:
        for i, res in enumerate(pool.imap_unordered(_one_entry, sorted(jobs.items()), chunksize=4)):
            rows += res
            if (i + 1) % 200 == 0:
                print(f"  {i + 1} entries, {len(rows)} rows", flush=True)
    keys = [k for k in dict.fromkeys(k for r in rows for k in r) if not k.startswith("_")]
    with (OUT / "scan.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys})
    ok = [r for r in rows if r.get("status") == "ok"]
    np.savez_compressed(
        OUT / "ligands.npz",
        key=np.asarray([f"{r['system']}|{r['lig_index']}|{r['ligand']}" for r in ok]),
        offsets=np.cumsum([0] + [len(r["_xyz"]) for r in ok]),
        xyz=np.concatenate([r["_xyz"] for r in ok]),
        el=np.asarray([e for r in ok for e in r["_el"]]),
        name=np.asarray([n for r in ok for n in r["_nm"]]),
    )
    _init()
    json.dump({"names": _F["names"], "elements": _F["elements"], "S1": _F["S1"].tolist(), "S2": _F["S2"].tolist(),
               "pocket_residues_model_numbering": (_F["pocket"] + 1).tolist(),
               "pocket_rmsd_S1_S2": _F["pocket_rmsd_S1_S2"]}, (OUT / "frame.json").open("w"))
    status = defaultdict(int)
    for r in rows:
        status[r.get("status", "?")] += 1
    print(dict(status), flush=True)


_Q: dict = {}


def _score_init() -> None:
    sr = _sr()
    fr = json.load((OUT / "frame.json").open())
    base = sr.ccd_mol("FZC")
    for s in ("S1", "S2"):
        _Q[s] = sr.mol_with_coords(base, fr["names"], np.asarray(fr[s]))


def _score(job: tuple[str, str, list[str], np.ndarray]) -> dict:
    """In-place SuCOS of both states against one training ligand, and the chemistry of its nitrogens and oxygens."""
    from rdkit import Chem  # noqa: PLC0415

    from tps_cofolding.physics.cv.rdkit_exact import oracle  # noqa: PLC0415

    sr = _sr()
    key, code, names, xyz = job
    out: dict = {"key": key}
    try:
        mol = sr.mol_with_coords(sr.ccd_mol(code), names, xyz)
    except Exception as exc:  # noqa: BLE001  (missing atoms, odd components)
        out["error"] = type(exc).__name__
        return out
    amine = Chem.MolFromSmarts("[NX3;!$(N-C=[O,S,N]);!$(N-a);!$(N-S);!$(N=*)]")
    cation = Chem.MolFromSmarts("[NX4+,$([NX3]-C(=[NH2+])),$([NX3]=C)]")
    kinds = {}
    hits_a = {i for (i,) in mol.GetSubstructMatches(amine)}
    hits_c = {i for (i,) in mol.GetSubstructMatches(cation)}
    for a in mol.GetAtoms():
        if a.GetSymbol() == "N":
            k = "amine" if a.GetIdx() in hits_a else "cation" if a.GetIdx() in hits_c else "aromatic N" if a.GetIsAromatic() else "amide/other N"
        elif a.GetSymbol() == "O":
            nb = [n.GetSymbol() for n in a.GetNeighbors()]
            k = "hydroxyl" if a.GetDegree() == 1 and a.GetTotalNumHs() >= 1 and "P" not in nb and "S" not in nb else "phosphate/sulfate O" if ("P" in nb or "S" in nb) else "ether O" if a.GetDegree() == 2 else "carbonyl/carboxylate O"
        else:
            continue
        kinds[a.GetProp("_Name")] = k
    out["kinds"] = kinds
    for s in ("S1", "S2"):
        try:
            su, fm, pr = oracle.sucos_score(_Q[s], mol)
            out[f"sucos_{s}"], out[f"feat_{s}"], out[f"protrude_{s}"] = float(su), float(fm), float(pr)
        except Exception as exc:  # noqa: BLE001
            out["error"] = f"sucos: {type(exc).__name__}"
    return out


def score(workers: int) -> None:
    z = np.load(OUT / "ligands.npz")
    off = z["offsets"]
    jobs = []
    for i, key in enumerate(z["key"]):
        a, b = int(off[i]), int(off[i + 1])
        jobs.append((str(key), str(key).split("|")[2], [str(n) for n in z["name"][a:b]], z["xyz"][a:b].astype(float)))
    res = []
    with Pool(workers, initializer=_score_init) as pool:
        for i, r in enumerate(pool.imap_unordered(_score, jobs, chunksize=8)):
            res.append(r)
            if (i + 1) % 500 == 0:
                print(f"  {i + 1} / {len(jobs)}", flush=True)
    json.dump(res, (OUT / "scores.json").open("w"))
    print("scored", sum("sucos_S2" in r for r in res), "of", len(res), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["scan", "score"])
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if str(REPO / "src") not in sys.path:
        sys.path.insert(0, str(REPO / "src"))
    scan(a.workers) if a.cmd == "scan" else score(a.workers)
