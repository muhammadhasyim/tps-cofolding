#!/usr/bin/env python
"""Ligand-free p38α: Boltz prep and the two reference conformations its pocket-opening CVs read.

The references are the model's own ligand-bound conformations, taken from the unbiased two-site runs
(``outputs/twosite_wrap/{p38_gg5,p38_sb2_gg5}/iid``), each the saved structure nearest its run's mean:

``lipid_open``  protein with 4-FPP in the C-lobe lipid pocket (ATP site held by SB203580). Without a ligand
                the model fills this pocket with Trp194/Met195.
``atp_holo``    protein with 4-FPP in the ATP site.

``rmsd_to_lipid_open`` / ``rmsd_to_atp_holo`` superpose on the lobe around each pocket and read the heavy
atoms of its lining residues, so each falls as that pocket takes its ligand-bound shape.

    pixi run python scripts/prep_p38_apo.py
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

PROT = set("ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL".split())
OUT = REPO / "cache/bm_targets/twosite"
#: Lining residues (within 5 Å of 4-FPP in the model's bound structures), live numbering.
LIPID_POCKET = [188, 189, 194, 195, 229, 233, 239, 243, 246, 247, 248, 256, 288, 289, 290, 291, 293]
ATP_SITE = [32, 35, 48, 50, 72, 81, 83, 101, 102, 103, 104, 105, 106, 165]
#: Superposition frames: the C-lobe without the lipid-pocket elements; the N-lobe and hinge without the
#: glycine-rich loop and the site residues.
LIPID_ALIGN = [[110, 185], [200, 226], [260, 285], [296, 320]]
ATP_ALIGN = [[10, 28], [38, 47], [52, 70], [74, 80], [85, 100], [108, 160]]
SOURCES = {"lipid_open": "p38_sb2_gg5", "atp_holo": "p38_gg5"}


def kabsch(x, y):
    xc, yc = x.mean(0), y.mean(0)
    u, _, vt = np.linalg.svd((x - xc).T @ (y - yc))
    d = np.sign(np.linalg.det(u @ vt))
    return u @ np.diag([1, 1, d]) @ vt, xc, yc


def protein_frames(system: str):
    import gemmi

    d = sorted(glob.glob(str(REPO / f"outputs/twosite_wrap/{system}/iid/checkpoints/step_*/structures")))[-1]
    st = gemmi.read_structure(sorted(glob.glob(d + "/r000_w*.cif"))[0])
    atoms = [(res.name, res.seqid.num, a.name) for ch in st[0] for res in ch for a in res]
    prot = [i for i, a in enumerate(atoms) if a[0] in PROT]
    assert prot == list(range(len(prot))), "protein atoms are expected first in the dump"
    z = np.load(d + "/all_walkers.npz")
    return [atoms[i] for i in prot], z["coords"][z["replica_idx"] == 0][:, : len(prot)].astype(np.float64)


def main() -> None:
    from tps_cofolding.backends.boltz.inference import run_boltz_prep_for_yaml
    from tps_cofolding.io.boltz_npz_export import load_topo
    from tps_cofolding.physics.cv.live_atoms import LiveAtomTable

    run_dir = run_boltz_prep_for_yaml(REPO / "data/boltz_yamls/twosite/p38_apo.yaml", cache=Path.home() / ".boltz",
                                      boltz_prep_dir=REPO / "cache/boltz_prep/twosite")
    topo = run_dir / "processed/structures/p38_apo.npz"
    table = LiveAtomTable.from_boltz_structure(load_topo(topo)[0])
    live = [(str(table.res_name[i]), int(table.resseq[i]), str(table.atom_name[i])) for i in range(table.n_live)]
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {"topo_npz": str(topo.relative_to(REPO)), "n_live": int(table.n_live), "states": {}}
    refs = {}
    for state, system in SOURCES.items():
        atoms, x = protein_frames(system)
        if atoms != live:
            raise SystemExit(f"{system}: protein atoms of the dump do not match the ligand-free live layout")
        ca = np.array([i for i, a in enumerate(atoms) if a[2] == "CA"])
        fit = []
        for f in x:
            r, xc, yc = kabsch(f[ca], x[0][ca])
            fit.append((f - xc) @ r + yc)
        fit = np.array(fit)
        k = int(np.sqrt(((fit - fit.mean(0)) ** 2).sum(-1).mean(1)).argmin())  # nearest the mean structure
        refs[state] = x[k]
        path = OUT / f"p38_{state}_native_x1.npz"
        np.savez_compressed(
            path, x1=x[k][None].astype(np.float32), atom_mask=np.ones((1, len(atoms)), np.float32),
            cache_version=np.array("holo-v17"), x1_source=np.array("model_live_layout"), pdb_id=np.array("2P5A"),
            target_name=np.array(f"p38_{state}"), h_provenance=np.array(""),
        )
        summary["states"][state] = {"npz": str(path.relative_to(REPO)), "from": f"{system}/iid", "structure": k, "n_structures": len(x)}
        print(f"{state}: {path.relative_to(REPO)} (structure {k} of {len(x)} from {system})")

    # What the CVs read on the two bound ensembles: each must separate "its" ensemble from the other.
    resnum = np.array([a[1] for a in live])
    heavy = np.ones(len(live), bool)

    def cv(frames, ref, align, measure):
        a = np.zeros(len(live), bool)
        for lo, hi in align:
            a |= (resnum >= lo) & (resnum <= hi)
        m = np.isin(resnum, measure) & heavy
        out = []
        for f in frames:
            r, xc, yc = kabsch(f[a], ref[a])
            out.append(np.sqrt((((f[m] - xc) @ r + yc - ref[m]) ** 2).sum(-1).mean()))
        return np.array(out)

    for state, align, measure in (("lipid_open", LIPID_ALIGN, LIPID_POCKET), ("atp_holo", ATP_ALIGN, ATP_SITE)):
        row = {}
        for system in ("p38_sb2_gg5", "p38_gg5"):
            v = cv(protein_frames(system)[1], refs[state], align, measure)
            row[system] = [round(float(np.quantile(v, q)), 2) for q in (0.05, 0.5, 0.95)]
        summary["states"][state]["rmsd_angstrom_5_50_95"] = row
        print(f"rmsd_to_{state} (Å; 5%, median, 95%): lipid pocket occupied {row['p38_sb2_gg5']} | lipid pocket empty {row['p38_gg5']}")
    (OUT / "p38_apo_summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
