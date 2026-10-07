#!/usr/bin/env python
"""Data of the progress page's two-site section (p38α with 4-FPP): ``outputs/analysis/twosite/page.json``.

Reads the cells under ``outputs/twosite_wrap`` and ``outputs/twosite`` (the furthest of the two per cell),
the AMBER scores (``outputs/analysis/twosite/energy.json``) and the renders.

    pixi run python -m scripts.progress_report.twosite_page
"""
from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.analyze_twosite import AT_SITE, cv_shares, ligand_places  # noqa: E402

WORK = REPO / "outputs/analysis/twosite"
CELLS = [
    ("p38_gg5", "iid", "4-FPP alone", "unbiased"),
    ("p38_sb2_gg5", "iid", "4-FPP, ATP site blocked by SB203580", "unbiased"),
    ("p38_gg5", "opes_metad", "4-FPP alone", "OPES MetaD on both RMSDs"),
    ("p38_gg5", "opes_explore", "4-FPP alone", "OPES Explore on both RMSDs"),
    ("p38_gg5", "opes_composite_pt_metad", "4-FPP alone", "Composite MetaD (tempered ladder), rung 0"),
    ("p38_gg5", "restraint_k0p05", "4-FPP alone", "Restraint toward the lipid-pocket pose, κ = 0.05"),
    ("p38_gg5", "restraint_k0p5", "4-FPP alone", "Restraint toward the lipid-pocket pose, κ = 0.5"),
    ("p38_gg5", "restraint_k5", "4-FPP alone", "Restraint toward the lipid-pocket pose, κ = 5"),
    ("p38_gg5", "restraint_k5_rho0p5", "4-FPP alone", "Restraint κ = 5, larger moves"),
    ("p38_gg5", "flood_wall_k0p5", "4-FPP alone", "OPES MetaD on the ATP-pose RMSD + wall toward the lipid pocket, κ = 0.5"),
    ("p38_gg5", "flood_wall_k2", "4-FPP alone", "OPES MetaD on the ATP-pose RMSD + wall toward the lipid pocket, κ = 2"),
]
ENERGY_ROWS = [
    ("lig_lj", "Ligand Lennard-Jones with its surroundings (kJ/mol)", 0),
    ("lig_coulomb", "Ligand Coulomb with its surroundings (kJ/mol)", 0),
    ("lig_strain", "Ligand bond and angle strain (kJ/mol)", 0),
    ("lig_min_dist", "Closest heavy-atom distance to the protein (Å)", 1),
    ("lig_contacts_4A", "Protein atoms within 4 Å of the ligand", 0),
    ("n_clash_atoms", "Clashing protein atoms", 1),
]


def best_cell(system: str, method: str) -> tuple[Path, dict] | None:
    best = None
    for root in ("outputs/twosite_wrap", "outputs/twosite"):
        cell = REPO / root / system / method
        sh = cv_shares(cell) if cell.is_dir() else None
        if sh and (best is None or sh["round"] > best[1]["round"]):
            best = (cell, sh)
    return best


def main() -> None:
    rows = []
    for system, method, label, how in CELLS:
        got = best_cell(system, method)
        if got is None:
            rows.append({"system": label, "sampling": how, "state": "no samples yet"})
            continue
        cell, sh = got
        pl = ligand_places(cell, "GG5") or {"clusters": [], "n_structures": 0}
        rows.append({
            "system": label, "sampling": how, "round": sh["round"], "n": sh["n"], "biased": sh["biased"], "ess": round(sh["ess"]),
            # Biased rows give the raw split of the samples drawn under the bias: the question they answer is
            # whether the sampler reaches the second site at all, and that does not depend on the reweighting.
            "site1": sh["count_site1"] / sh["n"], "site2": sh["count_site2"] / sh["n"], "other": sh["count_other"] / sh["n"],
            "n_site1": sh["count_site1"], "n_site2": sh["count_site2"], "n_other": sh["count_other"],
            "rmsd2_min": round(sh["rmsd2_min"], 1), "rmsd1_max": round(sh["rmsd1_max"], 1), "dropped_rounds": sh["artefact_rounds"],
            "n_structures": pl["n_structures"],
            "places": [{"share": c["share"], "n": c["n"], "residues": c["residues"]} for c in pl["clusters"][:4]],
        })
    energy = []
    ef = WORK / "energy.json"
    if ef.is_file():
        groups: dict[str, list[dict]] = {}
        for r in json.loads(ef.read_text()):
            if r.get("ok"):
                groups.setdefault(r["id"].split("|")[0], []).append(r)
        cols = [("p38_gg5/iid", "ATP site (ligand alone)"), ("p38_sb2_gg5/iid", "Lipid pocket (ATP site blocked)")]
        for key, name, nd in ENERGY_ROWS:
            row = {"name": name, "cells": []}
            for g, _ in cols:
                v = np.array([r[key] for r in groups.get(g, []) if key in r], dtype=float)
                row["cells"].append(None if not len(v) else [round(float(np.median(v)), nd), round(float(np.quantile(v, 0.1)), nd), round(float(np.quantile(v, 0.9)), nd)])
            energy.append(row)
        energy_cols = [c[1] + f" · {len(groups.get(c[0], []))} structures" for c in cols]
    else:
        energy_cols = []
    imgs = {}
    for tag in ("overview", "site1_atp", "site2_lipid"):
        p = WORK / "images" / f"{tag}.jpg"
        if p.is_file():
            imgs[tag] = "data:image/jpeg;base64," + base64.b64encode(p.read_bytes()).decode()
    notes = json.loads((Path(__file__).with_name("twosite_notes.json")).read_text()) if Path(__file__).with_name("twosite_notes.json").is_file() else {}
    out = {"at_site": AT_SITE, "rows": rows, "energy": energy, "energy_cols": energy_cols, "img": imgs, "notes": notes.get("notes", [])}
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "page.json").write_text(json.dumps(out, separators=(",", ":")))
    for r in rows:
        print({k: v for k, v in r.items() if k != "places"})
    print(f"wrote {WORK / 'page.json'}")


if __name__ == "__main__":
    main()
