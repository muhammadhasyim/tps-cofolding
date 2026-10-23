#!/usr/bin/env python
"""OPES MetaD cells on the two states no CV of the matrix biased (20 Oct 2026, user approved): the active-like Src
kinase and DFG-out p38alpha.

* ``src_activation``: the Src construct of ``kinase`` (2SRC/1Y57), biased on the C-alpha RMSD to 1Y57 of the
  activation segment and, separately, of alphaC, both after superposing the kinase core. The matrix biased the two
  together against 2SRC and 1Y57; apart, the loop can open while alphaC stays out, the intermediate that simulations
  of Src and Hck pass through.
* ``p38_dfg``: ligand-free p38alpha (``p38_apo``), biased on the heavy-atom RMSD of Leu167-Phe169 to DFG-out (1KV2)
  and DFG-in (1A9U) after superposing the kinase core (``scripts/build_p38_dfg_references.py``).

Each YAML is its production parent with only the biased CVs, their grids, the name and seed changed, and the
occupancy freeze off (an exploring cell must not stop depositing before it reaches the state; as in the EF-Tu switch
cells). The parent's CVs stay as dump CVs, so the new surfaces map onto the paper's planes. Barrier 40 kJ/mol, as
every OPES cell of these two proteins.

    python scripts/generate_activation_campaigns.py
Writes data/campaigns/studies/activation/*.yaml.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "data/campaigns/studies/activation"
SEED = 20261020

SRC_CORE = [[186, 220], [241, 320], [354, 440]]
SRC_STATES = {
    "aloop_active": {"native_x1_npz": "cache/bm_targets/pilot/kinase_dfg_out_native_x1.npz",
                     "align_residues": SRC_CORE, "measure_residues": [[321, 353]], "atoms": "CA"},
    "ac_active": {"native_x1_npz": "cache/bm_targets/pilot/kinase_dfg_out_native_x1.npz",
                  "align_residues": SRC_CORE, "measure_residues": [[221, 240]], "atoms": "CA"},
}
DFG = json.loads((REPO / "cache/bm_targets/twosite/p38_dfg_frames.json").read_text())
P38_STATES = {
    "dfg_out": {"native_x1_npz": "cache/bm_targets/twosite/p38_dfg_out_native_x1.npz",
                "align_residues": DFG["align"], "measure_residues": DFG["measure"], "atoms": "heavy"},
    "dfg_in": {"native_x1_npz": "cache/bm_targets/twosite/p38_dfg_in_native_x1.npz",
               "align_residues": DFG["align"], "measure_residues": DFG["measure"], "atoms": "heavy"},
}
CELLS = {
    "src_activation": {"parent": "data/campaigns/studies/ablation_5x11/oneopes_kinase_dfg_opes_metad.yaml",
                       "states": SRC_STATES, "cvs": ["rmsd_to_aloop_active", "rmsd_to_ac_active"],
                       "grid": (0.0, 2.5), "sigma_min": 0.002,
                       "comment": "Src kinase, biased on the C-alpha RMSD to 1Y57 of the activation segment and of "
                                  "alphaC (kinase-core frame)"},
    "p38_dfg": {"parent": "data/campaigns/studies/twosite/oneopes_twosite_p38_apo_opes_metad.yaml",
                "states": P38_STATES, "cvs": ["rmsd_to_dfg_out", "rmsd_to_dfg_in"],
                "grid": (0.0, 1.5), "sigma_min": 0.002,
                "comment": "ligand-free p38alpha, biased on the heavy-atom RMSD of Leu167-Phe169 to DFG-out (1KV2) "
                           "and DFG-in (1A9U) (kinase-core frame)"},
}
N_BINS = 100
SIGMA = 0.01  # nm, kernel width of the stored 1-D/2-D surfaces


def build(key: str, cell: dict) -> dict:
    doc = yaml.safe_load((REPO / cell["parent"]).read_text())
    d = copy.deepcopy(doc)
    d["name"] = f"oneopes_activation_{key}_opes_metad"
    st = d["study"]
    st["seed"] = SEED
    st["occupancy_freeze"]["enabled"] = False
    st["reference_states"].update(cell["states"])
    old = list(doc["bias"]["cvs"])
    cvs = list(cell["cvs"])
    lo, hi = cell["grid"]
    fes = st["fes"]
    fes["reweight_cv"] = cvs[0]
    fes["cv_names"] = cvs
    # dump the new CVs on their grid and the parent's CVs on the parent's grid
    pidx = {c: i for i, c in enumerate(doc["study"]["fes"]["dump_cvs"])}
    fes["dump_cvs"] = cvs + old
    for k, new in (("dump_grid_min", lo), ("dump_grid_max", hi), ("dump_n_bins", N_BINS), ("dump_sigma", SIGMA)):
        fes[k] = [new, new] + [doc["study"]["fes"][k][pidx[c]] for c in old]
    fes["grid_min"], fes["grid_max"], fes["n_bins"] = lo, hi, N_BINS
    mf = fes["model_fes"]
    mf["profiles_1d"] = [{"cv": c, "grid_min": lo, "grid_max": hi, "n_bins": N_BINS, "sigma": SIGMA} for c in cvs]
    mf["profiles_2d"] = [{"cvs": cvs, "grid_min": [lo, lo], "grid_max": [hi, hi], "n_bins": [N_BINS, N_BINS],
                          "sigma": [SIGMA, SIGMA], "label": f"{key}_plane"},
                         {**doc["study"]["fes"]["model_fes"]["profiles_2d"][0]}]
    b = d["bias"]
    assert b["method"] == "opes_metad" and float(b["params"]["barrier"]) == 40.0, (key, b["params"]["barrier"])
    b["cvs"] = cvs
    b["params"]["sigma_min"] = [cell["sigma_min"], cell["sigma_min"]]
    return d


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for key, cell in CELLS.items():
        d = build(key, cell)
        path = OUT / f"oneopes_activation_{key}_opes_metad.yaml"
        head = (f"# Generated by scripts/generate_activation_campaigns.py; do not hand-edit.\n"
                f"# {cell['comment']}. Parent: {cell['parent']} (only CVs, grids, name, seed and the occupancy\n"
                f"# freeze changed). OPES MetaD, barrier 40 kJ/mol; capped at 5,000 rounds by the submission.\n")
        path.write_text(head + yaml.safe_dump(d, sort_keys=False))
        print("wrote", path.relative_to(REPO), "| cvs", d["bias"]["cvs"], "| dump", d["study"]["fes"]["dump_cvs"])


if __name__ == "__main__":
    main()
