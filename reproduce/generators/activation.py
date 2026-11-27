"""OPES MetaD on the two states no CV of the matrix biased: active-like Src and DFG-out p38alpha.

Writes ``<out>/activation/oneopes_activation_{src_activation,p38_dfg}_opes_metad.yaml``:

``src_activation``  the Src cell of the matrix (``matrix/oneopes_kinase_dfg_opes_metad.yaml``), biased on the
                    C-alpha RMSD to 1Y57 of the activation segment and, separately, of alphaC, both after superposing
                    the kinase core;
``p38_dfg``         the ligand-free p38alpha cell (``p38_two_site/oneopes_twosite_p38_apo_opes_metad.yaml``), biased
                    on the heavy-atom RMSD of Leu167-Phe169 to DFG-out (1KV2) and DFG-in (1A9U) after superposing the
                    kinase core (the frame of :data:`DFG`, ``p38_dfg_frames.json`` of the reference build).

Each file is its parent, read from ``<campaigns>``, with only the biased CVs, their grids, the name, the master
random seed and the occupancy freeze (off) changed; the parent's CVs stay as recorded CVs. Barrier 40 kJ/mol.

This is ``scripts/generate_activation_campaigns.py`` of the working repository (commit 2250fa4). Run after
``matrix`` and ``p38_two_site``:

    python -m reproduce.generators.activation --out reproduce/campaigns
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path

from reproduce.generators import common as c

SEED = 20261020
SRC_CORE = [[186, 220], [241, 320], [354, 440]]
SRC_STATES = {
    "aloop_active": {"native_x1_npz": f"{c.BM_TARGETS}/pilot/kinase_dfg_out_native_x1.npz",
                     "align_residues": SRC_CORE, "measure_residues": [[321, 353]], "atoms": "CA"},
    "ac_active": {"native_x1_npz": f"{c.BM_TARGETS}/pilot/kinase_dfg_out_native_x1.npz",
                  "align_residues": SRC_CORE, "measure_residues": [[221, 240]], "atoms": "CA"},
}
DFG = {"align": [[1, 27], [35, 57], [76, 161], [200, 226], [260, 285], [296, 320]], "measure": [[164, 166]]}
P38_STATES = {
    "dfg_out": {"native_x1_npz": f"{c.BM_TARGETS}/twosite/p38_dfg_out_native_x1.npz",
                "align_residues": DFG["align"], "measure_residues": DFG["measure"], "atoms": "heavy"},
    "dfg_in": {"native_x1_npz": f"{c.BM_TARGETS}/twosite/p38_dfg_in_native_x1.npz",
               "align_residues": DFG["align"], "measure_residues": DFG["measure"], "atoms": "heavy"},
}
CELLS = {
    "src_activation": {"parent": "reproduce/campaigns/matrix/oneopes_kinase_dfg_opes_metad.yaml",
                       "states": SRC_STATES, "cvs": ["rmsd_to_aloop_active", "rmsd_to_ac_active"],
                       "grid": (0.0, 2.5), "sigma_min": 0.002,
                       "comment": "Src kinase, biased on the C-alpha RMSD to 1Y57 of the activation segment and of "
                                  "alphaC (kinase-core frame)"},
    "p38_dfg": {"parent": "reproduce/campaigns/p38_two_site/oneopes_twosite_p38_apo_opes_metad.yaml",
                "states": P38_STATES, "cvs": ["rmsd_to_dfg_out", "rmsd_to_dfg_in"],
                "grid": (0.0, 1.5), "sigma_min": 0.002,
                "comment": "ligand-free p38alpha, biased on the heavy-atom RMSD of Leu167-Phe169 to DFG-out (1KV2) "
                           "and DFG-in (1A9U) (kinase-core frame)"},
}
N_BINS = 100
SIGMA = 0.01  # nm, kernel width of the stored 1-D/2-D surfaces


def build(key: str, cell: dict, campaigns: Path) -> dict:
    parent = Path(campaigns) / Path(cell["parent"]).relative_to("reproduce/campaigns")
    doc = c.read_yaml(parent)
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
    pidx = {cv: i for i, cv in enumerate(doc["study"]["fes"]["dump_cvs"])}
    fes["dump_cvs"] = cvs + old
    for k, new in (("dump_grid_min", lo), ("dump_grid_max", hi), ("dump_n_bins", N_BINS), ("dump_sigma", SIGMA)):
        fes[k] = [new, new] + [doc["study"]["fes"][k][pidx[cv]] for cv in old]
    fes["grid_min"], fes["grid_max"], fes["n_bins"] = lo, hi, N_BINS
    mf = fes["model_fes"]
    mf["profiles_1d"] = [{"cv": cv, "grid_min": lo, "grid_max": hi, "n_bins": N_BINS, "sigma": SIGMA} for cv in cvs]
    mf["profiles_2d"] = [{"cvs": cvs, "grid_min": [lo, lo], "grid_max": [hi, hi], "n_bins": [N_BINS, N_BINS],
                          "sigma": [SIGMA, SIGMA], "label": f"{key}_plane"},
                         {**doc["study"]["fes"]["model_fes"]["profiles_2d"][0]}]
    b = d["bias"]
    if b["method"] != "opes_metad" or float(b["params"]["barrier"]) != 40.0:
        raise SystemExit(f"{key}: the parent is not OPES MetaD at 40 kJ/mol")
    b["cvs"] = cvs
    b["params"]["sigma_min"] = [cell["sigma_min"], cell["sigma_min"]]
    return d


def run(out: Path, *, campaigns: Path | None = None) -> list[Path]:
    campaigns = Path(campaigns or out)
    written = []
    for key, cell in CELLS.items():
        header = (f"# Generated by scripts/generate_activation_campaigns.py; do not hand-edit.\n"
                  f"# {cell['comment']}. Parent: {cell['parent']} (only CVs, grids, name, seed and the occupancy\n"
                  f"# freeze changed). OPES MetaD, barrier 40 kJ/mol; capped at 5,000 rounds by the submission.\n")
        path = Path(out) / "activation" / f"oneopes_activation_{key}_opes_metad.yaml"
        written.append(c.write_plain_yaml(path, header, build(key, cell, campaigns)))
    return written


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True, help="campaign root; files go to <out>/activation/")
    ap.add_argument("--campaigns", type=Path, default=None, help="campaign root the parents are read from "
                    "(default: --out)")
    args = ap.parse_args(argv)
    for path in run(args.out, campaigns=args.campaigns):
        print("wrote", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
