#!/usr/bin/env python
"""Campaigns for the two-site ligand study: p38α with 4-FPP (PDB 2P5A, ligand GG5).

The crystal shows 4-FPP at the ATP site and at the C-lobe lipid pocket, 33 Å apart.
The question: does the model hold a second basin at the lipid pocket, and can the
sampler reach it? Two systems, each from the 1a9u ablation campaigns (same protein,
same MSA, same sampler settings):

``p38_gg5``       the ligand alone. i.i.d., OPES MetaD and OPES Explore, biased on the
                  ligand RMSD to its crystal pose at each site
                  (``ligand_rmsd_xtal``, ``ligand_rmsd_site2_xtal``).
``p38_sb2_gg5``   SB203580 co-folded as a blocker of the ATP site (the CAFE idea), 4-FPP
                  free. i.i.d. and OPES MetaD on the same two CVs of 4-FPP.

    pixi run python scripts/generate_twosite_campaigns.py
"""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "data/campaigns/studies/ablation_5x11"
OUT = REPO / "data/campaigns/studies/twosite"
CVS = ["ligand_rmsd_xtal", "ligand_rmsd_site2_xtal"]
DUMP = CVS + ["lddt_pli_xtal", "lddt_pli_site2_xtal"]
#: Å. The two crystal poses are 33 Å apart, so either RMSD spans 0 to about 40.
GRID_MIN, GRID_MAX, N_BINS, SIGMA = [0.0, 0.0], [40.0, 40.0], [80, 80], [0.5, 0.5]
#: Harmonic restraint on the RMSD to the lipid-pocket pose, V = kappa/2 * r^2 (kJ/mol per Å^2), centred on the pose.
#: OPES on the two RMSDs displaces the ligand around the ATP site without direction; a restraint pulls it one way,
#: and its samples reweight exactly (static bias). At 33 Å the pull is kappa * 33 kJ/mol per Å.
#: kappa 0.05 and 0.5 did not move the ligand in 30 rounds (it sits 0.6 Å from the ATP pose with a spread of
#: about 0.1 Å, so the model's restoring force beats a pull of up to 16 kJ/mol per Å); kappa 5 pulls ten times harder.
RESTRAINT_KAPPA = {"restraint_k0p5": 0.5, "restraint_k0p05": 0.05, "restraint_k5": 5.0, "restraint_k5_rho0p5": 5.0}
#: pCN correlation of the noise proposal for the variants that override the campaign's 0.8 (smaller = larger moves).
RESTRAINT_RHO = {"restraint_k5_rho0p5": 0.5}
#: OPES MetaD on the ATP-pose RMSD plus a pull (kJ/mol per Å^2) toward the lipid-pocket pose.
FLOOD_WALL_KAPPA = {"flood_wall_k0p5": 0.5, "flood_wall_k2": 2.0}
SYSTEMS = {
    "p38_gg5": ["iid", "opes_metad", "opes_explore", "opes_composite_pt_metad", "opes_composite_pt_explore", *RESTRAINT_KAPPA, *FLOOD_WALL_KAPPA],
    "p38_sb2_gg5": ["iid", "opes_metad", "opes_explore", "opes_composite_pt_metad", "opes_composite_pt_explore"],
    "p38_apo": ["iid", "opes_metad", "opes_explore", "opes_composite_pt_metad", "opes_composite_pt_explore"],
}

#: Ligand-free p38α (scripts/prep_p38_apo.py): the bias opens the pockets. Each CV is the heavy-atom RMSD (nm)
#: of a pocket's lining residues to the model's own ligand-bound conformation, superposed on the lobe around it.
#: On the bound ensembles rmsd_to_lipid_open reads 0.05 nm with the pocket occupied and 0.12 nm with it closed.
APO_CVS = ["rmsd_to_lipid_open", "rmsd_to_atp_holo"]
APO_STATES = {
    "lipid_open": {
        "native_x1_npz": "cache/bm_targets/twosite/p38_lipid_open_native_x1.npz",
        "align_residues": [[110, 185], [200, 226], [260, 285], [296, 320]],
        "measure_residues": [[r, r] for r in (188, 189, 194, 195, 229, 233, 239, 243, 246, 247, 248, 256, 288, 289, 290, 291, 293)],
        "atoms": "heavy",
    },
    "atp_holo": {
        "native_x1_npz": "cache/bm_targets/twosite/p38_atp_holo_native_x1.npz",
        "align_residues": [[10, 28], [38, 47], [52, 70], [74, 80], [85, 100], [108, 160]],
        "measure_residues": [[r, r] for r in (32, 35, 48, 50, 72, 81, 83, 101, 102, 103, 104, 105, 106, 165)],
        "atoms": "heavy",
    },
}
APO_GRID_MAX, APO_BINS, APO_SIGMA, APO_SIGMA_MIN = 0.5, 100, 0.005, 0.002


def apply_apo(doc: dict) -> dict:
    st = doc["study"]
    st.pop("xtal", None)
    st["native_cache_dir"] = "cache/bm_targets/twosite"
    st["reference_states"] = copy.deepcopy(APO_STATES)
    fes = st["fes"]
    two = lambda v: [v, v]  # noqa: E731
    fes.update(
        reweight_cv=APO_CVS[0], cv_names=list(APO_CVS), dump_cvs=list(APO_CVS),
        dump_grid_min=two(0.0), dump_grid_max=two(APO_GRID_MAX), dump_n_bins=two(APO_BINS), dump_sigma=two(APO_SIGMA),
        grid_min=0.0, grid_max=APO_GRID_MAX, n_bins=APO_BINS,
    )
    mf = fes.get("model_fes") or {}
    mf["profiles_1d"] = [{"cv": c, "grid_min": 0.0, "grid_max": APO_GRID_MAX, "n_bins": APO_BINS, "sigma": APO_SIGMA} for c in APO_CVS]
    mf["profiles_2d"] = [{"cvs": list(APO_CVS), "grid_min": two(0.0), "grid_max": two(APO_GRID_MAX), "n_bins": two(APO_BINS),
                          "sigma": two(APO_SIGMA), "label": "pocket_plane"}]
    fes["model_fes"] = mf
    bias = doc["bias"]
    bias["cvs"] = list(APO_CVS)
    if "sigma_min" in (bias.get("params") or {}):
        bias["params"]["sigma_min"] = two(APO_SIGMA_MIN)
    for cfg in doc["replicas"]["configs"]:
        if isinstance(cfg.get("sigma_min"), list):
            cfg["sigma_min"] = two(APO_SIGMA_MIN)
    return doc


def campaign(system: str, method: str) -> dict:
    # composite arms: the 1a9u tilt ladder (same protein, 9 atoms fewer, so the same path quadratic)
    base = "opes_metad" if method in RESTRAINT_KAPPA or method in FLOOD_WALL_KAPPA else method
    src = SRC.parent / "ablation_5x11_tilt" / f"oneopes_mdd_1a9u_{base}_tilt.yaml" if "composite" in method else SRC / f"oneopes_mdd_1a9u_{base}.yaml"
    doc = copy.deepcopy(yaml.safe_load(src.read_text()))
    doc["name"] = f"oneopes_twosite_{system}_{method}"
    sysb = doc["system"]
    sysb["benchmark"] = "twosite"
    sysb["boltz_yaml"] = f"data/boltz_yamls/twosite/{system}.yaml"
    sysb["boltz_prep_dir"] = "cache/boltz_prep/twosite"
    sysb["use_msa_server"] = False
    st = doc["study"]
    st["topo_npz"] = f"cache/boltz_prep/twosite/boltz_prep_{system}/processed/structures/{system}.npz"
    # no MD-convention reference pose for this system: the crystal-pose CVs carry their own references
    st.pop("reference_states", None)
    st.pop("native_cache_dir", None)
    st["xtal"] = {
        "reference": f"cache/xtal_refs/twosite_{system}/reference_copy_B.npz",
        "reference_site2": f"cache/xtal_refs/twosite_{system}/reference_copy_C.npz",
    }
    fes = st["fes"]
    fes.update(
        reweight_cv=CVS[0], cv_names=list(CVS), dump_cvs=list(DUMP),
        dump_grid_min=list(GRID_MIN), dump_grid_max=list(GRID_MAX), dump_n_bins=list(N_BINS), dump_sigma=list(SIGMA),
        grid_min=0.0, grid_max=40.0, n_bins=160,
    )
    mf = fes.get("model_fes") or {}
    mf["profiles_1d"] = [{"cv": c, "grid_min": 0.0, "grid_max": 40.0, "n_bins": 80, "sigma": 0.5} for c in CVS]
    mf["profiles_2d"] = [{"cvs": list(CVS), "grid_min": list(GRID_MIN), "grid_max": list(GRID_MAX), "n_bins": list(N_BINS),
                          "sigma": list(SIGMA), "label": "site_plane"}]
    fes["model_fes"] = mf
    bias = doc["bias"]
    bias["cvs"] = list(CVS)
    params = bias.get("params") or {}
    if "sigma_min" in params:
        params["sigma_min"] = [0.05, 0.05]
    for cfg in doc["replicas"]["configs"]:  # per-rung kernel settings of the composite ladder
        if isinstance(cfg.get("sigma_min"), list):
            cfg["sigma_min"] = [0.05, 0.05]
    bias["params"] = params
    if method in FLOOD_WALL_KAPPA:
        # Flood the ATP site with OPES MetaD on the RMSD to its pose alone, and give the displaced ligand a
        # direction: an upper wall at 0 on the RMSD to the lipid-pocket pose is a pull toward that pose. A second
        # wall keeps the ligand from leaving the protein (broken structures read thousands of Å).
        bias["cvs"] = [CVS[0]]
        if "sigma_min" in params:
            params["sigma_min"] = [0.05]
        bias["walls"] = [
            {"cv": CVS[1], "at": 0.0, "kappa": FLOOD_WALL_KAPPA[method], "kind": "upper"},
            {"cv": CVS[0], "at": 45.0, "kappa": 5.0, "kind": "upper"},
        ]
        st["occupancy_freeze"] = {"enabled": False}
    if method in RESTRAINT_KAPPA:
        bias.update(method="restraint", cvs=[CVS[1]], params={"at": 0.0, "kappa": RESTRAINT_KAPPA[method]})
        st["occupancy_freeze"] = {"enabled": False}
        if method in RESTRAINT_RHO:
            st["pcn"] = {**(st.get("pcn") or {}), "rho": RESTRAINT_RHO[method]}
    return doc


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for system, methods in SYSTEMS.items():
        for m in methods:
            doc = campaign(system, m)
            if system == "p38_apo":
                doc = apply_apo(doc)
            path = OUT / f"oneopes_twosite_{system}_{m}.yaml"
            head = (
                "# Auto-generated by scripts/generate_twosite_campaigns.py; do not hand-edit.\n"
                f"# Two-site study, {system}/{m}: 4-FPP on p38α, biased on its RMSD to the ATP-site and lipid-pocket crystal poses (2P5A).\n"
            )
            path.write_text(head + yaml.safe_dump(doc, sort_keys=False))
            b = doc["bias"]
            print(f"{path.relative_to(REPO)}: bias {b['method']} on {b['cvs']} params {b.get('params')}; "
                  f"walkers {doc['replicas']['configs'][0].get('n_walkers')}; study keys {sorted(doc['study'])}")


if __name__ == "__main__":
    main()
