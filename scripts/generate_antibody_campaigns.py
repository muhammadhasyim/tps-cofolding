#!/usr/bin/env python
"""Campaigns of the antibody studies: rituximab Fv (CDR-H3), rituximab IgG1 (hinge), NISTmAb Fv (rigid-H3 control).

Each cell clones the EF-Tu switch cell of its method on the protein-only input (``oneopes_eftu_apo_*``: same
sampler, recipe, 40 kJ/mol barrier, occupancy freeze off) and sets, per system (``scripts/prep_antibody.py``):

* the Boltz-2 input, its prep directory and topology;
* the reference states (``cache/antibody/refs/reference_states.json``) and, for the IgG, ``study.domains``;
* the bias plane and the recorded CVs:

  ``rituximab_fv``    bias ``rmsd_to_apo_h3`` x ``rmsd_to_pep_h3``; records ``rmsd_to_cd20_h3`` too
  ``nistmab_fv``      bias ``rmsd_to_xtal_h3`` (one deposited H3 state: the control should stay near it)
  ``rituximab_igg1``  bias ``domain_distance_fab1_fab2`` x ``domain_angle_fab1_fc_fab2``; records the Fab-Fc
                      distances, ``rg`` and the three H3 states on both arms

* grids and kernel floors for each CV's scale (H3 states are 0.19-0.26 nm apart; the hinge spans 6-12 nm and
  40-80 degrees in tomography and crystals);
* walkers by the matrix's inverse-atom rule for the Fv cells; for the IgG, ``--igg-walkers`` (set from the memory
  probe; the inverse-atom rule gives 40).

The composite cell needs a tilt ladder at about 1 nat between rungs that leaves 15% of the slots on the base rung.
The Fv ladders fit 148 slots. The IgG (about 10,400 atoms) needs about 210 rungs, so its composite cell is written
only when such a ladder is reachable at <= 2 nat per rung; otherwise it is skipped and reported.

    pixi run python scripts/generate_antibody_campaigns.py [--igg-walkers N]
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
for p in (REPO / "scripts", REPO / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import compose_tilt_composites as ctc  # noqa: E402
from ablation_5x11_campaigns import ablation_slot_count, write_campaign_yaml  # noqa: E402
from plan_tilt_ladders import PILOT_DOF, PLAN_PATH, fit_q_per_dof, ladder_shifts  # noqa: E402
from prep_antibody import PREP_DIR, REFS_DIR, SYSTEMS, yaml_path  # noqa: E402

OUT = REPO / "data/campaigns/studies/antibody"
TEMPLATE = REPO / "data/campaigns/studies/eftu_switch"
#: method -> the file suffix of the EF-Tu cell it is cloned from (and of the cell written here)
SRC = {"iid": "iid", "opes_explore": "opes_explore", "composite_explore": "opes_composite_pt_explore"}
BIAS = {
    "rituximab_fv": ["rmsd_to_apo_h3", "rmsd_to_pep_h3"],
    "nistmab_fv": ["rmsd_to_xtal_h3"],
    "rituximab_igg1": ["domain_distance_fab1_fab2", "domain_angle_fab1_fc_fab2"],
}
H3_IGG = [f"rmsd_to_{s}_h3_{arm}" for arm in ("a", "b") for s in ("apo", "pep", "cd20")]
EXTRA_DUMP = {
    "rituximab_fv": ["rmsd_to_cd20_h3"],
    "nistmab_fv": [],
    "rituximab_igg1": ["domain_distance_fab1_fc", "domain_distance_fab2_fc", "rg", *H3_IGG],
}
#: (grid min, max, bins, KDE sigma, OPES sigma floor) per CV; rmsd_to_*, domain_distance_* and rg in nm,
#: domain_angle_* in degrees.
H3_GRID = (0.0, 1.0, 100, 0.01, 0.01)
GRIDS = {
    "domain_distance_fab1_fab2": (3.0, 16.0, 130, 0.2, 0.1),
    "domain_distance_fab1_fc": (3.0, 16.0, 130, 0.2, 0.1),
    "domain_distance_fab2_fc": (3.0, 16.0, 130, 0.2, 0.1),
    "domain_angle_fab1_fc_fab2": (0.0, 180.0, 90, 3.0, 2.0),
    "rg": (3.5, 7.5, 80, 0.05, 0.05),
}
FV_SLOTS = 148
MAX_TILT_KL = 2.0


def grid(cv: str) -> tuple[float, float, int, float, float]:
    return GRIDS.get(cv, H3_GRID)


def _pad32(n: int) -> int:
    return (n + 31) // 32 * 32


def _reference_states(system: str) -> dict:
    report = json.loads((REFS_DIR / "reference_states.json").read_text())
    return report[system]["reference_states"]


#: Share of a composite cell's slots kept off the tilt rungs (the EF-Tu cells keep 30 of 148 on the base rung).
BASE_SHARE = 0.15


def _composite_ladder(atoms: int, total: int) -> tuple[list[float], float] | None:
    """Tilt rungs at the smallest spacing (from the plan's 1 nat, in 0.1 nat steps) that leaves ``BASE_SHARE``
    of the slots for the base rung."""
    plan = json.loads(Path(PLAN_PATH).read_text())
    q = fit_q_per_dof(plan, PILOT_DOF)
    kl = float(plan.get("target_kl", 1.0))
    while kl <= MAX_TILT_KL + 1e-9:
        shifts = ladder_shifts(q_per_dof=q, dof=3.0 * atoms, shift_max=float(plan.get("shift_max", -0.2)), target_kl=kl)
        if len(shifts) <= int(total * (1.0 - BASE_SHARE)):
            return shifts, kl
        kl = round(kl + 0.1, 1)
    return None


def campaign(system: str, method: str, igg_walkers: int) -> tuple[dict, str] | None:
    src = yaml.safe_load((TEMPLATE / f"oneopes_eftu_apo_{SRC[method]}.yaml").read_text())
    doc = copy.deepcopy(src)
    systems = json.loads((PREP_DIR / "systems.json").read_text())
    rec = systems[system]
    doc["name"] = f"oneopes_{system}_{method}"
    sysb = doc["system"]
    sysb["boltz_yaml"] = str(yaml_path(system).relative_to(REPO))
    sysb["boltz_prep_dir"] = rec["prep_dir"]
    sysb["use_msa_server"] = False
    st = doc["study"]
    st["topo_npz"] = rec["topo_npz"]
    st["reference_states"] = _reference_states(system)
    st.pop("xtal", None)
    if "domains" in rec:
        st["domains"] = rec["domains"]
    bias, dump = BIAS[system], BIAS[system] + EXTRA_DUMP[system]
    b = doc["bias"]
    b["cvs"] = list(bias)
    b["params"]["sigma_min"] = [grid(c)[4] for c in bias]
    fes = st["fes"]
    fes["reweight_cv"] = bias[0]
    fes["cv_names"] = list(bias)
    fes.update(dump_cvs=dump, dump_grid_min=[grid(c)[0] for c in dump], dump_grid_max=[grid(c)[1] for c in dump],
               dump_n_bins=[grid(c)[2] for c in dump], dump_sigma=[grid(c)[3] for c in dump])
    fes["grid_min"], fes["grid_max"], fes["n_bins"] = grid(bias[0])[0], grid(bias[0])[1], grid(bias[0])[2]
    mf = fes.get("model_fes") or {}
    mf["profiles_1d"] = [{"cv": c, "grid_min": grid(c)[0], "grid_max": grid(c)[1], "n_bins": grid(c)[2],
                          "sigma": grid(c)[3]} for c in dump[:4]]
    mf["profiles_2d"] = [] if len(bias) < 2 else [{
        "cvs": list(bias), "grid_min": [grid(c)[0] for c in bias], "grid_max": [grid(c)[1] for c in bias],
        "n_bins": [grid(c)[2] for c in bias], "sigma": [grid(c)[3] for c in bias],
        "label": "hinge_plane" if system == "rituximab_igg1" else "h3_plane"}]
    fes["model_fes"] = mf
    st["occupancy_freeze"] = {**(st.get("occupancy_freeze") or {}), "enabled": False}
    atoms = int(rec["atoms"])
    note = ""
    if method.startswith("composite"):
        total = igg_walkers if system == "rituximab_igg1" else FV_SLOTS
        ladder = _composite_ladder(atoms, total)
        if ladder is None:
            return None
        shifts, kl = ladder
        doc = ctc.compose(doc, shifts, kernel=method.removeprefix("composite_"), total_walkers=total)
        doc["name"] = f"oneopes_{system}_{method}"
        problems = ctc.check(doc, total)
        if problems:
            raise SystemExit(f"{system}/{method}: " + "; ".join(problems))
        note = f", tilt ladder {len(shifts)} rungs at {kl} nat"
    else:
        cfgs = doc["replicas"]["configs"]
        assert len(cfgs) == 1, f"{system}/{method}: a single-rung source expected"
        cfgs[0]["n_walkers"] = (igg_walkers if system == "rituximab_igg1"
                                else ablation_slot_count(system, n_atoms=_pad32(atoms), family="boltz"))
    return doc, note


def path_for(system: str, method: str) -> Path:
    """File of a cell, with the method suffix the progress pipeline looks up (``METHOD_YAML_SUFFIX``)."""
    return OUT / f"oneopes_{system}_{SRC[method]}.yaml"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    rule = ablation_slot_count("rituximab_igg1", n_atoms=_pad32(10372), family="boltz")
    ap.add_argument("--igg-walkers", type=int, default=rule,
                    help=f"walkers of the IgG cells (from the memory probe; inverse-atom rule: {rule})")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for system in SYSTEMS:
        for method in SRC:
            built = campaign(system, method, args.igg_walkers)
            if built is None:
                print(f"{system}/{method}: skipped, no tilt ladder fits "
                      f"{int(args.igg_walkers * (1.0 - BASE_SHARE))} rungs at <= {MAX_TILT_KL} nat", flush=True)
                continue
            doc, note = built
            cfgs = doc["replicas"]["configs"]
            header = (
                "# Auto-generated by scripts/generate_antibody_campaigns.py; do not hand-edit.\n"
                f"# Antibody study, {system}/{method}: bias {doc['bias']['cvs']}, barrier "
                f"{doc['bias'].get('params', {}).get('barrier')}, occupancy freeze off, {len(cfgs)} rung(s), "
                f"{sum(int(c.get('n_walkers', 1)) for c in cfgs)} walkers{note}.\n"
            )
            write_campaign_yaml(path_for(system, method), header, doc)
            print(f"{path_for(system, method).name}: {len(cfgs)} rungs, "
                  f"{sum(int(c.get('n_walkers', 1)) for c in cfgs)} walkers{note}", flush=True)


if __name__ == "__main__":
    main()
