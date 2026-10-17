#!/usr/bin/env python
"""Campaigns of the EF-Tu switch study: five input conditions x five methods, all on the domain-swing plane.

Each cell clones the seed-1 ``cryptic_swing`` cell of its method (same sampler, recipe and barrier of 40 kJ/mol)
and sets, per condition (``scripts/prep_eftu_switch.py``):

* the Boltz-2 input and its prep directory (protein chain A first, so the protein-only references hold);
* the bias plane ``rmsd_to_gdp_form`` / ``rmsd_to_gtp_form`` (unchanged), and the recorded CVs: the aurodox pocket
  (``rmsd_to_apo`` / ``rmsd_to_holo``), switch I against each form (``rmsd_to_{gtp,gdp}_switch1``), the pose of
  each ligand (``ligand_rmsd_<code>_xtal``) and, for the ternary complex, the tRNA (``trna_rmsd_xtal``,
  ``acceptor_rmsd_xtal``); every residue selection restricted to chain A;
* the occupancy freeze off (it froze the swing cells' bias at rounds 466-1,404);
* walkers by the matrix's inverse-atom rule, and for the composites a tilt ladder from the pilot's ``Q`` per degree
  of freedom (hottest rung -0.2, 1 nat between rungs) over 148 slots, 296 for the ternary complex, whose ~147 rungs
  would otherwise leave ~2 untempered walkers.

    pixi run python scripts/generate_eftu_switch_campaigns.py
"""
from __future__ import annotations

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
from prep_eftu_switch import CONDITIONS, POSE_REFS, PREP_DIR, XTAL_DIR, yaml_path  # noqa: E402

OUT = REPO / "data/campaigns/studies/eftu_switch"
SWING = REPO / "data/campaigns/studies/cryptic_swing"
#: method -> the seed-1 swing cell it is cloned from
SRC = {"iid": "iid", "opes_metad": "opes_metad", "opes_explore": "opes_explore",
       "composite_metad": "opes_composite_pt_metad", "composite_explore": "opes_composite_pt_explore"}
BIAS = ["rmsd_to_gdp_form", "rmsd_to_gtp_form"]
POCKET = ["rmsd_to_apo", "rmsd_to_holo"]
SWITCH1 = ["rmsd_to_gtp_switch1", "rmsd_to_gdp_switch1"]
#: switch I (effector region) in live numbering; superposed on domain I
SWITCH1_RESIDUES = [[45, 61]]
#: (grid min, max, bins, KDE sigma) of the recorded CVs; rmsd_to_* in nm, *_xtal in Angstrom. The two forms are
#: 3.78 nm apart on the swing plane and single predictions reach 4.2 nm from the GDP form (aurodox), past the 4 nm
#: of the cloned cryptic_swing grid. The pocket grids of the clone (rmsd_to_holo 2.11-2.18 nm) missed every sample
#: of the 2-round smoke run (0.47-0.76 nm), so they are set here too.
SWING_MAX = 5.0
GRIDS = {"rmsd_to_gdp_form": (0.0, SWING_MAX, 80, 0.1), "rmsd_to_gtp_form": (0.0, SWING_MAX, 80, 0.1),
         "rmsd_to_apo": (0.0, 1.0, 50, 0.04), "rmsd_to_holo": (0.0, 1.5, 60, 0.05),
         "rmsd_to_gtp_switch1": (0.0, 2.5, 64, 0.05), "rmsd_to_gdp_switch1": (0.0, 2.5, 64, 0.05),
         "pose": (0.0, 30.0, 60, 0.5),
         # aurodox is mostly misplaced: 1-35 A in the smoke run
         "ligand_rmsd_mau_xtal": (0.0, 40.0, 80, 0.5), "trna_rmsd_xtal": (0.0, 60.0, 60, 1.0), "acceptor_rmsd_xtal": (0.0, 40.0, 40, 1.0)}
TOTAL_SLOTS = {"eftu_ternary": 296}
DEFAULT_SLOTS = 148


def _systems() -> dict:
    return json.loads((PREP_DIR / "systems.json").read_text())


def _pad32(n: int) -> int:
    return (n + 31) // 32 * 32


def _with_chain(spec: dict) -> dict:
    return {**spec, "chain": "A"}


def dump_cvs(key: str) -> list[str]:
    pose = [f"ligand_rmsd_{code}_xtal" for code in POSE_REFS.get(key, {})]
    trna = ["trna_rmsd_xtal", "acceptor_rmsd_xtal"] if key == "eftu_ternary" else []
    return BIAS + POCKET + SWITCH1 + pose + trna


def campaign(key: str, method: str) -> dict:
    src = yaml.safe_load((SWING / f"oneopes_cryptic_swing_{SRC[method]}.yaml").read_text())
    doc = copy.deepcopy(src)
    systems = _systems()
    doc["name"] = f"oneopes_eftu_{key.removeprefix('eftu_')}_{method}"
    sysb = doc["system"]
    sysb["benchmark"] = "pilot"
    sysb["boltz_yaml"] = str(yaml_path(key).relative_to(REPO))
    sysb["boltz_prep_dir"] = systems[key]["prep_dir"]
    sysb["use_msa_server"] = False
    st = doc["study"]
    st["topo_npz"] = systems[key]["topo_npz"]
    rs = st["reference_states"]
    dom = json.loads((REPO / "cache/bm_targets/pilot/cryptic_domain_swing.json").read_text())
    rs["gtp_switch1"] = {"native_x1_npz": rs["gtp_form"]["native_x1_npz"], "align_residues": dom["measure"],
                         "measure_residues": SWITCH1_RESIDUES, "atoms": "CA"}
    rs["gdp_switch1"] = {"native_x1_npz": rs["gdp_form"]["native_x1_npz"], "align_residues": dom["measure"],
                         "measure_residues": SWITCH1_RESIDUES, "atoms": "CA"}
    st["reference_states"] = {name: _with_chain(spec) for name, spec in rs.items()}
    xtal = {}
    if key in POSE_REFS:
        xtal["references"] = {code: str((XTAL_DIR / f"{key}_{code}_{pid}.npz").relative_to(REPO))
                              for code, (pid, _chain) in POSE_REFS[key].items()}
    if key == "eftu_ternary":
        xtal["trna_reference"] = str((XTAL_DIR / "eftu_ternary_trna_1TTT.npz").relative_to(REPO))
    if xtal:
        st["xtal"] = xtal
    else:
        st.pop("xtal", None)
    fes = st["fes"]
    dump = dump_cvs(key)
    spec = {c: GRIDS[c] if c in GRIDS else GRIDS["pose"] for c in dump}
    fes.update(dump_cvs=dump, dump_grid_min=[spec[c][0] for c in dump], dump_grid_max=[spec[c][1] for c in dump],
               dump_n_bins=[spec[c][2] for c in dump], dump_sigma=[spec[c][3] for c in dump])
    mf = fes.get("model_fes") or {}
    mf["profiles_1d"] = [{"cv": c, "grid_min": spec[c][0], "grid_max": spec[c][1], "n_bins": spec[c][2],
                          "sigma": spec[c][3]} for c in dump[:4]]
    for p in mf.get("profiles_2d") or []:
        p.update(grid_max=[SWING_MAX, SWING_MAX], n_bins=[GRIDS[c][2] for c in p["cvs"]])
    fes["model_fes"] = mf
    fes["grid_max"] = SWING_MAX
    st["occupancy_freeze"] = {**(st.get("occupancy_freeze") or {}), "enabled": False}
    atoms = int(systems[key]["atoms"])
    if method.startswith("composite"):
        plan = json.loads(Path(PLAN_PATH).read_text())
        shifts = ladder_shifts(q_per_dof=fit_q_per_dof(plan, PILOT_DOF), dof=3.0 * atoms,
                               shift_max=float(plan.get("shift_max", -0.2)), target_kl=float(plan.get("target_kl", 1.0)))
        total = TOTAL_SLOTS.get(key, DEFAULT_SLOTS)
        doc = ctc.compose(doc, shifts, kernel=method.removeprefix("composite_"), total_walkers=total)
        doc["name"] = f"oneopes_eftu_{key.removeprefix('eftu_')}_{method}"
        problems = ctc.check(doc, total)
        if problems:
            raise SystemExit(f"{key}/{method}: " + "; ".join(problems))
    else:
        cfgs = doc["replicas"]["configs"]
        assert len(cfgs) == 1, f"{key}/{method}: a single-rung source expected"
        cfgs[0]["n_walkers"] = ablation_slot_count(key, n_atoms=_pad32(atoms), family="boltz")
    return doc


def path_for(key: str, method: str) -> Path:
    """File of a cell, with the method suffix the progress pipeline looks up (``METHOD_YAML_SUFFIX``)."""
    return OUT / f"oneopes_eftu_{key.removeprefix('eftu_')}_{SRC[method]}.yaml"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for key in CONDITIONS:
        for method in SRC:
            doc = campaign(key, method)
            cfgs = doc["replicas"]["configs"]
            header = (
                "# Auto-generated by scripts/generate_eftu_switch_campaigns.py; do not hand-edit.\n"
                f"# EF-Tu switch study, {key}/{method}: domain-swing plane, barrier "
                f"{doc['bias'].get('params', {}).get('barrier')}, occupancy freeze off, {len(cfgs)} rung(s), "
                f"{sum(int(c.get('n_walkers', 1)) for c in cfgs)} walkers ({cfgs[0].get('n_walkers')} on the base rung).\n"
            )
            write_campaign_yaml(path_for(key, method), header, doc)
            print(f"{path_for(key, method).name}: {len(cfgs)} rungs, base {cfgs[0].get('n_walkers')}, "
                  f"dump {doc['study']['fes']['dump_cvs']}", flush=True)


if __name__ == "__main__":
    main()
