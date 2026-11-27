"""The EF-Tu input study: five input conditions x five methods, all biased on the domain-swing plane.

Writes ``<out>/eftu_inputs/oneopes_eftu_<condition>_<method>.yaml`` for the conditions ``apo`` (protein alone),
``gnp`` (+ GppNHp + Mg2+, as 1EXM), ``gdp`` (+ GDP + Mg2+, as 1TUI), ``ternary`` (+ GppNHp + Mg2+ + Phe-tRNA-Phe, as
1TTT) and ``aurodox`` (+ GDP + Mg2+ + aurodox, as 1HA3), and the methods iid, opes_metad, opes_explore,
opes_composite_pt_metad and opes_composite_pt_explore.

Each cell clones the EF-Tu domain-swing cell of its method (``<campaigns>/matrix/oneopes_cryptic_swing_*.yaml``)
and sets, per condition, the model input and its prepared structure (protein chain A first, so the protein-only
references hold), the recorded CVs (the aurodox pocket, switch I against each form, the pose of each ligand and, for
the ternary complex, the tRNA), every residue selection restricted to chain A, the occupancy freeze off, the walkers
by the matrix's inverse-atom rule and, for the composites, a tilt ladder from the pilot's ``Q`` per degree of
freedom over 148 walkers (296 for the ternary complex, whose 147 replicas would otherwise leave two untempered
walkers). The atom counts of the prepared structures are in :data:`SYSTEMS` (``systems.json`` of the input
preparation, ``reproduce/prepare/boltz_prep.py``).

This is ``scripts/generate_eftu_switch_campaigns.py`` of the working repository (commit 2250fa4). Run after
``cryptic_swing``:

    python -m reproduce.generators.eftu_inputs --out reproduce/campaigns
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

from reproduce.generators import common as c
from reproduce.generators.tilt import DOMAIN_SWING, PILOT_DOF

PREP = "reproduce/data/boltz_prep/eftu_switch"
XTAL_DIR = f"{c.XTAL_REFS}/eftu_switch"
#: condition -> (model input, prepared structure stem, real atoms of the prepared structure)
SYSTEMS = {
    "eftu_apo": ("eftu_cryptic", 3127),
    "eftu_gnp": ("eftu_gnp", 3160),
    "eftu_gdp": ("eftu_gdp", 3156),
    "eftu_ternary": ("eftu_ternary", 4797),
    "eftu_aurodox": ("eftu_aurodox", 3214),
}
#: ligand pose references: condition -> code -> (crystal, protein chain whose ligand copy is used)
POSE_REFS = {
    "eftu_gnp": {"gnp": ("1EXM", "A")},
    "eftu_gdp": {"gdp": ("1TUI", "A")},
    "eftu_ternary": {"gnp": ("1EXM", "A")},
    "eftu_aurodox": {"mau": ("1HA3", "B"), "gdp": ("1HA3", "B")},
}
#: method -> the domain-swing cell it is cloned from
SRC = {"iid": "iid", "opes_metad": "opes_metad", "opes_explore": "opes_explore",
       "composite_metad": "opes_composite_pt_metad", "composite_explore": "opes_composite_pt_explore"}
BIAS = ["rmsd_to_gdp_form", "rmsd_to_gtp_form"]
POCKET = ["rmsd_to_apo", "rmsd_to_holo"]
SWITCH1 = ["rmsd_to_gtp_switch1", "rmsd_to_gdp_switch1"]
#: switch I (effector region) in live numbering; superposed on domain I
SWITCH1_RESIDUES = [[45, 61]]
#: (grid min, max, bins, kernel width) of the recorded CVs; rmsd_to_* in nm, *_xtal in A.
SWING_MAX = 5.0
GRIDS = {"rmsd_to_gdp_form": (0.0, SWING_MAX, 80, 0.1), "rmsd_to_gtp_form": (0.0, SWING_MAX, 80, 0.1),
         "rmsd_to_apo": (0.0, 1.0, 50, 0.04), "rmsd_to_holo": (0.0, 1.5, 60, 0.05),
         "rmsd_to_gtp_switch1": (0.0, 2.5, 64, 0.05), "rmsd_to_gdp_switch1": (0.0, 2.5, 64, 0.05),
         "pose": (0.0, 30.0, 60, 0.5),
         "ligand_rmsd_mau_xtal": (0.0, 40.0, 80, 0.5), "trna_rmsd_xtal": (0.0, 60.0, 60, 1.0),
         "acceptor_rmsd_xtal": (0.0, 40.0, 40, 1.0)}
TOTAL_SLOTS = {"eftu_ternary": 296}
DEFAULT_SLOTS = 148


def _pad32(n: int) -> int:
    return (n + 31) // 32 * 32


def boltz_input(key: str) -> str:
    return f"reproduce/inputs/boltz/{SYSTEMS[key][0]}.yaml"


def topo_npz(key: str) -> str:
    stem = SYSTEMS[key][0]
    return f"{PREP}/{key}/boltz_prep_{stem}/processed/structures/{stem}.npz"


def dump_cvs(key: str) -> list[str]:
    pose = [f"ligand_rmsd_{code}_xtal" for code in POSE_REFS.get(key, {})]
    trna = ["trna_rmsd_xtal", "acceptor_rmsd_xtal"] if key == "eftu_ternary" else []
    return BIAS + POCKET + SWITCH1 + pose + trna


def campaign(key: str, method: str, campaigns: Path, plan: dict) -> dict:
    doc = copy.deepcopy(c.read_yaml(Path(campaigns) / "matrix" / f"oneopes_cryptic_swing_{SRC[method]}.yaml"))
    doc["name"] = f"oneopes_eftu_{key.removeprefix('eftu_')}_{method}"
    sysb = doc["system"]
    sysb["benchmark"] = "pilot"
    sysb["boltz_yaml"] = boltz_input(key)
    sysb["boltz_prep_dir"] = f"{PREP}/{key}"
    sysb["use_msa_server"] = False
    st = doc["study"]
    st["topo_npz"] = topo_npz(key)
    rs = st["reference_states"]
    dom = copy.deepcopy(DOMAIN_SWING)
    rs["gtp_switch1"] = {"native_x1_npz": rs["gtp_form"]["native_x1_npz"], "align_residues": dom["measure"],
                         "measure_residues": SWITCH1_RESIDUES, "atoms": "CA"}
    rs["gdp_switch1"] = {"native_x1_npz": rs["gdp_form"]["native_x1_npz"], "align_residues": dom["measure"],
                         "measure_residues": SWITCH1_RESIDUES, "atoms": "CA"}
    st["reference_states"] = {name: {**spec, "chain": "A"} for name, spec in rs.items()}
    xtal = {}
    if key in POSE_REFS:
        xtal["references"] = {code: f"{XTAL_DIR}/{key}_{code}_{pid}.npz" for code, (pid, _chain) in POSE_REFS[key].items()}
    if key == "eftu_ternary":
        xtal["trna_reference"] = f"{XTAL_DIR}/eftu_ternary_trna_1TTT.npz"
    if xtal:
        st["xtal"] = xtal
    else:
        st.pop("xtal", None)
    fes = st["fes"]
    dump = dump_cvs(key)
    spec = {cv: GRIDS[cv] if cv in GRIDS else GRIDS["pose"] for cv in dump}
    fes.update(dump_cvs=dump, dump_grid_min=[spec[cv][0] for cv in dump], dump_grid_max=[spec[cv][1] for cv in dump],
               dump_n_bins=[spec[cv][2] for cv in dump], dump_sigma=[spec[cv][3] for cv in dump])
    mf = fes.get("model_fes") or {}
    mf["profiles_1d"] = [{"cv": cv, "grid_min": spec[cv][0], "grid_max": spec[cv][1], "n_bins": spec[cv][2],
                          "sigma": spec[cv][3]} for cv in dump[:4]]
    for p in mf.get("profiles_2d") or []:
        p.update(grid_max=[SWING_MAX, SWING_MAX], n_bins=[GRIDS[cv][2] for cv in p["cvs"]])
    fes["model_fes"] = mf
    fes["grid_max"] = SWING_MAX
    st["occupancy_freeze"] = {**(st.get("occupancy_freeze") or {}), "enabled": False}
    atoms = SYSTEMS[key][1]
    if method.startswith("composite"):
        shifts = c.ladder_shifts(q_per_dof=c.fit_q_per_dof(plan, PILOT_DOF), dof=3.0 * atoms,
                                 shift_max=float(plan.get("shift_max", -0.2)),
                                 target_kl=float(plan.get("target_kl", 1.0)))
        total = TOTAL_SLOTS.get(key, DEFAULT_SLOTS)
        doc = c.compose_tilt(doc, shifts, kernel=method.removeprefix("composite_"), total_walkers=total)
        doc["name"] = f"oneopes_eftu_{key.removeprefix('eftu_')}_{method}"
        problems = c.check_tilt(doc, total)
        if problems:
            raise SystemExit(f"{key}/{method}: " + "; ".join(problems))
    else:
        cfgs = doc["replicas"]["configs"]
        if len(cfgs) != 1:
            raise SystemExit(f"{key}/{method}: a single-replica source expected")
        cfgs[0]["n_walkers"] = c.ablation_slot_count(key, n_atoms=_pad32(atoms))
    return doc


def run(out: Path, *, campaigns: Path | None = None, tables: Path = c.TABLES) -> list[Path]:
    campaigns = Path(campaigns or out)
    plan = json.loads((Path(tables) / "ladder_plan.json").read_text())
    written = []
    for key in SYSTEMS:
        for method in SRC:
            doc = campaign(key, method, campaigns, plan)
            cfgs = doc["replicas"]["configs"]
            header = (
                "# Auto-generated by scripts/generate_eftu_switch_campaigns.py; do not hand-edit.\n"
                f"# EF-Tu switch study, {key}/{method}: domain-swing plane, barrier "
                f"{doc['bias'].get('params', {}).get('barrier')}, occupancy freeze off, {len(cfgs)} rung(s), "
                f"{c.total_walkers(cfgs)} walkers ({cfgs[0].get('n_walkers')} on the base rung).\n"
            )
            path = Path(out) / "eftu_inputs" / f"oneopes_eftu_{key.removeprefix('eftu_')}_{SRC[method]}.yaml"
            written.append(c.write_campaign_yaml(path, header, doc))
    return written


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True, help="campaign root; files go to <out>/eftu_inputs/")
    ap.add_argument("--campaigns", type=Path, default=None,
                    help="campaign root the domain-swing cells are read from (default: --out)")
    ap.add_argument("--tables", type=Path, default=c.TABLES, help="folder with ladder_plan.json")
    args = ap.parse_args(argv)
    for path in run(args.out, campaigns=args.campaigns, tables=args.tables):
        print("wrote", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
