"""The p38alpha two-site study: 4-FPP (2P5A, ligand GG5) at the ATP site and the lipid pocket, five methods each.

Writes ``<out>/p38_two_site/oneopes_twosite_<system>_<method>.yaml`` for three systems and five methods (iid,
opes_metad, opes_explore, opes_composite_pt_metad, opes_composite_pt_explore):

``p38_gg5``       4-FPP alone, biased on its RMSD to the crystal pose at each site (``ligand_rmsd_xtal`` at the ATP
                  site, ``ligand_rmsd_site2_xtal`` at the lipid pocket, 33 A apart);
``p38_sb2_gg5``   SB203580 co-folded in the ATP site, 4-FPP free, the same two CVs of 4-FPP;
``p38_apo``       no ligand, biased on the opening of each pocket: the heavy-atom RMSD (nm) of its lining residues to
                  the model's own ligand-bound conformation, superposed on the lobe around it.

Each cell is the matrix's p38alpha (``mdd_1a9u``) cell of the same method, read from ``<campaigns>/matrix/``: the
single-replica cells from ``oneopes_mdd_1a9u_<method>.yaml`` and the composites from the tilt cells (the same
protein, nine atoms fewer, so the same path quadratic). The single-replica OPES cells it was cloned from are the
p38alpha cells with the occupancy freeze on, which are not released; :func:`parents` rebuilds them with
``matrix.single_replica_cells``.

This is ``scripts/generate_twosite_campaigns.py`` of the working repository (commit 2250fa4) without its restraint
and flood-and-wall variants, which are not in the paper.

    python -m reproduce.generators.p38_two_site --out reproduce/campaigns
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path

from reproduce.generators import common as c
from reproduce.generators import matrix

CVS = ["ligand_rmsd_xtal", "ligand_rmsd_site2_xtal"]
DUMP = CVS + ["lddt_pli_xtal", "lddt_pli_site2_xtal"]
#: A. The two crystal poses are 33 A apart, so either RMSD spans 0 to about 40.
GRID_MIN, GRID_MAX, N_BINS, SIGMA = [0.0, 0.0], [40.0, 40.0], [80, 80], [0.5, 0.5]
METHODS = ("iid", "opes_metad", "opes_explore", "opes_composite_pt_metad", "opes_composite_pt_explore")
SYSTEMS = ("p38_gg5", "p38_sb2_gg5", "p38_apo")
APO_CVS = ["rmsd_to_lipid_open", "rmsd_to_atp_holo"]
APO_STATES = {
    "lipid_open": {
        "native_x1_npz": f"{c.BM_TARGETS}/twosite/p38_lipid_open_native_x1.npz",
        "align_residues": [[110, 185], [200, 226], [260, 285], [296, 320]],
        "measure_residues": [[r, r] for r in (188, 189, 194, 195, 229, 233, 239, 243, 246, 247, 248, 256, 288, 289,
                                              290, 291, 293)],
        "atoms": "heavy",
    },
    "atp_holo": {
        "native_x1_npz": f"{c.BM_TARGETS}/twosite/p38_atp_holo_native_x1.npz",
        "align_residues": [[10, 28], [38, 47], [52, 70], [74, 80], [85, 100], [108, 160]],
        "measure_residues": [[r, r] for r in (32, 35, 48, 50, 72, 81, 83, 101, 102, 103, 104, 105, 106, 165)],
        "atoms": "heavy",
    },
}
APO_GRID_MAX, APO_BINS, APO_SIGMA, APO_SIGMA_MIN = 0.5, 100, 0.005, 0.002


def parents(campaigns: Path | None) -> dict[str, dict]:
    """The p38alpha matrix cell each method is cloned from.

    The composites are read from ``<campaigns>/matrix/``. The single-replica OPES cells are the frozen ones, which
    are not released: they are rebuilt with ``matrix.single_replica_cells`` (identical to the released
    ``_nofreeze`` files but for ``occupancy_freeze.enabled``, which every cell here sets anew or keeps).
    """
    folder = Path(campaigns) / "matrix" if campaigns else None
    single = matrix.single_replica_cells("1a9u")
    out = {m: single[m] for m in ("iid", "opes_metad", "opes_explore")}
    for m in ("opes_composite_pt_metad", "opes_composite_pt_explore"):
        out[m] = c.read_yaml(folder / f"oneopes_mdd_1a9u_{m}_tilt.yaml") if folder else None
    return out


def apply_apo(doc: dict) -> dict:
    st = doc["study"]
    st.pop("xtal", None)
    st["native_cache_dir"] = f"{c.BM_TARGETS}/twosite"
    st["reference_states"] = copy.deepcopy(APO_STATES)
    fes = st["fes"]

    def two(v):
        return [v, v]

    fes.update(
        reweight_cv=APO_CVS[0], cv_names=list(APO_CVS), dump_cvs=list(APO_CVS),
        dump_grid_min=two(0.0), dump_grid_max=two(APO_GRID_MAX), dump_n_bins=two(APO_BINS), dump_sigma=two(APO_SIGMA),
        grid_min=0.0, grid_max=APO_GRID_MAX, n_bins=APO_BINS,
    )
    mf = fes.get("model_fes") or {}
    mf["profiles_1d"] = [{"cv": cv, "grid_min": 0.0, "grid_max": APO_GRID_MAX, "n_bins": APO_BINS, "sigma": APO_SIGMA}
                         for cv in APO_CVS]
    mf["profiles_2d"] = [{"cvs": list(APO_CVS), "grid_min": two(0.0), "grid_max": two(APO_GRID_MAX),
                          "n_bins": two(APO_BINS), "sigma": two(APO_SIGMA), "label": "pocket_plane"}]
    fes["model_fes"] = mf
    bias = doc["bias"]
    bias["cvs"] = list(APO_CVS)
    if "sigma_min" in (bias.get("params") or {}):
        bias["params"]["sigma_min"] = two(APO_SIGMA_MIN)
    for cfg in doc["replicas"]["configs"]:
        if isinstance(cfg.get("sigma_min"), list):
            cfg["sigma_min"] = two(APO_SIGMA_MIN)
    return doc


def campaign(system: str, method: str, parent: dict) -> dict:
    doc = copy.deepcopy(parent)
    doc["name"] = f"oneopes_twosite_{system}_{method}"
    sysb = doc["system"]
    sysb["benchmark"] = "twosite"
    sysb["boltz_yaml"] = f"reproduce/inputs/boltz/{system}.yaml"
    sysb["boltz_prep_dir"] = "reproduce/data/boltz_prep/twosite"
    sysb["use_msa_server"] = False
    st = doc["study"]
    st["topo_npz"] = f"reproduce/data/boltz_prep/twosite/boltz_prep_{system}/processed/structures/{system}.npz"
    st.pop("reference_states", None)
    st.pop("native_cache_dir", None)
    st["xtal"] = {
        "reference": f"{c.XTAL_REFS}/twosite_{system}/reference_copy_B.npz",
        "reference_site2": f"{c.XTAL_REFS}/twosite_{system}/reference_copy_C.npz",
    }
    fes = st["fes"]
    fes.update(
        reweight_cv=CVS[0], cv_names=list(CVS), dump_cvs=list(DUMP),
        dump_grid_min=list(GRID_MIN), dump_grid_max=list(GRID_MAX), dump_n_bins=list(N_BINS), dump_sigma=list(SIGMA),
        grid_min=0.0, grid_max=40.0, n_bins=160,
    )
    mf = fes.get("model_fes") or {}
    mf["profiles_1d"] = [{"cv": cv, "grid_min": 0.0, "grid_max": 40.0, "n_bins": 80, "sigma": 0.5} for cv in CVS]
    mf["profiles_2d"] = [{"cvs": list(CVS), "grid_min": list(GRID_MIN), "grid_max": list(GRID_MAX),
                          "n_bins": list(N_BINS), "sigma": list(SIGMA), "label": "site_plane"}]
    fes["model_fes"] = mf
    bias = doc["bias"]
    bias["cvs"] = list(CVS)
    params = bias.get("params") or {}
    if "sigma_min" in params:
        params["sigma_min"] = [0.05, 0.05]
    for cfg in doc["replicas"]["configs"]:
        if isinstance(cfg.get("sigma_min"), list):
            cfg["sigma_min"] = [0.05, 0.05]
    bias["params"] = params
    if system == "p38_apo":
        doc = apply_apo(doc)
    return doc


def run(out: Path, *, campaigns: Path | None = None) -> list[Path]:
    src = parents(Path(campaigns or out))
    written = []
    for system in SYSTEMS:
        for method in METHODS:
            header = (
                "# Auto-generated by scripts/generate_twosite_campaigns.py; do not hand-edit.\n"
                f"# Two-site study, {system}/{method}: 4-FPP on p38α, biased on its RMSD to the ATP-site and "
                "lipid-pocket crystal poses (2P5A).\n"
            )
            path = Path(out) / "p38_two_site" / f"oneopes_twosite_{system}_{method}.yaml"
            written.append(c.write_plain_yaml(path, header, campaign(system, method, src[method])))
    return written


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True, help="campaign root; files go to <out>/p38_two_site/")
    ap.add_argument("--campaigns", type=Path, default=None,
                    help="campaign root the p38alpha tilt cells are read from (default: --out)")
    args = ap.parse_args(argv)
    for path in run(args.out, campaigns=args.campaigns):
        print("wrote", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
