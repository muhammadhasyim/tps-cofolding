#!/usr/bin/env python3
"""Generate paper-faithful opes_composite campaign YAMLs.

Clones each system's tuned Explore/Metad MW ladder, sets
``bias.method: opes_composite`` with local per-group kernels, and
attaches ``multithermal_temp_max`` on rungs ``>= multithermal_start_replica``.
Uses ``replicas.bias_sharing: per_group`` so r0 walkers share one explore bank
while hot rungs keep independent local stacks. Do not resume old global
score-PT composite checkpoints into these roots.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
STUDIES = ROOT / "data" / "campaigns" / "studies"

SOURCE_BY_SYSTEM = {
    "chignolin": ("oneopes_chignolin_fes_survey_explore.yaml", "oneopes_chignolin_fes_survey_metad.yaml"),
    "cryptic": ("oneopes_cryptic_fes_survey_explore.yaml", "oneopes_cryptic_fes_survey_metad.yaml"),
    "kinase": ("oneopes_kinase_dfg_fes_survey_explore.yaml", "oneopes_kinase_dfg_fes_survey_metad.yaml"),
    "1a9u": ("oneopes_mdd_1a9u_fes_survey_explore.yaml", "oneopes_mdd_1a9u_fes_survey_metad.yaml"),
    "mek1": ("oneopes_mek1_fzc_fes_survey_explore.yaml", "oneopes_mek1_fzc_fes_survey_metad.yaml"),
}

OUT_NAME_BY_SYSTEM = {
    "chignolin": ("oneopes_chignolin_opes_composite_pt_explore.yaml", "oneopes_chignolin_opes_composite_pt_metad.yaml"),
    "cryptic": ("oneopes_cryptic_opes_composite_pt_explore.yaml", "oneopes_cryptic_opes_composite_pt_metad.yaml"),
    "kinase": ("oneopes_kinase_dfg_opes_composite_pt_explore.yaml", "oneopes_kinase_dfg_opes_composite_pt_metad.yaml"),
    "1a9u": ("oneopes_mdd_1a9u_opes_composite_pt_explore.yaml", "oneopes_mdd_1a9u_opes_composite_pt_metad.yaml"),
    "mek1": ("oneopes_mek1_fzc_opes_composite_pt_explore.yaml", "oneopes_mek1_fzc_opes_composite_pt_metad.yaml"),
}

OBS_STEPS_BASE = 100
OBS_STEPS_BASE_RUNGS = 11
MULTITHERMAL_START = 4
TEMP_MAX_LO = 350.0
TEMP_MAX_HI = 400.0


def observation_steps_for_ladder(n_rungs: int) -> int:
    """Scale initialization window ~linearly with ladder length."""
    return max(OBS_STEPS_BASE, int(round(OBS_STEPS_BASE * n_rungs / OBS_STEPS_BASE_RUNGS)))


def _temp_max_for_rung(idx: int, n_rungs: int) -> float:
    span = max(1, n_rungs - 1 - MULTITHERMAL_START)
    frac = (idx - MULTITHERMAL_START) / span
    return round(TEMP_MAX_LO + frac * (TEMP_MAX_HI - TEMP_MAX_LO), 2)


def convert(doc: dict, *, system: str, variant: str, kernel_method: str) -> dict:
    replicas = doc.setdefault("replicas", {})
    configs = replicas.get("configs") or []
    n_rungs = len(configs)
    if n_rungs < 2:
        raise ValueError(f"{system}/{variant}: need at least 2 rungs, got {n_rungs}")

    out_stem = OUT_NAME_BY_SYSTEM[system][0 if variant == "explore" else 1].replace(".yaml", "")
    doc["name"] = out_stem
    study = doc.setdefault("study", {})
    occ = dict(study.get("occupancy_freeze") or {})
    occ.setdefault("enabled", True)
    occ.setdefault("n_bins", 80)
    occ.setdefault("r0_threshold", 0.75)
    occ.setdefault("all_rung_threshold", 0.15)
    occ.setdefault("check_interval", 1)
    study["occupancy_freeze"] = occ
    study.setdefault("opes_convergence_freeze", {})["enabled"] = False

    bias = doc.get("bias") or {}
    params = dict(bias.get("params") or {})
    params.pop("score_scales", None)
    params.pop("noise_scales", None)
    params["kernel_method"] = kernel_method
    params["observation_steps"] = observation_steps_for_ladder(n_rungs)
    params["multithermal_start_replica"] = MULTITHERMAL_START
    doc["bias"] = {
        "engine": "torch",
        "method": "opes_composite",
        "kbt": bias.get("kbt", 2.49434),
        "pace": bias.get("pace", 1),
        "cvs": list(bias.get("cvs") or []),
        "params": params,
    }

    for idx, rep in enumerate(configs):
        rep.setdefault("bias_scale", 1.0)
        if idx >= MULTITHERMAL_START:
            rep["multithermal_temp_max"] = float(_temp_max_for_rung(idx, n_rungs))
        else:
            rep.pop("multithermal_temp_max", None)

    fes = study.setdefault("fes", {})
    model_fes = fes.setdefault("model_fes", {})
    model_fes["tempering_mode"] = "score"
    estimators = [str(item) for item in (fes.get("estimators") or ["per_replica"])]
    if "opes" not in estimators:
        if "per_replica" in estimators:
            estimators.insert(estimators.index("per_replica") + 1, "opes")
        else:
            estimators.insert(0, "opes")
    fes["estimators"] = estimators

    kept = {
        key: value
        for key, value in replicas.items()
        if key not in {"preset", "mode", "bias_sharing", "configs"}
    }
    doc["replicas"] = {
        "preset": "score",
        "mode": "mw",
        "bias_sharing": "per_group",
        **kept,
        "configs": configs,
    }
    return doc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--systems",
        nargs="*",
        default=sorted(SOURCE_BY_SYSTEM),
        choices=sorted(SOURCE_BY_SYSTEM),
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    for system in args.systems:
        explore_src, metad_src = SOURCE_BY_SYSTEM[system]
        explore_dst, metad_dst = OUT_NAME_BY_SYSTEM[system]
        for variant, src_name, dst, kernel_method in (
            ("explore", explore_src, STUDIES / explore_dst, "opes_explore"),
            ("metad", metad_src, STUDIES / metad_dst, "opes_metad"),
        ):
            src = STUDIES / src_name
            with src.open() as fh:
                doc = yaml.safe_load(fh)
            n_rungs = len(doc.get("replicas", {}).get("configs") or [])
            converted = convert(doc, system=system, variant=variant, kernel_method=kernel_method)
            obs = converted["bias"]["params"]["observation_steps"]
            header = (
                f"# {system} paper-faithful OneOPES composite "
                f"(local explore + path-weight multithermal), {variant}.\n"
                f"# Generated from {src_name} — preset: score, mode: mw, "
                f"per_group kernels; TEMP_MAX on rungs >= {MULTITHERMAL_START}.\n"
                f"# bias.method: opes_composite, kernel_method: {kernel_method},\n"
                f"# {n_rungs} rungs, observation_steps={obs}.\n"
                "# Do not resume old global-composite / score-PT composite "
                "checkpoints into this root.\n"
            )
            if args.dry_run:
                print(f"DRY_RUN would write {dst} ({n_rungs} rungs, observation_steps={obs})")
                continue
            with dst.open("w") as fh:
                fh.write(header)
                yaml.safe_dump(converted, fh, sort_keys=False, default_flow_style=False)
            print(f"wrote {dst} ({n_rungs} rungs, observation_steps={obs})")


if __name__ == "__main__":
    main()
