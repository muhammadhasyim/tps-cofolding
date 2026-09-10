#!/usr/bin/env python3
"""Generate opes_expanded_score_pt campaign YAMLs from FES-survey Explore templates.

Clones each system's tuned study/fes/replica ladder, replaces the CV-kernel
OPES-Explore bank with a single global analytic ``opes_expanded_score_pt`` bias,
forces ``n_walkers: 1`` on every rung, and scales ``observation_steps`` with
ladder length so DeltaF initialization is not rushed on wide ladders.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
STUDIES = ROOT / "data" / "campaigns" / "studies"

SOURCE_BY_SYSTEM = {
    "chignolin": "oneopes_chignolin_fes_survey_explore.yaml",
    "cryptic": "oneopes_cryptic_fes_survey_explore.yaml",
    "kinase": "oneopes_kinase_dfg_fes_survey_explore.yaml",
    "1a9u": "oneopes_mdd_1a9u_fes_survey_explore.yaml",
    "mek1": "oneopes_mek1_fzc_fes_survey_explore.yaml",
}

OUT_NAME_BY_SYSTEM = {
    "chignolin": "oneopes_chignolin_opes_expanded_pt.yaml",
    "cryptic": "oneopes_cryptic_opes_expanded_pt.yaml",
    "kinase": "oneopes_kinase_dfg_opes_expanded_pt.yaml",
    "1a9u": "oneopes_mdd_1a9u_opes_expanded_pt.yaml",
    "mek1": "oneopes_mek1_fzc_opes_expanded_pt.yaml",
}

OBS_STEPS_BASE = 100
OBS_STEPS_BASE_RUNGS = 11


def observation_steps_for_ladder(n_rungs: int) -> int:
    """Scale initialization window ~linearly with ladder length."""
    return max(OBS_STEPS_BASE, int(round(OBS_STEPS_BASE * n_rungs / OBS_STEPS_BASE_RUNGS)))


def convert(doc: dict, *, system: str) -> dict:
    replicas = doc.setdefault("replicas", {})
    configs = replicas.get("configs") or []
    n_rungs = len(configs)
    if n_rungs < 2:
        raise ValueError(f"{system}: need at least 2 rungs, got {n_rungs}")

    doc["name"] = OUT_NAME_BY_SYSTEM[system].replace(".yaml", "")
    study = doc.setdefault("study", {})
    study["occupancy_freeze"] = {"enabled": False}
    study.setdefault("opes_convergence_freeze", {})["enabled"] = False

    doc["bias"] = {
        "engine": "torch",
        "method": "opes_expanded_score_pt",
        "kbt": doc.get("bias", {}).get("kbt", 2.49434),
        "pace": 1,
        "cvs": [],
        "params": {
            "observation_steps": observation_steps_for_ladder(n_rungs),
            "deposit_weight_mode": "vanilla",
        },
    }

    for rep in configs:
        rep["n_walkers"] = 1
        rep.setdefault("bias_scale", 1.0)

    fes = doc.setdefault("study", {}).setdefault("fes", {})
    model_fes = fes.setdefault("model_fes", {})
    model_fes["tempering_mode"] = "score"

    kept = {
        key: value
        for key, value in replicas.items()
        if key not in {"preset", "mode", "bias_sharing", "configs"}
    }
    doc["replicas"] = {
        "preset": "score",
        "mode": "mw",
        "bias_sharing": "global",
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
        src = STUDIES / SOURCE_BY_SYSTEM[system]
        dst = STUDIES / OUT_NAME_BY_SYSTEM[system]
        with src.open() as fh:
            doc = yaml.safe_load(fh)
        n_rungs = len(doc.get("replicas", {}).get("configs") or [])
        converted = convert(doc, system=system)
        obs = converted["bias"]["params"]["observation_steps"]
        header = (
            f"# {system} TPS-OPES-PT: OPES_EXPANDED on the score-tempering ladder.\n"
            f"# Generated from {SOURCE_BY_SYSTEM[system]} — preset: score, mode: mw,\n"
            f"# bias.method: opes_expanded_score_pt (global analytic v(S), {n_rungs} rungs,\n"
            f"# observation_steps={obs}). FES dump sigmas kept from the tuned Explore cell.\n"
            f"# Do not resume kernel-based Explore/Metad checkpoints into this root.\n"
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
