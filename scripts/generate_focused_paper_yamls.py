#!/usr/bin/env python3
"""Generate focused-paper campaign YAMLs (OPES single-replica + slc39 score-tempering)."""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

import yaml

from tps_cofolding.config.target_registry import FOCUSED_PAPER_TARGET_IDS
from tps_cofolding.paths import repo_root

SCORE_LADDER = [
    1.000,
    0.950,
    0.900,
    0.850,
    0.800,
    0.750,
    0.700,
    0.600,
]

FOCUSED_SCORE_YAMLS: dict[str, str] = {
    "chignolin": "oneopes_chignolin_score_tempering_aggressive.yaml",
    "cryptic": "oneopes_cryptic_score_tempering_aggressive.yaml",
    "1qy1": "oneopes_mdd_1qy1_score_tempering.yaml",
    "1a9u": "oneopes_mdd_1a9u_score_tempering.yaml",
    "slc39": "oneopes_slc39_score_tempering.yaml",
}


def _single_replica_block() -> dict:
    """Single-replica TPS-OPES (not score-tempering PT)."""
    return {
        "exchange_interval": 0,
        "configs": [{"kbt": 2.4943398, "score_scale": 1.0}],
    }


def _opes_name(score_name: str) -> str:
    if "_score_tempering_aggressive" in score_name:
        return score_name.replace("_score_tempering_aggressive", "_opes_aggressive")
    return score_name.replace("_score_tempering", "_opes")


def _opes_variant(score_yaml: dict, *, target_id: str) -> dict:
    out = copy.deepcopy(score_yaml)
    name = str(out.get("name", f"oneopes_{target_id}_score_tempering"))
    out["name"] = _opes_name(name)
    if "model_fes" in (out.get("study") or {}).get("fes", {}):
        out["study"]["fes"]["model_fes"]["tempering_mode"] = "single_replica"
    out["replicas"] = _single_replica_block()
    study = out.setdefault("study", {})
    study["move_schedule"] = "composed"
    study.pop("deposit_timing", None)
    return out


def slc39_score_tempering() -> dict:
    cvs = ["rmsd_to_state1", "rmsd_to_state2"]
    return {
        "name": "oneopes_slc39_score_tempering",
        "system": {
            "benchmark": "confornets",
            "boltz_yaml": "data/boltz_yamls/confornets/slc39.yaml",
            "boltz_prep_dir": "cache/boltz_prep/confornets",
            "diffusion_steps": 32,
            "energy_backend": "none",
            "boltz_compile": True,
            "boltz_compile_mode": "reduce-overhead",
        },
        "rollout": {
            "n_sde_steps": 32,
            "integrator": "euler",
            "recycling_steps": 1,
        },
        "adjoint_sde": {
            "sigma_max": 1.0,
            "schedule_type": "geometric",
            "schedule_sigma_min": 0.032,
        },
        "study": {
            "seed": 20260727,
            "reshuffle_prob": 0.35,
            "move_schedule": "mixture",
            "deposit_timing": "end_of_round",
            "shoot_min_frac": 0.0,
            "checkpoint": {
                "enabled": True,
                "interval_rounds": 5000,
                "keep_last": 4,
                "resume": "auto",
                "exact": True,
            },
            "native_cache_dir": "cache/bm_targets/confornets",
            "topo_npz": "cache/boltz_prep/confornets/slc39/processed/structures/slc39.npz",
            "reference_states": {
                "state1": "slc39_state1",
                "state2": "slc39_state2",
            },
            "fes": {
                "reweight_cv": "rmsd_to_state1",
                "cv_names": cvs,
                "dump_cvs": cvs,
                "dump_grid_min": [0.0, 0.0],
                "dump_grid_max": [2.5, 2.5],
                "dump_n_bins": [80, 80],
                "dump_sigma": [0.12, 0.12],
                "grid_min": 0.0,
                "grid_max": 2.5,
                "n_bins": 100,
                "burnin_fraction": 0.1,
                "model_fes": {
                    "tempering_mode": "score_tempering",
                    "burnin_fraction": 0.1,
                    "profiles_2d": [
                        {
                            "cvs": cvs,
                            "grid_min": [0.0, 0.0],
                            "grid_max": [2.5, 2.5],
                            "n_bins": [80, 80],
                            "sigma": [0.12, 0.12],
                            "label": "membrane_plane",
                        }
                    ],
                },
            },
        },
        "bias": {
            "engine": "torch",
            "method": "opes_explore",
            "kbt": 2.4943398,
            "pace": 50,
            "cvs": cvs,
            "params": {
                "barrier": 20.0,
                "biasfactor": 4.0,
                "max_bias_height_kbt": 1.0,
                "sigma": [0.12, 0.12],
                "sigma_min": [0.05, 0.05],
            },
        },
        "replicas": {
            "mode": "score_tempering",
            "exchange_interval": 1,
            "configs": [{"kbt": 2.4943398, "score_scale": s} for s in SCORE_LADDER],
        },
    }


def _write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "# Auto-generated by scripts/generate_focused_paper_yamls.py\n"
        "# Do not hand-edit; regenerate after template changes.\n"
    )
    path.write_text(header + yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    print(f"wrote {path}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=None)
    args = parser.parse_args()
    root = args.root or repo_root()
    studies = root / "data" / "campaigns" / "studies"
    _write(studies / "oneopes_slc39_score_tempering.yaml", slc39_score_tempering())
    _write(studies / "oneopes_slc39_opes.yaml", _opes_variant(slc39_score_tempering(), target_id="slc39"))
    for tid in FOCUSED_PAPER_TARGET_IDS:
        if tid == "slc39":
            continue
        score_name = FOCUSED_SCORE_YAMLS[tid]
        score_path = studies / score_name
        if not score_path.is_file():
            raise FileNotFoundError(f"missing score-tempering YAML: {score_path}")
        score_data = yaml.safe_load(score_path.read_text(encoding="utf-8"))
        opes_name = _opes_name(score_name)
        _write(studies / opes_name, _opes_variant(score_data, target_id=tid))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
