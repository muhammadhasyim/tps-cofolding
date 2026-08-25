#!/usr/bin/env python3
"""Generate score-tempering campaign YAMLs for MDD panel and ConforNets targets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from tps_cofolding.paths import repo_root
from tps_cofolding.physics.bias.calibration import apply_calibration_to_campaign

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

MDD_IDS = (
    "1a9u",
    "1br5",
    "1dzm",
    "1qy1",
    "1std",
    "1sv3",
    "2nq6",
    "3nwb",
    "4dgm",
    "4huo",
)

CONFORNETS_IDS = ("O74933", "P0AEX9", "P79345")


def _score_tempering_replicas() -> dict:
    return {
        "mode": "score_tempering",
        "exchange_interval": 1,
        "configs": [{"kbt": 2.4943398, "score_scale": s} for s in SCORE_LADDER],
    }


def _common_blocks() -> dict:
    return {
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
    }


def mdd_campaign(tid: str) -> dict:
    cvs = ["ligand_rmsd", "ligand_contacts"]
    return {
        "name": f"oneopes_mdd_{tid}_score_tempering",
        "system": {
            "benchmark": "mdd",
            "boltz_yaml": f"data/boltz_yamls/mdd/tps_panel/{tid}.yaml",
            "boltz_prep_dir": "cache/boltz_prep/mdd",
            "diffusion_steps": 32,
            "energy_backend": "none",
            "boltz_compile": True,
            "boltz_compile_mode": "reduce-overhead",
        },
        **_common_blocks(),
        "study": {
            "seed": 20260725,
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
            "native_cache_dir": "cache/bm_targets/mdd",
            "topo_npz": f"cache/boltz_prep/mdd/{tid}/processed/structures/{tid}.npz",
            "reference_states": {
                "bound": {
                    "native_x1_npz": f"cache/bm_targets/mdd/{tid}_native_x1.npz",
                }
            },
            "fes": {
                "reweight_cv": "ligand_rmsd",
                "cv_names": cvs,
                "dump_cvs": cvs,
                "dump_grid_min": [0.0, 0.0],
                "dump_grid_max": [5.0, 200.0],
                "dump_n_bins": [80, 80],
                "dump_sigma": [0.15, 10.0],
                "grid_min": 0.0,
                "grid_max": 5.0,
                "n_bins": 100,
                "burnin_fraction": 0.1,
                "model_fes": {
                    "tempering_mode": "score_tempering",
                    "burnin_fraction": 0.1,
                    "profiles_1d": [
                        {
                            "cv": "ligand_rmsd",
                            "grid_min": 0.0,
                            "grid_max": 5.0,
                            "n_bins": 100,
                            "sigma": 0.15,
                        },
                        {
                            "cv": "ligand_contacts",
                            "grid_min": 0.0,
                            "grid_max": 200.0,
                            "n_bins": 80,
                            "sigma": 10.0,
                        },
                    ],
                    "profiles_2d": [
                        {
                            "cvs": cvs,
                            "grid_min": [0.0, 0.0],
                            "grid_max": [5.0, 200.0],
                            "n_bins": [80, 80],
                            "sigma": [0.15, 10.0],
                            "label": "ligand_plane",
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
                "barrier": 40.0,
                "biasfactor": 8.0,
                "sigma": [0.15, 10.0],
                "sigma_min": [0.05, 2.0],
            },
        },
        "replicas": _score_tempering_replicas(),
    }


def confornets_campaign(tid: str) -> dict:
    cvs = ["rmsd_to_state1", "rmsd_to_state2"]
    return {
        "name": f"oneopes_confornets_{tid}_score_tempering",
        "system": {
            "benchmark": "pilot",
            "boltz_yaml": f"data/boltz_yamls/confornets/{tid}.yaml",
            "boltz_prep_dir": "cache/boltz_prep/confornets",
            "diffusion_steps": 32,
            "energy_backend": "none",
            "boltz_compile": True,
            "boltz_compile_mode": "reduce-overhead",
        },
        **_common_blocks(),
        "study": {
            "seed": 20260725,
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
            "reference_states": {
                "state1": f"{tid}_state1",
                "state2": f"{tid}_state2",
            },
            "fes": {
                "reweight_cv": "rmsd_to_state1",
                "cv_names": cvs,
                "dump_cvs": cvs,
                "dump_grid_min": [0.0, 0.0],
                "dump_grid_max": [4.0, 4.0],
                "dump_n_bins": [80, 80],
                "dump_sigma": [0.12, 0.12],
                "grid_min": 0.0,
                "grid_max": 4.0,
                "n_bins": 100,
                "burnin_fraction": 0.1,
                "model_fes": {
                    "tempering_mode": "score_tempering",
                    "burnin_fraction": 0.1,
                    "profiles_1d": [
                        {
                            "cv": "rmsd_to_state1",
                            "grid_min": 0.0,
                            "grid_max": 4.0,
                            "n_bins": 100,
                            "sigma": 0.12,
                        },
                        {
                            "cv": "rmsd_to_state2",
                            "grid_min": 0.0,
                            "grid_max": 4.0,
                            "n_bins": 100,
                            "sigma": 0.12,
                        },
                    ],
                    "profiles_2d": [
                        {
                            "cvs": cvs,
                            "grid_min": [0.0, 0.0],
                            "grid_max": [4.0, 4.0],
                            "n_bins": [80, 80],
                            "sigma": [0.12, 0.12],
                            "label": "state_plane",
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
                "barrier": 40.0,
                "biasfactor": 8.0,
                "sigma": [0.12, 0.12],
                "sigma_min": [0.05, 0.05],
            },
        },
        "replicas": _score_tempering_replicas(),
    }


def _load_calibration(calibration_dir: Path | None, key: str) -> dict | None:
    if calibration_dir is None:
        return None
    path = calibration_dir / key / "calibration.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _maybe_apply_calibration(
    campaign: dict,
    *,
    calibration_dir: Path | None,
    key: str,
) -> dict:
    calib = _load_calibration(calibration_dir, key)
    if calib is None:
        return campaign
    print(f"  applying calibration from {calibration_dir / key / 'calibration.json'}")
    return apply_calibration_to_campaign(campaign, calib)


def _write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        f"# Auto-generated by scripts/generate_matrix_campaign_yamls.py\n"
        f"# Do not hand-edit; regenerate after template changes.\n"
    )
    path.write_text(header + yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    print(f"wrote {path}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help="Repo root (default: auto)",
    )
    parser.add_argument(
        "--calibration-dir",
        type=Path,
        default=None,
        help="Directory with per-target calibration.json (e.g. outputs/calibration)",
    )
    args = parser.parse_args()
    root = args.root or repo_root()
    calib_root = args.calibration_dir
    if calib_root is not None and not calib_root.is_absolute():
        calib_root = root / calib_root
    out_dir = root / "data" / "campaigns" / "studies"
    for tid in MDD_IDS:
        camp = mdd_campaign(tid)
        camp = _maybe_apply_calibration(
            camp,
            calibration_dir=calib_root,
            key=f"mdd_{tid}",
        )
        _write(out_dir / f"oneopes_mdd_{tid}_score_tempering.yaml", camp)
    for tid in CONFORNETS_IDS:
        camp = confornets_campaign(tid)
        camp = _maybe_apply_calibration(
            camp,
            calibration_dir=calib_root,
            key=f"confornets_{tid}",
        )
        _write(
            out_dir / f"oneopes_confornets_{tid}_score_tempering.yaml",
            camp,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
