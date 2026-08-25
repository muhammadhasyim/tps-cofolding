#!/usr/bin/env python3
"""Write Boltz YAMLs, suite manifests, and OneOPES 2D RMSD-plane campaigns.

Reads ``data/benchmarks/confornets/transfer_ladder/tm0287v2_of.yaml``.
Each rung gets rmsd_to_state1 × rmsd_to_state2 model FES profiles so the
apo/holo (or inward/outward) plane can be reproduced from a OneOPES run
or from ``rmsd_by_state.npy`` via ``score_confornet_transfer_ladder.py``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from tps_cofolding.evaluation.confornet_transfer_ladder import load_ladder
from tps_cofolding.paths import repo_root

SCORE_LADDER = (1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.6)


def _query_sequence(query_json: Path) -> str:
    payload = json.loads(query_json.read_text(encoding="utf-8"))
    chain_blocks = list(payload.get("chains") or [])
    for query in (payload.get("queries") or {}).values():
        chain_blocks.extend(query.get("chains") or [])
    for chain in chain_blocks:
        seq = chain.get("sequence")
        if seq:
            return str(seq)
    raise ValueError(f"no protein sequence in {query_json}")


def _write_boltz_yaml(path: Path, tid: str, sequence: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    body = {
        "version": 1,
        "sequences": [
            {
                "protein": {
                    "id": "A",
                    "sequence": sequence,
                    "msa": f"cache/msa/confornets/{tid}/A.a3m",
                }
            }
        ],
    }
    path.write_text(yaml.safe_dump(body, sort_keys=False), encoding="utf-8")


def _write_manifest(path: Path, *, tid: str, group: str, tau: float, pdb_paths: tuple[str, ...]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    refs = {}
    for i, pdb in enumerate(pdb_paths[:2], start=1):
        refs[f"state{i}"] = {
            "native_x1_npz": f"cache/bm_targets/confornets/{tid}_state{i}_native_x1.npz",
            "source_pdb": pdb,
        }
    payload = {
        "id": f"confornets_{group}_{tid}",
        "tier": "multistate",
        "description": f"Transfer-ladder {group} / {tid} apo/holo (state1/state2) RMSD plane",
        "source": "third_party/confornets/assets",
        "references": refs,
        "cv": ["rmsd_to_state1", "rmsd_to_state2"],
        "cv_reference_state": "state1",
        "thresholds": {"rmsd_success_a": float(tau)},
        "budget": {"b": 100, "n_boot": 100},
        "basins": {
            "state1": {"rmsd_to_state1": [0.0, tau / 10.0], "rmsd_to_state2": [tau / 10.0, 10.0]},
            "state2": {"rmsd_to_state1": [tau / 10.0, 10.0], "rmsd_to_state2": [0.0, tau / 10.0]},
        },
    }
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")


def _write_campaign(path: Path, *, tid: str, group: str, grid_max: float, sigma: float) -> None:
    cvs = ["rmsd_to_state1", "rmsd_to_state2"]
    campaign = {
        "name": f"oneopes_confornets_{tid}_score_tempering",
        "system": {
            "benchmark": "confornets",
            "boltz_yaml": f"data/boltz_yamls/confornets/{tid}.yaml",
            "boltz_prep_dir": "cache/boltz_prep/confornets",
            "diffusion_steps": 200,
            "recycling_steps": 3,
            "energy_backend": "none",
            "boltz_compile": True,
            "boltz_compile_mode": "reduce-overhead",
        },
        "rollout": {"n_sde_steps": 200, "integrator": "euler", "recycling_steps": 3},
        "adjoint_sde": {
            "sigma_max": 1.0,
            "schedule_type": "geometric",
            "schedule_sigma_min": 0.032,
        },
        "study": {
            "seed": 20260816,
            "target_id": tid,
            "target_group": group,
            "num_recycles": 3,
            "model_id": "of3p_confornet_tm0287v2",
            "of3p_query_json": f"data/of3p_queries/confornets/{tid}.json",
            "of3p_batch_cache": f"cache/of3p_batches/confornets/{tid}",
            "reshuffle_prob": 0.35,
            "move_schedule": "mixture",
            "deposit_timing": "end_of_round",
            "shoot_min_frac": 0.0,
            "checkpoint": {
                "enabled": True,
                "interval_rounds": 2000,
                "keep_last": 4,
                "resume": "auto",
                "exact": True,
            },
            "native_cache_dir": "cache/bm_targets/confornets",
            "reference_states": {"state1": f"{tid}_state1", "state2": f"{tid}_state2"},
            "fes": {
                "reweight_cv": "rmsd_to_state1",
                "cv_names": cvs,
                "dump_cvs": cvs,
                "dump_grid_min": [0.0, 0.0],
                "dump_grid_max": [grid_max, grid_max],
                "dump_n_bins": [80, 80],
                "dump_sigma": [sigma, sigma],
                "grid_min": 0.0,
                "grid_max": grid_max,
                "n_bins": 100,
                "burnin_fraction": 0.1,
                "model_fes": {
                    "tempering_mode": "score_tempering",
                    "burnin_fraction": 0.1,
                    "profiles_1d": [
                        {
                            "cv": "rmsd_to_state1",
                            "grid_min": 0.0,
                            "grid_max": grid_max,
                            "n_bins": 100,
                            "sigma": sigma,
                        },
                        {
                            "cv": "rmsd_to_state2",
                            "grid_min": 0.0,
                            "grid_max": grid_max,
                            "n_bins": 100,
                            "sigma": sigma,
                        },
                    ],
                    "profiles_2d": [
                        {
                            "cvs": cvs,
                            "grid_min": [0.0, 0.0],
                            "grid_max": [grid_max, grid_max],
                            "n_bins": [80, 80],
                            "sigma": [sigma, sigma],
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
                "sigma": [sigma, sigma],
                "sigma_min": [0.05, 0.05],
            },
        },
        "replicas": {
            "mode": "score_tempering",
            "exchange_interval": 1,
            "configs": [{"kbt": 2.4943398, "score_scale": s} for s in SCORE_LADDER],
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "# Auto-generated by scripts/generate_transfer_ladder_campaigns.py\n"
        "# Apo/holo (state1/state2) RMSD 2-plane FES for the TM_0287v2 transfer ladder.\n"
    )
    path.write_text(header + yaml.safe_dump(campaign, sort_keys=False), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    root = repo_root()
    for rung in load_ladder():
        src = root / rung.query_json
        if not src.is_file():
            src = root / "data" / "of3p_queries" / "confornets" / f"{rung.target_id}.json"
        seq = _query_sequence(src)
        boltz = root / (rung.boltz_yaml or f"data/boltz_yamls/confornets/{rung.target_id}.yaml")
        _write_boltz_yaml(boltz, rung.target_id, seq)
        manifest = root / "data" / "benchmarks" / "confornets" / rung.group / f"{rung.target_id}.yaml"
        _write_manifest(
            manifest,
            tid=rung.target_id,
            group=rung.group,
            tau=rung.tau_a,
            pdb_paths=rung.pdb_paths,
        )
        campaign = root / (
            rung.campaign_yaml
            or f"data/campaigns/studies/oneopes_confornets_{rung.target_id}_score_tempering.yaml"
        )
        sigma = 0.12 if rung.group == "membrane" else 0.10
        _write_campaign(
            campaign,
            tid=rung.target_id,
            group=rung.group,
            grid_max=rung.fes_grid_max,
            sigma=sigma,
        )
        print(f"wrote {boltz.relative_to(root)}")
        print(f"wrote {manifest.relative_to(root)}")
        print(f"wrote {campaign.relative_to(root)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
