#!/usr/bin/env python3
"""Write Boltz YAMLs, suite manifests, and OneOPES 2D RMSD-plane campaigns.

Reads ``data/benchmarks/confornets/transfer_ladder/tm0287v2_of.yaml``.
Each rung gets rmsd_to_state1 × rmsd_to_state2 model FES profiles so the
apo/holo (or inward/outward) plane can be reproduced from a OneOPES run
or from ``rmsd_by_state.npy`` via ``score_confornet_transfer_ladder.py``.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import yaml

from ablation_5x11_campaigns import (
    ABLATION_AF3_SCHEDULE_POWER,
    ABLATION_INTEGRATOR,
    CONFORNET_DUMP_CVS,
    DEFAULT_KBT,
    ablation_cell_name,
    ablation_header,
    ablation_slot_count,
    ablation_yaml_path,
    apply_ablation_overlays,
    apply_iid_arm,
    apply_single_rung_opes,
    expand_mw_ladder_to_n_walkers,
    expand_mw_ladder_to_slot_budget,
    load_measured_sigma_table,
    measured_for_target,
    stamp_composite_ladder,
    write_campaign_yaml,
)
from ablation_matrix import OF3P_TARGETS
from tps_cofolding.evaluation.confornet_transfer_ladder import load_ladder
from tps_cofolding.paths import repo_root

SCORE_LADDER = (1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.6)
# Measured on PF0708 by scripts/measure_of3p_tempering_ramp.py against the
# production 139-rung ladder; see docs/score_tempering_reweighting.md. The
# inherited exponent survives; the floor is what OF3p's 12.7 log-sigma span
# needs. At the native floor c stays under 0.1 until step 104 of 200.
# These describe the reverse-SDE ramp (``rollout.integrator: reverse_sde_euler``)
# and are kept for that integrator. The ablation cells (run set 3) run AF3
# Algorithm 18 instead, which has no ramp: they use
# ``ABLATION_AF3_SCHEDULE_POWER`` (0.0, "no ramp", defined in
# ablation_5x11_campaigns) and omit ``tempering_sigma_min``.
ABLATION_SCHEDULE_POWER_DEFAULT = 2.0
ABLATION_TEMPERING_SIGMA_MIN_DEFAULT = 160.0
ABLATION_CONFORNET_GRID_MAX = 10.0
ABLATION_CONFORNET_SIGMA = 0.12
ABLATION_GENERATOR = "scripts/generate_transfer_ladder_campaigns.py"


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


def _ablation_adjoint_sde(
    *,
    schedule_power: float,
    tempering_sigma_min: float | None,
) -> dict:
    """Build the ConforNet ``adjoint_sde`` block carrying the measured ramp.

    Both knobs stay generator parameters so a re-measurement never means editing
    30 YAMLs by hand. ``sigma_max`` is intentionally absent: the existing
    transfer-ladder campaigns set ``sigma_max: 1.0``, a Boltz-scale ceiling that
    would zero the ramp over almost the whole 2560→0.0077 OF3p schedule and
    leave tempering active only in the last fifth of the trajectory.

    Parameters
    ----------
    schedule_power
        Exponent of the log-sigma tempering ramp (dimensionless).
    tempering_sigma_min
        Floor (same units as the OF3p sigma schedule) where ``c`` hits 1.
        ``None`` omits the key so the kernel builder uses the native floor.

    Returns
    -------
    dict
        ``adjoint_sde`` mapping.
    """
    block: dict = {
        "schedule_type": "geometric",
        "schedule_power": float(schedule_power),
    }
    if tempering_sigma_min is not None:
        block["tempering_sigma_min"] = float(tempering_sigma_min)
    return block


def _confornet_ablation_base(
    *,
    tid: str,
    grid_max: float,
    sigma: float,
    schedule_power: float,
    tempering_sigma_min: float | None,
) -> dict:
    """Two-plane ConforNet campaign used as the parent of all five methods."""
    cvs = list(CONFORNET_DUMP_CVS)
    return {
        "name": f"oneopes_confornets_{tid}_ablation",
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
        "rollout": {"n_sde_steps": 200, "integrator": ABLATION_INTEGRATOR, "recycling_steps": 3},
        "adjoint_sde": _ablation_adjoint_sde(
            schedule_power=schedule_power,
            tempering_sigma_min=tempering_sigma_min,
        ),
        "study": {
            "seed": 20260816,
            "target_id": tid,
            "target_group": "membrane",
            "num_recycles": 3,
            "model_id": "of3p_confornet_pf0708",
            "of3p_query_json": f"data/of3p_queries/confornets/{tid}.json",
            "of3p_batch_cache": f"cache/of3p_batches/confornets/{tid}",
            "reshuffle_prob": 0.35,
            "move_schedule": "composed",
            "shoot_min_frac": 0.0,
            "native_cache_dir": "cache/bm_targets/confornets",
            "reference_states": {"state1": f"{tid}_state1", "state2": f"{tid}_state2"},
            "fes": {
                "reweight_cv": "rmsd_to_state1",
                "cv_names": list(cvs),
                "dump_cvs": list(cvs),
                "dump_grid_min": [0.0, 0.0],
                "dump_grid_max": [grid_max, grid_max],
                "dump_n_bins": [80, 80],
                "dump_sigma": [sigma, sigma],
                "grid_min": 0.0,
                "grid_max": grid_max,
                "n_bins": 100,
                "burnin_fraction": 0.1,
                "model_fes": {
                    "tempering_mode": "score",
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
                            "cvs": list(cvs),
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
            "kbt": DEFAULT_KBT,
            "pace": 50,
            "cvs": list(cvs),
            "params": {
                "barrier": 40.0,
                "biasfactor": 8.0,
                "sigma": [sigma, sigma],
                "sigma_min": [0.05, 0.05],
            },
        },
        "replicas": {
            "mode": "mw",
            "exchange_interval": 1,
            "configs": [{"kbt": DEFAULT_KBT, "score_scale": s} for s in SCORE_LADDER],
        },
    }


def write_confornet_ablation_cells(
    root: Path,
    *,
    schedule_power: float,
    tempering_sigma_min: float | None,
    dry_run: bool = False,
) -> None:
    """Emit 30 ConforNet ablation YAMLs (6 targets × 5 methods).

    Side effects
    ------------
    Writes under ``data/campaigns/studies/ablation_5x11/``. Does not rewrite
    the TM_0287v2 transfer-ladder campaigns produced by :func:`_write_campaign`.
    """
    if schedule_power == 0.0 and tempering_sigma_min is None:
        extra = (
            "sampler: AF3 Algorithm 18 (rollout.integrator: af3); "
            "adjoint_sde.schedule_power=0.0 means no tempering ramp"
        )
    else:
        floor = "native" if tempering_sigma_min is None else f"{tempering_sigma_min}"
        extra = (
            f"tempering ramp: adjoint_sde.schedule_power={schedule_power}, "
            f"tempering_sigma_min={floor} (measured on PF0708; see "
            "docs/score_tempering_reweighting.md)"
        )
    table = load_measured_sigma_table()
    for tid in OF3P_TARGETS:
        base = _confornet_ablation_base(
            tid=tid,
            grid_max=ABLATION_CONFORNET_GRID_MAX,
            sigma=ABLATION_CONFORNET_SIGMA,
            schedule_power=schedule_power,
            tempering_sigma_min=tempering_sigma_min,
        )
        cells: list[tuple[str, dict]] = []

        for kernel, method in (
            ("opes_explore", "composite_explore"),
            ("opes_metad", "composite_metad"),
        ):
            doc = copy.deepcopy(base)
            slots = ablation_slot_count(tid, composite=True)
            doc["replicas"]["configs"] = expand_mw_ladder_to_slot_budget(
                expand_mw_ladder_to_n_walkers(doc["replicas"]["configs"]),
                slots,
            )
            doc["bias"]["method"] = kernel
            stamp_composite_ladder(doc, kernel_method=kernel)
            apply_ablation_overlays(
                doc,
                family="of3p",
                dump_cvs=CONFORNET_DUMP_CVS,
                measured=measured_for_target(table, tid),
            )
            doc["name"] = ablation_cell_name(tid, method)
            cells.append((method, doc))

        for method in ("opes_metad", "opes_explore"):
            slots = ablation_slot_count(tid)
            doc = apply_single_rung_opes(
                copy.deepcopy(base), method=method, n_walkers=slots,
            )
            apply_ablation_overlays(
                doc,
                family="of3p",
                dump_cvs=CONFORNET_DUMP_CVS,
                measured=measured_for_target(table, tid),
            )
            doc["name"] = ablation_cell_name(tid, method)
            cells.append((method, doc))

        slots = ablation_slot_count(tid)
        iid = apply_iid_arm(copy.deepcopy(base), n_walkers=slots)
        apply_ablation_overlays(
            iid,
            family="of3p",
            dump_cvs=CONFORNET_DUMP_CVS,
            measured=measured_for_target(table, tid),
        )
        iid["name"] = ablation_cell_name(tid, "iid")
        cells.append(("iid", iid))

        for method, doc in cells:
            dest = ablation_yaml_path(tid, method, repo_root=root)
            header = ablation_header(ABLATION_GENERATOR, tid, method, extra=extra)
            if dry_run:
                print(f"DRY_RUN would write {dest}")
                continue
            write_campaign_yaml(dest, header, doc)
            print(f"wrote {dest.relative_to(root)}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--schedule-power",
        type=float,
        default=ABLATION_AF3_SCHEDULE_POWER,
        help=(
            "Exponent of the log-sigma tempering ramp on ConforNet ablation "
            "cells. Default 0.0: the cells run AF3 Algorithm 18, which has no "
            "ramp. Only a reverse_sde_euler re-run wants "
            f"{ABLATION_SCHEDULE_POWER_DEFAULT} with --tempering-sigma-min "
            f"{ABLATION_TEMPERING_SIGMA_MIN_DEFAULT}."
        ),
    )
    parser.add_argument(
        "--tempering-sigma-min",
        type=float,
        default=None,
        help=(
            "Sigma at and below which the ramp saturates at c=1, so raising it "
            "lifts c over the bulk of the trajectory. The key is omitted when "
            "unset (the default, and what af3 wants)."
        ),
    )
    parser.add_argument(
        "--skip-ablation",
        action="store_true",
        help="Write only the TM_0287v2 transfer-ladder campaigns.",
    )
    parser.add_argument(
        "--ablation-only",
        action="store_true",
        help="Write only the 5x11 ConforNet ablation cells; leave the TM_0287v2 files untouched.",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    root = repo_root()
    if args.ablation_only:
        write_confornet_ablation_cells(
            root,
            schedule_power=args.schedule_power,
            tempering_sigma_min=args.tempering_sigma_min,
            dry_run=args.dry_run,
        )
        return 0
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
    if not args.skip_ablation:
        write_confornet_ablation_cells(
            root,
            schedule_power=args.schedule_power,
            tempering_sigma_min=args.tempering_sigma_min,
            dry_run=args.dry_run,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
