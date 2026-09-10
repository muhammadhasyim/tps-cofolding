#!/usr/bin/env python3
"""Unbiased Boltz-2 pose-support probe for MEK1 FZC vs the 7XLP native.

Draws terminals from the Gaussian prior (no OPES) and scores
``ligand_rmsd`` / ``ligand_pocket_dist`` in Angstrom. A tail under ~2 A
means a 100 kBT survey can reach toward B0; a wall at 4-8 A means B0 is
outside Boltz support on this construct.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from tps_cofolding.evaluation.tps.studies._kernel_build import (
    build_live_boltz_score_tempering_kernel,
    build_study_cv_fn_with_context,
)
from tps_cofolding.physics.bias.factory import resolve_bias_config_from_campaign

logger = logging.getLogger(__name__)

NM_TO_ANGSTROM = 10.0
SUB2A_GATE_A = 2.0
REDIRECT_MIN_A = 4.0
DEFAULT_YAML = Path("data/campaigns/studies/oneopes_mek1_fzc_blog_replay.yaml")


def summarize_pose_support(
    rmsd_a: Any,
    pocket_a: Any,
    *,
    sub2a: float = SUB2A_GATE_A,
    redirect_min_a: float = REDIRECT_MIN_A,
) -> dict[str, Any]:
    """Histogram stats and proceed/redirect gate from unbiased pose CVs (A)."""
    rmsd = np.asarray(rmsd_a, dtype=np.float64).ravel()
    pocket = np.asarray(pocket_a, dtype=np.float64).ravel()
    finite = np.isfinite(rmsd) & np.isfinite(pocket)
    rmsd = rmsd[finite]
    pocket = pocket[finite]
    if rmsd.size == 0:
        raise ValueError("no finite pose CVs")
    min_rmsd = float(np.min(rmsd))
    frac_under_2a = float(np.mean(rmsd < float(sub2a)))
    if frac_under_2a > 0.0 or min_rmsd < float(sub2a):
        recommendation = "proceed"
    else:
        recommendation = "redirect"
    hist, edges = np.histogram(rmsd, bins=40, range=(0.0, max(8.0, float(np.max(rmsd)))))
    return {
        "n": int(rmsd.size),
        "histogram_counts": hist.astype(int).tolist(),
        "histogram_edges_a": edges.astype(float).tolist(),
        "min_rmsd_a": min_rmsd,
        "median_rmsd_a": float(np.median(rmsd)),
        "p10_rmsd_a": float(np.percentile(rmsd, 10)),
        "p90_rmsd_a": float(np.percentile(rmsd, 90)),
        "max_rmsd_a": float(np.max(rmsd)),
        "min_pocket_a": float(np.min(pocket)),
        "median_pocket_a": float(np.median(pocket)),
        "frac_under_2a": frac_under_2a,
        "recommendation": recommendation,
    }


def _terminals_to_cv_angstrom(
    path: Any,
    cv_fn: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """Score path terminals; study CVs are nm, report Angstrom."""
    x1 = path.trajectory[-1]
    cv = cv_fn(x1)
    if isinstance(cv, torch.Tensor):
        arr = cv.detach().float().cpu().numpy()
    else:
        arr = np.asarray(cv, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    return arr[:, 0] * NM_TO_ANGSTROM, arr[:, 1] * NM_TO_ANGSTROM


def run_probe(
    *,
    campaign_yaml: Path,
    n_samples: int,
    batch_size: int,
    device: str,
    seed: int,
    out_json: Path,
) -> dict[str, Any]:
    """Roll unbiased Boltz terminals and write a pose-support summary."""
    campaign = yaml.safe_load(Path(campaign_yaml).read_text(encoding="utf-8"))
    sys_cfg = campaign.setdefault("system", {})
    # Compile is unnecessary for a one-off pose histogram and needs ptxas.
    sys_cfg["boltz_compile"] = False
    yaml_path = Path(str(sys_cfg["boltz_yaml"]))
    bias_cfg = resolve_bias_config_from_campaign(campaign)
    kernel, context = build_live_boltz_score_tempering_kernel(
        campaign,
        yaml_path=yaml_path,
        device=device,
        seed=seed,
    )
    cv_fn = build_study_cv_fn_with_context(
        campaign,
        bias_cfg,
        kernel_context=context,
    )
    rmsd_parts: list[np.ndarray] = []
    pocket_parts: list[np.ndarray] = []
    remaining = int(n_samples)
    batch = max(1, int(batch_size))
    while remaining > 0:
        take = min(batch, remaining)
        path = kernel.generate_path(batch_size=take)
        rmsd_a, pocket_a = _terminals_to_cv_angstrom(path, cv_fn)
        rmsd_parts.append(rmsd_a)
        pocket_parts.append(pocket_a)
        remaining -= take
        logger.info("scored %d / %d terminals", int(n_samples) - remaining, int(n_samples))
    rmsd_all = np.concatenate(rmsd_parts)
    pocket_all = np.concatenate(pocket_parts)
    summary = summarize_pose_support(rmsd_all, pocket_all)
    summary["campaign_yaml"] = str(campaign_yaml)
    summary["boltz_yaml"] = str(yaml_path)
    summary["seed"] = int(seed)
    out_json = Path(out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_json.with_suffix(".npz"), rmsd_a=rmsd_all, pocket_a=pocket_all)
    _write_pose_histogram(out_json.with_name("pose_support_hist.png"), rmsd_all, summary)
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    logger.info("%s", json.dumps(summary, indent=2))
    return summary


def _write_pose_histogram(path: Path, rmsd_a: np.ndarray, summary: dict[str, Any]) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.hist(rmsd_a, bins=40, range=(0.0, max(8.0, float(np.max(rmsd_a)))), color="#4c72b0")
    ax.axvline(summary["min_rmsd_a"], color="#c44e52", label=f"min {summary['min_rmsd_a']:.2f} A")
    ax.axvline(2.0, color="#55a868", linestyle="--", label="2 A gate")
    ax.set_xlabel("ligand RMSD (A)")
    ax.set_ylabel("count")
    ax.set_title(f"unbiased Boltz terminals  n={summary['n']}")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--yaml", type=Path, default=DEFAULT_YAML)
    parser.add_argument("--n-samples", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=20260724)
    parser.add_argument(
        "--out-json",
        type=Path,
        default=Path("outputs/mek1_fes_survey_100kbt/pose_support.json"),
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    run_probe(
        campaign_yaml=args.yaml,
        n_samples=int(args.n_samples),
        batch_size=int(args.batch_size),
        device=str(args.device),
        seed=int(args.seed),
        out_json=args.out_json,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
