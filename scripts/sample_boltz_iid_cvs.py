#!/usr/bin/env python3
"""Unbiased i.i.d. Boltz sampling projected onto OneOPES study CVs.

Uses a study campaign YAML (trypsin / chignolin / alanine) to build the same
CV function as OneOPES, then draws independent structures with no TPS/OPES.

Usage:
  pixi run python scripts/sample_boltz_iid_cvs.py \\
      --yaml data/campaigns/studies/oneopes_trypsin_cv_tempering.yaml \\
      -o outputs/boltz_iid/trypsin_smoke --n-samples 64 --device cuda:0

  # Tempered draw at hottest replica score_scale (for grid calibration):
  pixi run python scripts/sample_boltz_iid_cvs.py \\
      --yaml data/campaigns/studies/oneopes_chignolin_score_tempering_aggressive.yaml \\
      -o outputs/calibration/chignolin/broad --n-samples 256 --score-scale 0.6

  # Long accumulation (resume-safe; ``--n-samples 0`` runs until killed):
  pixi run python scripts/sample_boltz_iid_cvs.py \\
      --yaml data/campaigns/studies/oneopes_chignolin_score_tempering_aggressive.yaml \\
      -o outputs/boltz_iid/chignolin_hill --n-samples 0 --device cuda:0
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import torch

from tps_cofolding.evaluation.tps.studies.oneopes import load_campaign_yaml
from tps_cofolding.evaluation.tps.studies._kernel_build import (
    build_live_boltz_kernel,
    build_live_boltz_score_tempering_kernel,
    build_study_cv_fn_with_context,
)
from tps_cofolding.paths import repo_root
from tps_cofolding.physics.bias.calibration import build_iid_cv_summary
from tps_cofolding.physics.bias.factory import resolve_bias_config_from_campaign

logger = logging.getLogger(__name__)


def resolve_sample_target(n_samples: int) -> int | None:
    """Return finite sample budget, or ``None`` for unbounded accumulation."""
    n = int(n_samples)
    if n <= 0:
        return None
    return n


def append_cv_samples(path: Path, new_rows: np.ndarray) -> np.ndarray:
    """Append CV rows to ``path`` atomically; return the full stacked array."""
    new = np.asarray(new_rows, dtype=np.float64)
    if new.ndim != 2:
        raise ValueError(f"new_rows must be 2-D; got shape {new.shape}")
    if path.is_file():
        prev = np.load(path)
        if prev.ndim != 2 or prev.shape[1] != new.shape[1]:
            raise ValueError(
                f"CV width mismatch: stored {getattr(prev, 'shape', None)} vs new {new.shape}",
            )
        stacked = np.concatenate([prev, new], axis=0)
    else:
        stacked = new
    tmp = path.with_suffix(".tmp.npy")
    np.save(tmp, stacked)
    tmp.replace(path)
    return stacked


def _live_atom_count_from_context(context: dict) -> int | None:
    session = context.get("session")
    if session is None:
        return None
    bundle = getattr(session, "bundle", session)
    atom_mask = getattr(bundle, "atom_mask", None)
    if atom_mask is not None:
        return int(atom_mask.shape[-1])
    return getattr(session, "n_atoms", None)


def _pad_coords_to_live(coords: np.ndarray, n_live: int | None) -> np.ndarray:
    """Pad or truncate coordinates to the live Boltz atom window."""
    c = np.asarray(coords, dtype=np.float64).reshape(-1, 3)
    if n_live is None or c.shape[0] == n_live:
        return c
    if c.shape[0] > n_live:
        return c[:n_live]
    out = np.zeros((n_live, 3), dtype=np.float64)
    out[: c.shape[0]] = c
    return out


def _predict_iid_coords_batch(
    bundle: object,
    batch_size: int,
    *,
    n_live: int | None = None,
) -> np.ndarray:
    model = bundle.model  # type: ignore[attr-defined]
    if getattr(bundle, "all_atom_topology", None) is not None:
        batch = bundle.batch  # type: ignore[attr-defined]
    else:
        batch = getattr(bundle, "heavy_batch", None) or bundle.batch  # type: ignore[attr-defined]
    pa = model.predict_args
    n = max(1, int(batch_size))
    model.eval()
    with torch.inference_mode():
        out = model(
            batch,
            recycling_steps=pa["recycling_steps"],
            num_sampling_steps=pa["sampling_steps"],
            diffusion_samples=n,
            max_parallel_samples=pa.get("max_parallel_samples"),
            run_confidence_sequentially=True,
        )
    coords_b = out["sample_atom_coords"]
    rows = [
        _pad_coords_to_live(
            np.asarray(coords_b[i].detach().float().cpu().numpy(), dtype=np.float64),
            n_live,
        )
        for i in range(int(coords_b.shape[0]))
    ]
    return np.stack(rows, axis=0)


def _predict_tempered_coords_batch(
    kernel: object,
    batch_size: int,
    *,
    score_scale: float,
    n_live: int | None = None,
) -> np.ndarray:
    """Draw i.i.d. structures via reverse-SDE ``generate_path`` at ``score_scale``."""
    rows: list[np.ndarray] = []
    n = max(1, int(batch_size))
    for _ in range(n):
        path = kernel.generate_path(batch_size=1, score_scale=float(score_scale))  # type: ignore[operator]
        terminal = path.terminal[0].detach().float().cpu().numpy()
        rows.append(_pad_coords_to_live(terminal, n_live))
    return np.stack(rows, axis=0)


def _eval_cv_batch(cv_fn: object, coords: np.ndarray, device: torch.device) -> np.ndarray:
    rows: list[list[float]] = []
    for row in coords:
        c = torch.as_tensor(row, device=device, dtype=torch.float64)
        cv = cv_fn(c)  # type: ignore[operator]
        if isinstance(cv, torch.Tensor):
            rows.append([float(v) for v in cv.detach().cpu().reshape(-1).tolist()])
        else:
            rows.append([float(v) for v in cv])
    return np.asarray(rows, dtype=np.float64)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--yaml", type=Path, required=True)
    parser.add_argument("--output", "-o", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=20260722)
    parser.add_argument(
        "--score-scale",
        type=float,
        default=1.0,
        help="Reverse-SDE score scale (1.0 = model predict; !=1 uses generate_path)",
    )
    parser.add_argument(
        "--n-samples",
        type=int,
        default=128,
        help="Target sample count; <=0 means run until killed (resume-safe)",
    )
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument(
        "--model-id",
        default=None,
        help="Boltz-chassis perturbation (e.g. confornet_phi); default from campaign YAML",
    )
    parser.add_argument(
        "--save-every",
        type=int,
        default=1,
        help="Write cv_samples.npy / summary every N batches (default: 1)",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")

    yaml_path = args.yaml if args.yaml.is_absolute() else repo_root() / args.yaml
    campaign = load_campaign_yaml(yaml_path)
    bias_cfg = resolve_bias_config_from_campaign(campaign)
    out_dir = args.output.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    score_scale = float(args.score_scale)
    model_id = None if args.model_id in (None, "", "boltz2") else str(args.model_id)

    use_tempered = abs(score_scale - 1.0) > 1e-12 or model_id is not None
    if use_tempered:
        kernel, context = build_live_boltz_score_tempering_kernel(
            campaign,
            yaml_path=yaml_path,
            device=str(args.device),
            seed=int(args.seed),
            model_id=model_id or args.model_id,
        )
    else:
        kernel, context = build_live_boltz_kernel(
            campaign,
            yaml_path=yaml_path,
            device=str(args.device),
            seed=int(args.seed),
        )

    cv_fn = build_study_cv_fn_with_context(
        campaign,
        bias_cfg,
        kernel_context=context,
    )
    bundle = context["session"].bundle
    device = torch.device(args.device)
    n_live = _live_atom_count_from_context(context)

    n_target = resolve_sample_target(int(args.n_samples))
    batch_size = max(1, int(args.batch_size))
    save_every = max(1, int(args.save_every))
    cvs_path = out_dir / "cv_samples.npy"
    summary_path = out_dir / "iid_cv_summary.json"
    n_total = int(np.load(cvs_path).shape[0]) if cvs_path.is_file() else 0
    if n_total > 0:
        logger.info("Resuming with %d stored CV samples", n_total)
    if n_target is not None and n_total >= n_target:
        logger.info("Already have %d >= target %d; nothing to do", n_total, n_target)
        return 0

    t0 = time.perf_counter()
    batches_since_save = 0
    stacked = np.load(cvs_path) if cvs_path.is_file() else None

    def _write_summary(arr: np.ndarray) -> dict[str, object]:
        summary = build_iid_cv_summary(
            arr,
            cv_names=list(bias_cfg.cvs),
            yaml=str(yaml_path),
            elapsed_s=time.perf_counter() - t0,
            seed=int(args.seed),
            device=str(args.device),
            n_target=n_target,
            score_scale=score_scale,
        )
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary

    while n_target is None or n_total < n_target:
        n_draw = batch_size
        if n_target is not None:
            n_draw = min(batch_size, n_target - n_total)
        if use_tempered:
            coords = _predict_tempered_coords_batch(
                kernel,
                n_draw,
                score_scale=1.0 if model_id is not None and abs(score_scale - 1.0) <= 1e-12 else score_scale,
                n_live=n_live,
            )
        else:
            coords = _predict_iid_coords_batch(bundle, n_draw, n_live=n_live)
        cvs = _eval_cv_batch(cv_fn, coords, device)
        stacked = append_cv_samples(cvs_path, cvs)
        n_total = int(stacked.shape[0])
        batches_since_save += 1
        logger.info(
            "i.i.d. +%d (score_scale=%.3f) -> n=%d",
            n_draw,
            score_scale,
            n_total,
        )
        if batches_since_save >= save_every or (n_target is not None and n_total >= n_target):
            _write_summary(stacked)
            batches_since_save = 0

    assert stacked is not None
    summary = _write_summary(stacked)
    logger.info("Wrote %s and %s", cvs_path, summary_path)
    logger.info(
        "CV ranges: min=%s max=%s std=%s",
        summary["cv_min"],
        summary["cv_max"],
        summary["cv_std"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
