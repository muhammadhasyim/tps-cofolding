#!/usr/bin/env python3
"""Unbiased i.i.d. Boltz sampling projected onto OneOPES study CVs.

Uses a study campaign YAML (trypsin / chignolin / alanine) to build the same
CV function as OneOPES, then draws independent structures with no TPS/OPES.

Usage:
  pixi run python scripts/sample_boltz_iid_cvs.py \\
      --yaml data/campaigns/studies/oneopes_trypsin_cv_tempering.yaml \\
      -o outputs/boltz_iid/trypsin_smoke --n-samples 64 --device cuda:0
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
    build_study_cv_fn_with_context,
)
from tps_cofolding.paths import repo_root
from tps_cofolding.physics.bias.factory import resolve_bias_config_from_campaign

logger = logging.getLogger(__name__)


def _predict_iid_coords_batch(bundle: object, batch_size: int) -> np.ndarray:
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
    mask = batch["atom_pad_mask"][0].bool()
    return np.asarray(coords_b[:, mask].detach().float().cpu().numpy(), dtype=np.float64)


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
    parser.add_argument("--n-samples", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=2)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")

    yaml_path = args.yaml if args.yaml.is_absolute() else repo_root() / args.yaml
    campaign = load_campaign_yaml(yaml_path)
    bias_cfg = resolve_bias_config_from_campaign(campaign)
    out_dir = args.output.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    kernel, context = build_live_boltz_kernel(
        campaign,
        yaml_path=yaml_path,
        device=str(args.device),
        seed=int(args.seed),
    )
    del kernel  # IID uses the session bundle only
    cv_fn = build_study_cv_fn_with_context(
        campaign,
        bias_cfg,
        kernel_context=context,
    )
    bundle = context["session"].bundle
    device = torch.device(args.device)

    n_target = max(1, int(args.n_samples))
    batch_size = max(1, int(args.batch_size))
    cvs_path = out_dir / "cv_samples.npy"
    all_cvs: list[np.ndarray] = []
    if cvs_path.is_file():
        prev = np.load(cvs_path)
        all_cvs.append(prev)
        logger.info("Resuming with %d stored CV samples", int(prev.shape[0]))

    n_total = int(sum(a.shape[0] for a in all_cvs))
    t0 = time.perf_counter()
    while n_total < n_target:
        n_draw = min(batch_size, n_target - n_total)
        coords = _predict_iid_coords_batch(bundle, n_draw)
        cvs = _eval_cv_batch(cv_fn, coords, device)
        all_cvs.append(cvs)
        n_total += int(cvs.shape[0])
        logger.info("i.i.d. +%d -> n=%d", n_draw, n_total)

    stacked = np.concatenate(all_cvs, axis=0)[:n_target]
    np.save(cvs_path, stacked)
    summary = {
        "n_samples": int(stacked.shape[0]),
        "cv_names": list(bias_cfg.cvs),
        "cv_min": stacked.min(axis=0).tolist(),
        "cv_max": stacked.max(axis=0).tolist(),
        "cv_std": stacked.std(axis=0).tolist(),
        "cv_mean": stacked.mean(axis=0).tolist(),
        "yaml": str(yaml_path),
        "elapsed_s": time.perf_counter() - t0,
        "seed": int(args.seed),
        "device": str(args.device),
        "note": (
            "If IID CV support is confined to the bound/folded pocket, "
            "acceptance-only OPES cannot invent unbound/unfolded states."
        ),
    }
    (out_dir / "iid_cv_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    logger.info("Wrote %s and iid_cv_summary.json", cvs_path)
    logger.info(
        "CV ranges: min=%s max=%s std=%s",
        summary["cv_min"],
        summary["cv_max"],
        summary["cv_std"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
