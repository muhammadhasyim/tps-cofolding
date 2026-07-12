#!/usr/bin/env python3
"""Offline CLI for OneOPES replica-0 multi-CV diagnostic dumps.

Loads ``replica0_cv_dump.json`` or recomputes from a checkpoint's
``replica0_samples``, then writes the diagnostic PNG (sample density +
OPES-reweighted 2D FES). Not a Boltzmann FES.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import torch

from tps_cofolding.config.yaml_config import load_yaml
from tps_cofolding.evaluation.tps.oneopes_cv_dump import (
    stored_replica0_cv_names,
    try_write_replica0_cv_dump,
    write_replica0_cv_dump_png,
)
from tps_cofolding.evaluation.tps.oneopes_fes import Replica0Sample
from tps_cofolding.paths import repo_root
from tps_cofolding.physics.bias.factory import resolve_bias_config_from_campaign

logger = logging.getLogger(__name__)


def _resolve_checkpoint(study_dir: Path) -> Path:
    ckpt_root = study_dir / "checkpoints"
    latest = ckpt_root / "LATEST"
    if latest.is_file():
        step_dir = ckpt_root / latest.read_text(encoding="utf-8").strip()
        return step_dir / "rank_000" / "state.pt"
    steps = sorted(ckpt_root.glob("step_*"))
    if not steps:
        raise FileNotFoundError(f"No checkpoints under {ckpt_root}")
    return steps[-1] / "rank_000" / "state.pt"


def _samples_from_payload(payload: dict) -> list[Replica0Sample]:
    return [
        Replica0Sample(
            mc_step=int(item["mc_step"]),
            cv=tuple(float(v) for v in item["cv"]),
            explore_bias_kbt=float(item["explore_bias_kbt"]),
        )
        for item in payload.get("replica0_samples", [])
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--study-dir", type=Path, help="OneOPES study output directory")
    src.add_argument("--checkpoint", type=Path, help="Path to rank_000/state.pt")
    src.add_argument(
        "--json",
        type=Path,
        help="Existing replica0_cv_dump.json (PNG only)",
    )
    parser.add_argument(
        "--campaign-yaml",
        type=Path,
        default=repo_root() / "data/campaigns/studies/oneopes_alanine_cv_tempering.yaml",
    )
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)

    if args.json is not None:
        payload = json.loads(args.json.read_text(encoding="utf-8"))
        out = args.output or args.json.with_suffix(".png")
        write_replica0_cv_dump_png(out, payload)
        logger.info("Wrote %s", out)
        return 0

    ckpt_path = args.checkpoint
    study_dir = args.study_dir
    if ckpt_path is None:
        assert study_dir is not None
        # Prefer existing dump JSON at study root when present.
        existing = study_dir / "replica0_cv_dump.json"
        if existing.is_file() and args.output is None:
            payload = json.loads(existing.read_text(encoding="utf-8"))
            out = study_dir / "replica0_cv_dump.png"
            write_replica0_cv_dump_png(out, payload)
            logger.info("Wrote %s from %s", out, existing)
            return 0
        ckpt_path = _resolve_checkpoint(study_dir)
    elif study_dir is None:
        study_dir = ckpt_path.parents[2]

    campaign = load_yaml(args.campaign_yaml)
    bias_cfg = resolve_bias_config_from_campaign(campaign)
    fes_cfg = (campaign.get("study") or {}).get("fes") or {}
    dump_raw = fes_cfg.get("dump_cvs") or ["phi", "psi"]
    dump_cvs = tuple(str(c) for c in dump_raw)
    aux_raw = (bias_cfg.params or {}).get("aux_cvs") or ()
    aux_names = tuple(str(c) for c in aux_raw)
    stored = stored_replica0_cv_names(bias_cfg.cvs, aux_names, dump_cvs=dump_cvs)

    payload_pt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    samples = _samples_from_payload(payload_pt)
    out_json = args.output.with_suffix(".json") if args.output else (study_dir / "replica0_cv_dump.json")
    out_png = args.output if args.output else (study_dir / "replica0_cv_dump.png")
    if out_png.suffix.lower() != ".png":
        out_png = out_png.with_suffix(".png")

    result = try_write_replica0_cv_dump(
        samples,
        out_json=out_json,
        out_png=out_png,
        dump_cvs=dump_cvs,
        stored_cv_names=stored,
        fes_cfg=fes_cfg if isinstance(fes_cfg, dict) else {},
        bias_sigma=(bias_cfg.params or {}).get("sigma", 0.2),
    )
    if result is None:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
