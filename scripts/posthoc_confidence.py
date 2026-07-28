#!/usr/bin/env python3
"""Post-hoc Boltz confidence rescoring for terminal ensembles."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from tps_cofolding.core.inference.boltz_eval_session import build_boltz_eval_session
from tps_cofolding.evaluation.confidence_rescore import (
    build_confidence_network_kwargs,
    rescore_terminal_ensemble,
)
from tps_cofolding.evaluation.tps.model_cv_fes import load_campaign_dict


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ensemble",
        type=Path,
        required=True,
        help="Path to tps_terminal_ensemble.npz",
    )
    parser.add_argument(
        "--campaign-yaml",
        type=Path,
        required=True,
        help="Campaign YAML used to build the Boltz session",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output NPZ (default: confidence_<model>_<target>.npz beside ensemble)",
    )
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-frames", type=int, default=500)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--model-tag", type=str, default=None, help="Label embedded in output filename")
    args = parser.parse_args(argv)

    ensemble = args.ensemble.expanduser().resolve()
    if not ensemble.is_file():
        raise FileNotFoundError(ensemble)
    campaign = load_campaign_dict(args.campaign_yaml)
    study = campaign.get("study") or {}
    system = campaign.get("system") or {}
    model_tag = args.model_tag or str(
        study.get("model_id") or system.get("model_id") or "boltz2",
    )
    target_tag = Path(str(system.get("boltz_yaml", "target"))).stem
    output = args.output or (
        ensemble.parent / f"confidence_{model_tag}_{target_tag}.npz"
    )

    session = build_boltz_eval_session(
        args.campaign_yaml,
        out_dir=ensemble.parent,
        device=args.device,
        cfg=campaign,
    )
    model = session.bundle.model
    network_kwargs = build_confidence_network_kwargs(
        model,
        session.bundle.batch,
        recycling_steps=int(session.recycling_steps),
    )
    out_path = rescore_terminal_ensemble(
        ensemble,
        output,
        model=model,
        network_kwargs=network_kwargs,
        batch_size=int(args.batch_size),
        max_frames=args.max_frames,
        stride=int(args.stride),
    )
    summary = {
        "ensemble": str(ensemble),
        "output": str(out_path),
        "model_tag": model_tag,
        "target_tag": target_tag,
        "batch_size": int(args.batch_size),
        "max_frames": args.max_frames,
        "stride": int(args.stride),
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
