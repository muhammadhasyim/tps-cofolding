#!/usr/bin/env python3
"""Short GPU smoke: load each focused-paper model and generate one short path.

Usage (from repo root, with the model's pixi env):
  CUDA_VISIBLE_DEVICES=0 pixi run --frozen -e default \\
    python scripts/smoke_focused_models_load_forward.py --model boltz2
  CUDA_VISIBLE_DEVICES=0 pixi run --frozen -e of3p \\
    python scripts/smoke_focused_models_load_forward.py --model of3p
"""

from __future__ import annotations

import argparse
import json
import time
import traceback
from pathlib import Path

import torch
import yaml

from tps_cofolding.config.model_registry import require_ready_model
from tps_cofolding.config.target_registry import require_target
from tps_cofolding.evaluation.tps.studies._kernel_build import build_live_kernel_for_backend
from tps_cofolding.paths import repo_root

STAGE_B_SCORE = {
    "chignolin": "data/campaigns/studies/oneopes_chignolin_score_tempering_stage_b.yaml",
}


def _inject_model_inputs(
    campaign: dict,
    *,
    model_id: str,
    target_id: str,
    group: str,
    root: Path,
) -> None:
    study = campaign.setdefault("study", {})
    if model_id == "of3p":
        q = root / "data" / "of3p_queries" / group / f"{target_id}.json"
        if q.is_file():
            study["query_json"] = str(q)
    if model_id == "protenix":
        p = root / "data" / "protenix_inputs" / group / f"{target_id}.json"
        if p.is_file():
            study["protenix_json"] = str(p)
    if model_id == "confornet_phi":
        from tps_cofolding.config.model_registry import ensure_default_confornet_ckpt

        study["confornet_ckpt"] = str(ensure_default_confornet_ckpt())
    if model_id == "decaf":
        # DeCAF Boltz-1 prep requires MSA or use_msa_server.
        campaign.setdefault("system", {})["use_msa_server"] = True


def run_one(
    *,
    model_id: str,
    target_id: str,
    device: str,
    n_sde_steps: int,
) -> dict:
    root = repo_root()
    model = require_ready_model(model_id)
    target = require_target(target_id, root=root)
    rel = STAGE_B_SCORE[target_id]
    yaml_path = root / rel
    campaign = yaml.safe_load(yaml_path.read_text())
    _inject_model_inputs(
        campaign,
        model_id=model.model_id,
        target_id=target.target_id,
        group=target.group,
        root=root,
    )

    t0 = time.perf_counter()
    kernel, ctx = build_live_kernel_for_backend(
        campaign,
        yaml_path=yaml_path,
        device=device,
        backend=model.backend,
        n_sde_steps=n_sde_steps,
        score_tempering=True,
        model_id=model.model_id,
    )
    t_load = time.perf_counter() - t0

    t1 = time.perf_counter()
    with torch.inference_mode():
        path = kernel.generate_path(batch_size=1, score_scale=1.0)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t_fwd = time.perf_counter() - t1

    traj = path.trajectory
    return {
        "ok": True,
        "model": model.model_id,
        "backend": model.backend,
        "target": target_id,
        "device": device,
        "n_sde_steps": n_sde_steps,
        "load_s": round(t_load, 3),
        "forward_s": round(t_fwd, 3),
        "traj_shape": list(traj.shape),
        "traj_finite": bool(torch.isfinite(traj).all().item()),
        "kernel_context_keys": sorted(ctx.keys()),
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--model",
        required=True,
        choices=("boltz2", "of3p", "protenix", "decaf", "confornet_phi"),
    )
    p.add_argument("--target", default="chignolin", choices=sorted(STAGE_B_SCORE))
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--n-sde-steps", type=int, default=4)
    p.add_argument("--out-json", type=Path, default=None)
    args = p.parse_args()

    result: dict
    try:
        if args.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
        result = run_one(
            model_id=args.model,
            target_id=args.target,
            device=args.device,
            n_sde_steps=int(args.n_sde_steps),
        )
    except Exception as exc:  # noqa: BLE001 - smoke must report any failure
        result = {
            "ok": False,
            "model": args.model,
            "target": args.target,
            "device": args.device,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": traceback.format_exc(),
        }

    text = json.dumps(result, indent=2)
    print(text)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(text + "\n")
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
