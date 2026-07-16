#!/usr/bin/env python3
"""Prior-exploration KPIs: OneOPES vs Boltz i.i.d. (not MD).

Reports secondary-basin occupancy, rare φ<0 rate, V contrast / ε-saturation,
and rough deposits/round from the latest checkpoint.

Usage:
  pixi run python scripts/diagnose_alanine_prior_explore.py
  pixi run python scripts/diagnose_alanine_prior_explore.py \\
      --checkpoint-dir outputs/oneopes/alanine_aggressive_cuda0/checkpoints
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from tps_cofolding.evaluation.tps.prior_explore_metrics import (
    SECONDARY_BASIN,
    compute_prior_explore_kpis,
    warn_if_bias_saturated,
)
from tps_cofolding.paths import repo_root


def main(argv: list[str] | None = None) -> int:
    root = repo_root()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=root / "outputs/oneopes/alanine_1m_cuda1/checkpoints",
    )
    parser.add_argument(
        "--iid-dir",
        type=Path,
        default=root / "outputs/boltz_iid/alanine_cuda1",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path to write KPI JSON (default: <checkpoint-dir>/../prior_explore_kpis.json)",
    )
    parser.add_argument("--v-bins", type=int, default=36)
    args = parser.parse_args(argv)

    latest = args.checkpoint_dir / "LATEST"
    if not latest.is_file():
        raise SystemExit(f"Missing {latest}")
    gen = latest.read_text(encoding="utf-8").strip()
    state_path = args.checkpoint_dir / gen / "rank_000" / "state.pt"
    st = torch.load(state_path, map_location="cpu", weights_only=False)

    kpis = compute_prior_explore_kpis(
        st,
        iid_dir=args.iid_dir,
        v_n_bins=args.v_bins,
    )
    payload = kpis.to_dict()
    payload["checkpoint_gen"] = gen
    payload["secondary_basin"] = dict(SECONDARY_BASIN)
    warn = warn_if_bias_saturated(kpis.v_contrast_kbt)
    if warn:
        payload["saturation_warning"] = warn

    out = args.output_json
    if out is None:
        out = args.checkpoint_dir.parent / "prior_explore_kpis.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"checkpoint: {gen}  round={kpis.completed_round}")
    print(
        f"secondary basin: replica0={100*kpis.secondary_frac_replica0:.2f}%  "
        f"iid={100*kpis.secondary_frac_iid:.2f}%  "
        f"ratio={kpis.secondary_ratio_vs_iid:.3f}",
    )
    print(
        f"phi<0: replica0={100*kpis.phi_neg_frac_replica0:.4f}%  "
        f"iid={100*kpis.phi_neg_frac_iid:.4f}%",
    )
    print(
        f"V/kBT contrast={kpis.v_contrast_kbt:.3f}  "
        f"[{kpis.v_min_kbt:.3f}, {kpis.v_max_kbt:.3f}]  "
        f"saturated={kpis.epsilon_saturated}",
    )
    print(
        f"n_kernels={kpis.n_kernels}  deposits/round~{kpis.deposits_per_round_est}  "
        f"reshuffle_frac={kpis.reshuffle_frac_events}",
    )
    if warn:
        print(f"WARNING: {warn}")
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
