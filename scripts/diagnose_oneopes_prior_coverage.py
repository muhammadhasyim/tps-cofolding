#!/usr/bin/env python3
"""Offline diagnosis: per-replica CV coverage from OneOPES checkpoints.

Quantifies whether acceptance-only OPES ever leaves the peaked Boltz prior
basin (trypsin unbinding / chignolin multi-basin).

Usage:
  pixi run python scripts/diagnose_oneopes_prior_coverage.py \\
      --state outputs/oneopes/trypsin_explore_cuda0/checkpoints/.../rank_000/state.pt \\
      --unbound-cv0-min 1.5 \\
      --output outputs/oneopes/trypsin_explore_cuda0/prior_coverage.json
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch


def _load_rows(state_pt: Path) -> tuple[list[tuple[int, tuple[float, ...]]], int, int]:
    st = torch.load(state_pt, map_location="cpu", weights_only=False)
    rows_raw = st.get("all_replica_samples") or []
    rows: list[tuple[int, tuple[float, ...]]] = []
    for r in rows_raw:
        if hasattr(r, "cv"):
            cv = tuple(float(x) for x in r.cv)
            idx = int(r.replica_idx)
        elif isinstance(r, dict):
            cv = tuple(float(x) for x in r["cv"])
            idx = int(r["replica_idx"])
        else:
            continue
        if len(cv) >= 2:
            rows.append((idx, cv[:2]))
    completed = int(st.get("completed_round", 0))
    n_kernels = 0
    bg = st.get("bias_graph") or {}
    nodes = bg.get("nodes") or {}
    slots = bg.get("replica_slots") or []
    if slots and nodes:
        explore_id = slots[0].get("explore")
        node = nodes.get(explore_id) or {}
        inner_id = node.get("inner_id")
        state = None
        if inner_id and nodes.get(inner_id, {}).get("state") is not None:
            state = nodes[inner_id]["state"]
        elif node.get("state") is not None:
            state = node["state"]
        if isinstance(state, dict):
            n_kernels = int(state.get("n_kernels", 0) or 0)
    return rows, completed, n_kernels


def summarize(
    state_pt: Path,
    *,
    unbound_cv0_min: float | None,
    grid_max: tuple[float, float] | None,
    n_bins: int,
) -> dict[str, Any]:
    rows, completed, n_kernels = _load_rows(state_pt)
    by: dict[int, list[tuple[float, float]]] = defaultdict(list)
    for idx, cv in rows:
        by[idx].append((cv[0], cv[1]))

    per_replica: list[dict[str, Any]] = []
    for idx in sorted(by):
        a = np.asarray(by[idx], dtype=np.float64)
        entry: dict[str, Any] = {
            "replica_idx": int(idx),
            "n": int(a.shape[0]),
            "cv0_min": float(a[:, 0].min()),
            "cv0_max": float(a[:, 0].max()),
            "cv0_std": float(a[:, 0].std()),
            "cv1_min": float(a[:, 1].min()),
            "cv1_max": float(a[:, 1].max()),
            "cv1_std": float(a[:, 1].std()),
        }
        if unbound_cv0_min is not None:
            entry["frac_cv0_ge_unbound"] = float((a[:, 0] >= unbound_cv0_min).mean())
        per_replica.append(entry)

    pooled = np.asarray([cv for _, cv in rows], dtype=np.float64) if rows else np.zeros((0, 2))
    nonzero_bins = 0
    n_bins_total = int(n_bins) * int(n_bins)
    if pooled.size and grid_max is not None:
        h, _, _ = np.histogram2d(
            pooled[:, 0],
            pooled[:, 1],
            bins=int(n_bins),
            range=[[0.0, float(grid_max[0])], [0.0, float(grid_max[1])]],
        )
        nonzero_bins = int((h > 0).sum())

    payload: dict[str, Any] = {
        "state": str(state_pt),
        "completed_round": completed,
        "n_kernels": n_kernels,
        "n_all_samples": len(rows),
        "n_replicas": len(per_replica),
        "per_replica": per_replica,
        "pooled": {
            "cv0_min": float(pooled[:, 0].min()) if len(pooled) else None,
            "cv0_max": float(pooled[:, 0].max()) if len(pooled) else None,
            "cv1_min": float(pooled[:, 1].min()) if len(pooled) else None,
            "cv1_max": float(pooled[:, 1].max()) if len(pooled) else None,
            "nonzero_bins": nonzero_bins,
            "n_bins_total": n_bins_total,
            "frac_supported": (nonzero_bins / n_bins_total) if n_bins_total else None,
        },
        "diagnosis": {
            "unbound_cv0_min": unbound_cv0_min,
            "any_replica_reached_unbound": (
                any(
                    float(r.get("frac_cv0_ge_unbound", 0.0)) > 0.0
                    for r in per_replica
                )
                if unbound_cv0_min is not None
                else None
            ),
            "note": (
                "If no replica reaches unbound/unfolded CV support, acceptance-only "
                "OPES cannot manufacture those states from a peaked Boltz prior."
            ),
        },
    }
    return payload


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--state", type=Path, required=True)
    p.add_argument("--output", "-o", type=Path, default=None)
    p.add_argument(
        "--unbound-cv0-min",
        type=float,
        default=None,
        help="Threshold on CV0 for 'unbound' (e.g. 1.5 nm funnel_proj)",
    )
    p.add_argument("--grid-max0", type=float, default=None)
    p.add_argument("--grid-max1", type=float, default=None)
    p.add_argument("--n-bins", type=int, default=72)
    args = p.parse_args(argv)

    grid_max = None
    if args.grid_max0 is not None and args.grid_max1 is not None:
        grid_max = (float(args.grid_max0), float(args.grid_max1))

    payload = summarize(
        args.state,
        unbound_cv0_min=args.unbound_cv0_min,
        grid_max=grid_max,
        n_bins=int(args.n_bins),
    )
    text = json.dumps(payload, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
        print(f"Wrote {args.output}")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
