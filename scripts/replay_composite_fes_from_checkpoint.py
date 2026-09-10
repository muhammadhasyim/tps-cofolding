#!/usr/bin/env python3
"""Replay paper-faithful composite FES estimators from a checkpoint root.

Estimators:

* ``state_replay`` — journal kernel bank via ``journal_kernel_fes_2d``
* ``opes`` — sample SNIS (``write_pooled_reweight_fes``, ``estimator=opes``)
* ``mbar`` — sample MBAR with per-rung kernel + multithermal cross-eval
* ``composite`` — deposit + multithermal journal SNIS
* ``r0`` — paper replica-0 explore-only reweight
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from tps_cofolding.evaluation.tps.deposit_journal import (
    journal_kernel_fes_2d,
    load_deposit_journal_jsonl,
    load_multithermal_journal_jsonl,
    write_composite_reweight_fes,
)
from tps_cofolding.evaluation.tps.oneopes_checkpoint import unpack_run_state_payload
from tps_cofolding.evaluation.tps.oneopes_fes import (
    compute_replica0_reweight_fes,
    per_replica_composite_bias_kbt_fn,
    write_pooled_reweight_fes,
)
from tps_cofolding.physics.bias.checkpoint import (
    attach_bias_graph_to_replicas,
    restore_bias_graph_checkpoint,
)
from tps_cofolding.physics.bias.introspection import as_composite_oneopes_bias


def _load_state(path: Path) -> Any:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(payload, dict) and "replicas" in payload:
        run_state, graph = unpack_run_state_payload(payload)
        built = restore_bias_graph_checkpoint(graph, device="cpu")
        attach_bias_graph_to_replicas(run_state.replicas, graph, built)
        return run_state
    raise ValueError(f"unrecognized checkpoint payload: {path}")


def _composites(run_state: Any) -> dict[int, Any]:
    out: dict[int, Any] = {}
    for slot, rep in enumerate(run_state.replicas):
        composite = as_composite_oneopes_bias(rep.explore_bias)
        if composite is None:
            continue
        rid = int(rep.group_idx) if getattr(rep, "group_idx", None) is not None else slot
        out[rid] = composite
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("state_pt", type=Path, help="Path to rank_000/state.pt")
    parser.add_argument(
        "--estimator",
        choices=("state_replay", "opes", "mbar", "composite", "r0"),
        default="composite",
    )
    parser.add_argument(
        "--height-rule",
        default="vanilla",
        help="Journal height rule for state_replay (vanilla/path_weight/snis/mbar/equal_rung)",
    )
    parser.add_argument("--cv-index", type=int, default=0)
    parser.add_argument("--kbt", type=float, default=2.4943398)
    parser.add_argument("--sigma", type=float, default=0.2)
    parser.add_argument("--grid-min", type=float, default=-3.14)
    parser.add_argument("--grid-max", type=float, default=3.14)
    parser.add_argument("--n-bins", type=int, default=100)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--bias-sharing", default="per_group")
    args = parser.parse_args()

    run_state = _load_state(args.state_pt)
    rank_dir = args.state_pt.parent
    out = args.out or (rank_dir / f"replay_{args.estimator}_fes.json")
    composites = _composites(run_state)
    kernels = {rid: c.kernel for rid, c in composites.items()}
    multithermals = {rid: c.multithermal for rid, c in composites.items()}

    if args.estimator == "state_replay":
        journal = list(run_state.deposit_journal)
        if not journal:
            journal_path = rank_dir / "deposit_journal.jsonl"
            journal = load_deposit_journal_jsonl(journal_path)
        axis = np.linspace(args.grid_min, args.grid_max, args.n_bins)
        fes, _centers, _heights = journal_kernel_fes_2d(
            journal,
            args.height_rule,
            axis,
            axis,
            kbt=args.kbt,
        )
        payload = {
            "estimator": "state_replay",
            "height_rule": args.height_rule,
            "fes_kbt": fes.tolist(),
        }
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"wrote {out}")
        return

    if args.estimator == "r0":
        summary = compute_replica0_reweight_fes(
            run_state.replica0_samples,
            cv_index=args.cv_index,
            kbt=args.kbt,
            sigma=args.sigma,
            grid_min=args.grid_min,
            grid_max=args.grid_max,
            n_bins=args.n_bins,
        )
        out.write_text(json.dumps({k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in summary.items()}, indent=2), encoding="utf-8")
        print(f"wrote {out}")
        return

    if args.estimator in {"opes", "mbar"}:
        samples = run_state.all_replica_samples or run_state.replica0_samples
        mbar_fn = None
        if args.estimator == "mbar" and composites:
            mbar_fn = per_replica_composite_bias_kbt_fn(composites, samples)
        write_pooled_reweight_fes(
            samples,
            out_path=out,
            cv_index=args.cv_index,
            kbt=args.kbt,
            sigma=args.sigma,
            grid_min=args.grid_min,
            grid_max=args.grid_max,
            n_bins=args.n_bins,
            estimator=args.estimator,
            replica_ladder=run_state.replica_ladder,
            bias_sharing=args.bias_sharing,
            per_replica_bias_kbt_fn=mbar_fn,
        )
        print(f"wrote {out}")
        return

    deposit = list(run_state.deposit_journal)
    if not deposit:
        dep_path = rank_dir / "deposit_journal.jsonl"
        if dep_path.is_file():
            deposit = load_deposit_journal_jsonl(dep_path)
    mt = list(getattr(run_state, "multithermal_journal", None) or [])
    if not mt:
        mt_path = rank_dir / "multithermal_journal.jsonl"
        if mt_path.is_file():
            mt = load_multithermal_journal_jsonl(mt_path)
    write_composite_reweight_fes(
        deposit,
        mt,
        kernels=kernels,
        multithermals=multithermals,
        out_path=out,
        cv_index=args.cv_index,
        kbt=args.kbt,
        sigma=args.sigma,
        grid_min=args.grid_min,
        grid_max=args.grid_max,
        n_bins=args.n_bins,
    )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
