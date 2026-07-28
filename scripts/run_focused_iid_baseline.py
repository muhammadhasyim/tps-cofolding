#!/usr/bin/env python3
"""Run i.i.d. baseline for one focused-paper (model, target) cell."""

from __future__ import annotations

import argparse
from pathlib import Path

from tps_cofolding.config.model_registry import require_ready_model
from tps_cofolding.config.target_registry import require_target
from tps_cofolding.evaluation.focused_iid import run_focused_iid_cell
from tps_cofolding.paths import repo_root


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True)
    parser.add_argument("--model", default="boltz2")
    parser.add_argument("--eval-yaml", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--n-samples",
        default="auto",
        help="Sample count or 'auto' to match sibling opes_pt NFE",
    )
    parser.add_argument("--out-root", type=Path, default=None)
    parser.add_argument("--n-rounds", type=int, default=500_000)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()

    root = repo_root()
    target = require_target(args.target, root=root)
    model = require_ready_model(args.model)
    out_root = args.out_root if args.out_root is not None else args.output.parent.parent.parent

    result = run_focused_iid_cell(
        target=target,
        model=model,
        eval_yaml=args.eval_yaml,
        output=args.output,
        device=str(args.device),
        n_samples=args.n_samples,
        out_root=out_root,
        n_rounds=int(args.n_rounds),
        score=bool(args.score),
        repo_root=root,
    )
    print(
        f"iid baseline complete: {result.output_dir} "
        f"(n_samples={result.n_samples}, nfe={result.compute_cost.get('n_model_forwards')})",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
