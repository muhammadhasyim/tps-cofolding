#!/usr/bin/env python3
"""Score two-state diversity on the TM_0287v2 ConforNet transfer ladder.

Each rung directory must contain ``rmsd_by_state.npy`` of shape ``(n, 2)``
(Ångström RMSD to the two reference states). Prints a table and writes JSON.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from tps_cofolding.evaluation.confornet_transfer_ladder import (
    hypothesis_decay,
    load_ladder,
    score_ladder,
)
from tps_cofolding.paths import repo_root


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--samples-root",
        type=Path,
        required=True,
        help="Directory with <target_id>/rmsd_by_state.npy per rung",
    )
    parser.add_argument("--budget", type=int, default=20)
    parser.add_argument("--n-boot", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("-o", "--output", type=Path, default=None)
    args = parser.parse_args()

    rungs = load_ladder()
    rmsds = []
    for rung in rungs:
        path = args.samples_root / rung.target_id / "rmsd_by_state.npy"
        if not path.is_file():
            raise SystemExit(f"missing {path}")
        rmsds.append(np.load(path))

    result = score_ladder(
        rungs, rmsds, budget=args.budget, n_boot=args.n_boot, seed=args.seed
    )
    rows = []
    print(
        f"{'rung':<4} {'target':<20} {'d_TM':>7} {'f0':>6} {'f1':>6} "
        f"{'div':>6} {'cov@B':>6}"
    )
    for i, scored in enumerate(result.rungs, start=1):
        print(
            f"{i:<4} {scored.target_id:<20} {scored.tm_distance:7.3f} "
            f"{scored.frac_state_0:6.3f} {scored.frac_state_1:6.3f} "
            f"{scored.diversity_index:6.3f} {scored.both_states_coverage:6.3f}"
        )
        rows.append(
            {
                "rung": i,
                "target_id": scored.target_id,
                "tm_distance": scored.tm_distance,
                "frac_state_0": scored.frac_state_0,
                "frac_state_1": scored.frac_state_1,
                "diversity_index": scored.diversity_index,
                "both_states_coverage": scored.both_states_coverage,
            }
        )
    print(
        f"spearman(d_TM, diversity) rho={result.spearman_rho:.3f} "
        f"p={result.spearman_p:.3g} decay={hypothesis_decay(result)}"
    )
    payload = {
        "spearman_rho": result.spearman_rho,
        "spearman_p": result.spearman_p,
        "hypothesis_decay": hypothesis_decay(result),
        "rungs": rows,
    }
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    else:
        default = repo_root() / "outputs" / "confornet_transfer_ladder" / "scores.json"
        default.parent.mkdir(parents=True, exist_ok=True)
        default.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {default}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
