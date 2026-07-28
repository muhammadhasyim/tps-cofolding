#!/usr/bin/env python3
"""Evaluate Stage-B production gates for a OneOPES score-tempering run.


Gates (plan):
  * per-replica ESS/n >= 0.2 (post-burnin / post-transient preferred)
  * >= 4 reversible transitions between the two dump-CV basins
  * stable deltaF across the last two checkpoints (optional if only one)

Example::

    pixi run python scripts/check_oneopes_stage_gates.py \\
        --run-dir outputs/oneopes/kinase_dfg_score_tempering_stage_b
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from tps_cofolding.evaluation.tps.oneopes_cv_dump import (
    ess_diagnostics_from_log_weights,
)
from tps_cofolding.evaluation.tps.oneopes_fes import reweight_log_weights_for_samples


_STEP_RE = re.compile(r"step_(\d+)")


def _latest_dumps(run_dir: Path, *, n: int = 2) -> list[tuple[int, dict]]:
    cps = sorted(
        [p for p in run_dir.glob("checkpoints/step_*") if p.is_dir()],
        key=lambda p: int(_STEP_RE.search(p.name).group(1))  # type: ignore[union-attr]
        if _STEP_RE.search(p.name)
        else -1,
    )
    out: list[tuple[int, dict]] = []
    for cp in reversed(cps):
        path = cp / "all_replicas_cv_dump.json"
        if not path.is_file():
            continue
        step = int(_STEP_RE.search(cp.name).group(1))  # type: ignore[union-attr]
        out.append((step, json.loads(path.read_text())))
        if len(out) >= n:
            break
    return list(reversed(out))


def _count_reversible_transitions(samples: list[dict], *, cv_idx: int = 0) -> int:
    """Count A↔B crossings using median split on dump CV0 (heuristic)."""
    rows = sorted(
        [r for r in samples if int(r.get("replica_idx", 0)) == 0],
        key=lambda r: int(r["mc_step"]),
    )
    if len(rows) < 4:
        return 0
    vals = np.asarray([float(r["cv"][cv_idx]) for r in rows], dtype=np.float64)
    mid = float(np.median(vals))
    state = vals > mid
    flips = int(np.sum(state[1:] != state[:-1]))
    # A reversible transition requires a return; floor(flips/2).
    return int(flips // 2)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--ess-min", type=float, default=0.2)
    parser.add_argument("--min-reversible", type=int, default=4)
    parser.add_argument("--kbt0", type=float, default=2.4943398)
    parser.add_argument("--tempering-mode", type=str, default="score_tempering")
    args = parser.parse_args()

    dumps = _latest_dumps(args.run_dir, n=2)
    if not dumps:
        raise SystemExit(f"no dumps under {args.run_dir}")
    step, dump = dumps[-1]
    samples = dump["samples"]
    # Prefer frozen bias when present.
    for row in samples:
        if row.get("frozen_bias_kbt") is not None:
            row["explore_bias_kbt"] = float(row["frozen_bias_kbt"])

    by_rep: dict[int, list] = {}
    for row in samples:
        by_rep.setdefault(int(row["replica_idx"]), []).append(row)

    print(f"run={args.run_dir} checkpoint_step={step}")
    all_pass = True
    for rid, rows in sorted(by_rep.items()):
        logw = reweight_log_weights_for_samples(
            rows,
            kbt0=float(args.kbt0),
            tempering_mode=args.tempering_mode,
        )
        diag = ess_diagnostics_from_log_weights(logw)
        ess_n = float(diag["post_transient_ess_over_n"])
        ok = ess_n >= float(args.ess_min)
        all_pass = all_pass and ok
        print(
            f"  replica {rid}: ESS/n_post={ess_n:.4f} "
            f"std(betaV)={diag['std_bias_kbt']:.3f} "
            f"{'PASS' if ok else 'FAIL'}",
        )

    n_rev = _count_reversible_transitions(samples)
    rev_ok = n_rev >= int(args.min_reversible)
    all_pass = all_pass and rev_ok
    print(f"  reversible_transitions≈{n_rev} {'PASS' if rev_ok else 'FAIL'}")

    if len(dumps) == 2:
        # Cheap stability: relative change in pooled ESS/n.
        def _ess_n(d: dict) -> float:
            logw = reweight_log_weights_for_samples(
                d["samples"],
                kbt0=float(args.kbt0),
                tempering_mode=args.tempering_mode,
            )
            return float(ess_diagnostics_from_log_weights(logw)["ess_over_n"])

        a = _ess_n(dumps[0][1])
        b = _ess_n(dumps[1][1])
        rel = abs(b - a) / max(a, 1e-12)
        stable = rel < 0.5
        all_pass = all_pass and stable
        print(f"  ess_n stability |Δ|/prev={rel:.3f} {'PASS' if stable else 'FAIL'}")

    print("OVERALL", "PASS" if all_pass else "FAIL")
    raise SystemExit(0 if all_pass else 1)


if __name__ == "__main__":
    main()
