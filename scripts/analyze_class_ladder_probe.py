#!/usr/bin/env python3
"""Summarize Q and CV span from a 5-rung stochastic-Heun probe dump."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping

import numpy as np

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from scripts.generate_stochastic_heun_dense_yamls import SYSTEM_SPECS
from tps_cofolding.evaluation.tps.stochastic_heun_ladder import (
    choose_gamma_hot_from_live_span,
)
from tps_cofolding.evaluation.tps.tempering_ladder import (
    n_rungs_for_score_span,
    plan_score_ladder,
)

_STEP_RE = re.compile(r"step_0*(\d+)")


def newest_dump(run_dir: Path) -> Path:
    ck = run_dir / "checkpoints"
    cands: list[tuple[int, Path]] = []
    if ck.is_dir():
        for child in ck.iterdir():
            match = _STEP_RE.search(child.name)
            dump = child / "all_replicas_cv_dump.json"
            if match and dump.is_file():
                cands.append((int(match.group(1)), dump))
    if not cands:
        raise FileNotFoundError(f"no all_replicas_cv_dump.json under {ck}")
    return max(cands, key=lambda item: item[0])[1]


def summarize_probe_dump(
    dump: Mapping[str, Any],
    *,
    explode_max: float,
) -> dict[str, Any]:
    """Per-rung Q / CV0 max and the hottest γ that stayed in the box."""
    by_gamma: dict[float, list[tuple[float, float]]] = defaultdict(list)
    for raw in dump.get("samples") or []:
        gamma = raw.get("replica_score_scale")
        q = raw.get("path_score_quadratic")
        cv = raw.get("cv") or []
        if gamma is None or q is None or not cv:
            continue
        by_gamma[float(gamma)].append((float(q), abs(float(cv[0]))))
    if not by_gamma:
        raise ValueError("dump has no samples with path_score_quadratic and cv")

    rungs: dict[str, dict[str, Any]] = {}
    live: list[tuple[float, float]] = []
    all_q: list[float] = []
    for gamma in sorted(by_gamma, reverse=True):
        qs = np.asarray([q for q, _ in by_gamma[gamma]], dtype=float)
        cvs = np.asarray([cv for _, cv in by_gamma[gamma]], dtype=float)
        cv0_max = float(np.max(cvs))
        exploded = cv0_max > float(explode_max)
        rungs[f"{gamma:.2f}"] = {
            "gamma": gamma,
            "n": int(qs.size),
            "Q_median": float(np.median(qs)),
            "Q_p90": float(np.percentile(qs, 90)),
            "cv0_max": cv0_max,
            "exploded": exploded,
        }
        live.append((gamma, cv0_max))
        all_q.extend(float(q) for q in qs)

    q_arr = np.asarray(all_q, dtype=float)
    gamma_hot = choose_gamma_hot_from_live_span(live, explode_max=float(explode_max))
    surviving = [row for row in rungs.values() if not row["exploded"]]
    if not surviving:
        surviving = list(rungs.values())
    q_p90 = max(float(row["Q_p90"]) for row in surviving)
    q_med_surv = float(np.median([row["Q_median"] for row in surviving]))
    return {
        "n_samples": int(q_arr.size),
        "explode_max": float(explode_max),
        "rungs": rungs,
        "Q_median": q_med_surv,
        "Q_p90": q_p90,
        "gamma_hot": float(gamma_hot),
        "n_rungs_at_target_kl": n_rungs_for_score_span(
            gamma_hot=float(gamma_hot),
            quadratic=q_p90,
            target_kl=1.0,
        ),
        "window_gammas": list(
            plan_score_ladder(quadratic=q_p90, target_kl=1.0, gamma_hot=float(gamma_hot))[-12:],
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--system", required=True, choices=sorted(SYSTEM_SPECS))
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    spec = SYSTEM_SPECS[args.system]
    dump_path = newest_dump(args.run_dir)
    dump = json.loads(dump_path.read_text(encoding="utf-8"))
    summary = summarize_probe_dump(dump, explode_max=spec.explode_max)
    summary["system"] = args.system
    summary["source_dump"] = str(dump_path)
    out = args.out or (args.run_dir / "probe_summary.json")
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: summary[k] for k in (
        "system", "n_samples", "Q_p90", "gamma_hot", "n_rungs_at_target_kl",
    )}, indent=2))
    for key, row in summary["rungs"].items():
        flag = " EXPLODE" if row["exploded"] else ""
        print(
            f"  γ={key:>5}  Q_med={row['Q_median']:.3e}  "
            f"Q_p90={row['Q_p90']:.3e}  cv0_max={row['cv0_max']:.3f}{flag}"
        )
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
