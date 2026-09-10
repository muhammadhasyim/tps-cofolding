#!/usr/bin/env python3
"""Score official diversity eval pickles by save-step and ConforNet index."""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

_REPO = Path(__file__).resolve().parents[1]
_CONFORNETS = _REPO / "third_party" / "confornets"
if str(_CONFORNETS) not in sys.path:
    sys.path.insert(0, str(_CONFORNETS))

TAU_A = 2.0


def _bin_stats(rmsd: np.ndarray, tau: float) -> dict[str, Any]:
    arr = np.asarray(rmsd, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0:
        raise ValueError(f"rmsd must be (n, n_refs) with n>0, got {arr.shape}")
    return {
        "n": int(arr.shape[0]),
        "min_rmsd": [float(x) for x in arr.min(axis=0)],
        "mean_rmsd": [float(x) for x in arr.mean(axis=0)],
        "frac_le_tau": [float(x) for x in np.mean(arr <= tau, axis=0)],
    }


def _first_test_case(results: Any, test_case: str | None) -> tuple[str, Any]:
    cases = getattr(results, "test_cases", None)
    if not isinstance(cases, dict) or not cases:
        raise KeyError("eval results have no test_cases")
    if test_case is not None:
        if test_case not in cases:
            raise KeyError(f"no test case {test_case}; have {sorted(cases)}")
        return test_case, cases[test_case]
    if len(cases) != 1:
        raise KeyError(f"pass --test-case; have {sorted(cases)}")
    name = next(iter(cases))
    return name, cases[name]


def score_eval_results(
    results: Any,
    *,
    tau: float = TAU_A,
    test_case: str | None = None,
) -> dict[str, Any]:
    name, tc = _first_test_case(results, test_case)
    refs = [str(r) for r in tc.references]
    rmsd = np.asarray(tc.rmsd, dtype=np.float64)
    if rmsd.ndim != 2 or rmsd.shape[0] != len(tc.samples):
        raise ValueError(
            f"rmsd shape {rmsd.shape} does not match n_samples={len(tc.samples)}"
        )
    grouped: dict[tuple[int | None, int | None], list[np.ndarray]] = defaultdict(list)
    for i, sample in enumerate(tc.samples):
        step = getattr(sample, "step", None)
        cidx = getattr(sample, "confornet_idx", None)
        grouped[(step, cidx)].append(rmsd[i])
    by_step: list[dict[str, Any]] = []
    for (step, cidx) in sorted(grouped, key=lambda key: (key[0] is None, key[0], key[1])):
        block = np.stack(grouped[(step, cidx)], axis=0)
        row = _bin_stats(block, tau)
        row["step"] = step
        row["confornet_idx"] = cidx
        by_step.append(row)
    return {
        "test_case": name,
        "n": int(rmsd.shape[0]),
        "tau_a": float(tau),
        "references": refs,
        "pooled": _bin_stats(rmsd, tau),
        "by_step": by_step,
    }


def score_eval_pickle(
    path: Path,
    *,
    tau: float = TAU_A,
    test_case: str | None = None,
) -> dict[str, Any]:
    with Path(path).open("rb") as fh:
        results = pickle.load(fh)
    return score_eval_results(results, tau=tau, test_case=test_case)


def write_summary_json(summary: dict[str, Any], path: Path) -> None:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-pkl", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--test-case", default=None)
    parser.add_argument("--tau", type=float, default=TAU_A)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    summary = score_eval_pickle(
        args.eval_pkl, tau=float(args.tau), test_case=args.test_case
    )
    write_summary_json(summary, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
