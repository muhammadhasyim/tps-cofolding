#!/usr/bin/env python3
"""Score every MSA-sweep arm onto the TM_0287v2 4Q4A/6QV1 plane."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_SCRIPTS = Path(__file__).resolve().parent
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

from plot_tm0287v2_official_fes import (  # noqa: E402
    FES_GRID_MAX,
    TAU_A,
    estimate_rmsd_plane_fes,
    plot_fes,
    rmsd_from_eval_pickle,
    score_cloud,
)
from sweep_tm0287v2_msa import ARMS, MSA_DEPTHS  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sweep-root", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--tau", type=float, default=TAU_A)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for arm in ARMS:
        for depth in MSA_DEPTHS:
            label = f"{arm}_msa{depth}"
            pkl = Path(args.sweep_root) / label / "eval.pkl"
            if not pkl.is_file():
                logger_skip = {"label": label, "status": "missing_eval"}
                rows.append(logger_skip)
                continue
            rmsd = rmsd_from_eval_pickle(pkl)
            summary = score_cloud(rmsd, label=label, tau=float(args.tau))
            fes = estimate_rmsd_plane_fes(rmsd, grid_max=FES_GRID_MAX)
            plot_fes(
                fes,
                rmsd,
                path=out / f"{label}_fes.png",
                title=f"TM_0287v2 {label} (n={rmsd.shape[0]})",
                tau=float(args.tau),
            )
            rows.append(summary)
    (out / "msa_sweep_summary.json").write_text(
        json.dumps(rows, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(rows, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
