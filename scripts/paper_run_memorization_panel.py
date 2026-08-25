#!/usr/bin/env python3
"""Run memorization-panel benchmarks and aggregate SuCOS-bin stratification."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from tps_cofolding._deprecation import warn_deprecated

warn_deprecated(
    "scripts/paper_run_memorization_panel.py",
    replacement="tps-cofolding eval / study replica-exchange",
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MEM_DIR = REPO_ROOT / "data/benchmarks/memorization"
DEFAULT_CAMPAIGN = REPO_ROOT / "data/campaigns/eval/mdd_tps_boltz_eval.yaml"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=REPO_ROOT / "outputs/paper/memorization")
    parser.add_argument("--campaign", type=Path, default=DEFAULT_CAMPAIGN)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--n-mc-steps", type=int, default=200)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--score-only",
        action="store_true",
        help="Rescore existing run dirs and rewrite stratification report",
    )
    parser.add_argument(
        "--only",
        "--cases",
        dest="only",
        default=None,
        help="Comma-separated manifest stems to run (e.g. mem_mdd_1a9u_low_sucos)",
    )
    args = parser.parse_args()

    manifests = [p for p in sorted(MEM_DIR.glob("*.yaml")) if p.name != "manifest.json"]
    if args.only:
        allowed = {s.strip() for s in args.only.split(",") if s.strip()}
        manifests = [p for p in manifests if p.stem in allowed]

    if args.score_only:
        from tps_cofolding.evaluation.suite.paper_rescore import rescore_run_dir

        for manifest in manifests:
            out = args.output_root / manifest.stem
            if not out.is_dir():
                print(f"skip rescore (no dir): {out}", file=sys.stderr)
                continue
            print(f"rescore memorization: {manifest.stem}")
            if not args.dry_run:
                try:
                    rescore_run_dir(manifest, out, repo_root=REPO_ROOT)
                except (FileNotFoundError, ValueError, KeyError) as exc:
                    print(f"ERROR rescore {manifest.stem}: {exc}", file=sys.stderr)
                    return 1
    else:
        for manifest in manifests:
            out = args.output_root / manifest.stem
            cmd = [
                "pixi",
                "run",
                "tps-cofolding",
                "suite",
                "baseline",
                "enhanced",
                "--manifest",
                str(manifest),
                "--yaml",
                str(args.campaign),
                "--output",
                str(out),
                "--n-mc-steps",
                str(args.n_mc_steps),
                "--device",
                args.device,
            ]
            print(" ".join(cmd))
            if not args.dry_run:
                code = subprocess.call(cmd, cwd=REPO_ROOT)
                if code != 0:
                    return code

    if args.dry_run:
        return 0

    from tps_cofolding.evaluation.suite import aggregate, stratify

    metrics = aggregate.collect_metrics_from_dir(args.output_root)
    report = {
        "n_cases": len(metrics),
        "sucos_bin_summary": stratify.aggregate_by_sucos_bin(metrics),
        "table": aggregate.summarize_table(metrics),
    }
    out_path = args.output_root / "memorization_stratification.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
