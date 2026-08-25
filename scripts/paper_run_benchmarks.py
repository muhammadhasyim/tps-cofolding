#!/usr/bin/env python3
"""Batch driver for paper baselines, ablations, and scoring (Figures 2–6).

Orchestrates B0/B1/B2/enhanced TPS runs across benchmark manifests and writes
a cross-baseline aggregate report. GPU runs are optional; use ``--dry-run`` to
emit the command plan only.

Examples
--------
Dry-run command plan for MDD panel:

    pixi run python scripts/paper_run_benchmarks.py --dry-run

Score existing outputs only:

    pixi run python scripts/paper_run_benchmarks.py --score-only

Rescore enhanced runs with OPES kernel FES + reference landscapes:

    pixi run python scripts/paper_run_benchmarks.py --score-only --rescore-enhanced
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from tps_cofolding._deprecation import warn_deprecated

warn_deprecated(
    "scripts/paper_run_benchmarks.py",
    replacement="tps-cofolding eval / study replica-exchange",
)

REPO_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_EVAL_YAML = REPO_ROOT / "data/campaigns/eval/mdd_tps_boltz_eval.yaml"
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "outputs/paper/benchmarks"

PANEL_MANIFESTS = sorted(
    (REPO_ROOT / "data/benchmarks/mdd/tps_panel").glob("*.yaml")
)
PANEL_MANIFESTS = [p for p in PANEL_MANIFESTS if p.name != "manifest.json"]

ABLATION_MANIFESTS = sorted((REPO_ROOT / "data/benchmarks/ablations").glob("*.yaml"))
MEMORIZATION_MANIFESTS = sorted((REPO_ROOT / "data/benchmarks/memorization").glob("*.yaml"))
PILOT_MANIFESTS = sorted((REPO_ROOT / "data/benchmarks/pilot").glob("*.yaml"))
HERO_MANIFESTS = sorted((REPO_ROOT / "data/benchmarks/hero").glob("*.yaml"))


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-yaml", type=Path, default=DEFAULT_EVAL_YAML)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--n-samples-iid", type=int, default=50)
    parser.add_argument("--n-mc-steps", type=int, default=200)
    parser.add_argument(
        "--modes",
        default="iid,plain-tps,enhanced",
        help="Comma-separated: iid, plain-tps, enhanced",
    )
    parser.add_argument(
        "--manifest-set",
        choices=("panel", "ablations", "memorization", "pilot", "hero", "all"),
        default="panel",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--score-only",
        action="store_true",
        help="Skip sampling; aggregate + plot coverage from existing metrics.json",
    )
    parser.add_argument(
        "--rescore-enhanced",
        action="store_true",
        help="Recompute metrics.json for enhanced run dirs (OPES FES + landscape)",
    )
    parser.add_argument(
        "--only",
        "--cases",
        dest="only",
        default=None,
        help="Comma-separated manifest stems to run (e.g. 1a9u,1br5)",
    )
    return parser.parse_args()


def _manifests_for_set(name: str) -> list[Path]:
    if name == "panel":
        return PANEL_MANIFESTS
    if name == "ablations":
        return ABLATION_MANIFESTS
    if name == "memorization":
        return MEMORIZATION_MANIFESTS
    if name == "pilot":
        return PILOT_MANIFESTS
    if name == "hero":
        return HERO_MANIFESTS
    return (
        PANEL_MANIFESTS
        + ABLATION_MANIFESTS
        + MEMORIZATION_MANIFESTS
        + PILOT_MANIFESTS
        + HERO_MANIFESTS
    )


def _cli_base() -> list[str]:
    return ["pixi", "run", "tps-cofolding"]


def _run_cmd(cmd: list[str], *, dry_run: bool) -> int:
    print(" ".join(cmd))
    if dry_run:
        return 0
    return subprocess.call(cmd, cwd=REPO_ROOT)


def _filter_manifests(manifests: list[Path], only: str | None) -> list[Path]:
    if not only:
        return manifests
    allowed = {s.strip() for s in only.split(",") if s.strip()}
    filtered = [p for p in manifests if p.stem in allowed]
    missing = sorted(allowed - {p.stem for p in filtered})
    if missing:
        print(f"warning: --only case(s) not in manifest set: {missing}", file=sys.stderr)
    return filtered


def _rescore_enhanced_runs(
    manifests: list[Path],
    output_root: Path,
    *,
    dry_run: bool,
) -> int:
    from tps_cofolding.evaluation.suite.paper_rescore import rescore_run_dir

    for manifest in manifests:
        run_dir = output_root / "enhanced" / manifest.stem
        if not run_dir.is_dir():
            print(f"skip rescore (no dir): {run_dir}", file=sys.stderr)
            continue
        print(f"rescore enhanced: {manifest.stem} -> {run_dir}")
        if dry_run:
            continue
        try:
            rescore_run_dir(manifest, run_dir, repo_root=REPO_ROOT)
        except (FileNotFoundError, ValueError, KeyError) as exc:
            print(f"ERROR rescore {manifest.stem}: {exc}", file=sys.stderr)
            return 1
    return 0


def main() -> int:
    args = _parse_args()
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    manifests = _filter_manifests(_manifests_for_set(args.manifest_set), args.only)

    if args.score_only and args.rescore_enhanced:
        code = _rescore_enhanced_runs(manifests, args.output_root, dry_run=args.dry_run)
        if code != 0:
            return code

    if not args.score_only:
        for manifest in manifests:
            case_id = manifest.stem
            for mode in modes:
                out = args.output_root / mode / case_id
                if mode == "iid":
                    cmd = _cli_base() + [
                        "suite",
                        "baseline",
                        "iid",
                        "--manifest",
                        str(manifest),
                        "--yaml",
                        str(args.eval_yaml),
                        "--output",
                        str(out),
                        "--n-samples",
                        str(args.n_samples_iid),
                        "--device",
                        args.device,
                        "--score",
                    ]
                elif mode == "plain-tps":
                    cmd = _cli_base() + [
                        "suite",
                        "baseline",
                        "plain-tps",
                        "--manifest",
                        str(manifest),
                        "--yaml",
                        str(args.eval_yaml),
                        "--output",
                        str(out),
                        "--n-mc-steps",
                        str(args.n_mc_steps),
                        "--device",
                        args.device,
                        "--score",
                    ]
                elif mode == "enhanced":
                    cmd = _cli_base() + [
                        "suite",
                        "baseline",
                        "enhanced",
                        "--manifest",
                        str(manifest),
                        "--yaml",
                        str(args.eval_yaml),
                        "--output",
                        str(out),
                        "--n-mc-steps",
                        str(args.n_mc_steps),
                        "--device",
                        args.device,
                    ]
                else:
                    print(f"unknown mode {mode!r}; skipping", file=sys.stderr)
                    continue
                code = _run_cmd(cmd, dry_run=args.dry_run)
                if code != 0 and not args.dry_run:
                    return code

    report_dir = args.output_root / "aggregate"
    report_dir.mkdir(parents=True, exist_ok=True)
    plot_cmd = _cli_base() + [
        "suite",
        "plot-coverage",
        "--results-dir",
        str(args.output_root),
        "--output",
        str(report_dir / "coverage_curves.json"),
        "--figure",
        str(report_dir / "coverage_curves.png"),
        "--baseline-report",
        str(report_dir / "baseline_comparison.json"),
    ]
    code = _run_cmd(plot_cmd, dry_run=args.dry_run)
    if code != 0 and not args.dry_run:
        return code

    plan = {
        "manifest_set": args.manifest_set,
        "n_manifests": len(manifests),
        "modes": modes,
        "output_root": str(args.output_root),
        "manifests": [str(p) for p in manifests],
    }
    plan_path = report_dir / "run_plan.json"
    plan_path.write_text(json.dumps(plan, indent=2), encoding="utf-8")
    print(f"Wrote run plan: {plan_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
