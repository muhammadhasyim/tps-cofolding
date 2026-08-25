#!/usr/bin/env python3
"""Run Figure 6 transfer pilots (concrete chignolin multistate + deferred placeholders)."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from tps_cofolding._deprecation import warn_deprecated

warn_deprecated(
    "scripts/paper_run_transfer_pilots.py",
    replacement="tps-cofolding study replica-exchange",
)

REPO_ROOT = Path(__file__).resolve().parents[1]
PILOT_DIR = REPO_ROOT / "data/benchmarks/pilot"
DEFAULT_CAMPAIGN = REPO_ROOT / "data/campaigns/eval/mdd_tps_boltz_eval.yaml"
TORCHMD_CAMPAIGN = REPO_ROOT / "data/campaigns/eval/torchmd_tps_boltz_eval.yaml"
# Suite TPS still skipped by default until natives exist; OneOPES score-tempering
# campaigns are separate (see data/benchmarks/README.md).
DEFERRED_STEMS = frozenset({"kinase_dfg_in_out", "cryptic_apo_holo"})


def _campaign_for(manifest: Path) -> Path:
    if manifest.stem == "chignolin_multistate":
        return TORCHMD_CAMPAIGN
    return DEFAULT_CAMPAIGN


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=REPO_ROOT / "outputs/paper/pilot")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--n-mc-steps", type=int, default=200)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--score-only",
        action="store_true",
        help="Rescore existing enhanced run dirs",
    )
    parser.add_argument(
        "--only",
        "--cases",
        dest="only",
        default=None,
        help="Comma-separated manifest stems (default: runnable pilots only)",
    )
    parser.add_argument(
        "--include-deferred",
        action="store_true",
        help="Also attempt placeholder kinase/cryptic manifests (expected to fail prep)",
    )
    args = parser.parse_args()

    manifests = [p for p in sorted(PILOT_DIR.glob("*.yaml")) if p.name != "manifest.json"]
    if args.only:
        allowed = {s.strip() for s in args.only.split(",") if s.strip()}
        manifests = [p for p in manifests if p.stem in allowed]
    elif not args.include_deferred:
        manifests = [p for p in manifests if p.stem not in DEFERRED_STEMS]

    if args.score_only:
        from tps_cofolding.evaluation.suite.paper_rescore import rescore_run_dir

        for manifest in manifests:
            out = args.output_root / manifest.stem
            if not out.is_dir():
                print(f"skip rescore (no dir): {out}", file=sys.stderr)
                continue
            print(f"rescore pilot: {manifest.stem}")
            if not args.dry_run:
                try:
                    rescore_run_dir(manifest, out, repo_root=REPO_ROOT)
                except (FileNotFoundError, ValueError, KeyError) as exc:
                    print(f"ERROR rescore {manifest.stem}: {exc}", file=sys.stderr)
                    return 1
        return 0

    for manifest in manifests:
        if manifest.stem in DEFERRED_STEMS and not args.include_deferred:
            print(f"skip deferred placeholder: {manifest.stem}")
            continue
        campaign = _campaign_for(manifest)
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
            str(campaign),
            "--output",
            str(out),
            "--n-mc-steps",
            str(args.n_mc_steps),
            "--device",
            args.device,
        ]
        if manifest.stem == "chignolin_multistate":
            cmd.extend(["--target", "chignolin", "--cv-x", "rg", "--cv-y", "rmsd"])
        print(" ".join(cmd))
        if not args.dry_run:
            code = subprocess.call(cmd, cwd=REPO_ROOT)
            if code != 0:
                return code

    if not args.dry_run:
        report = {
            "n_pilots": len(manifests),
            "deferred_placeholders": sorted(DEFERRED_STEMS),
            "manifests": [p.stem for p in manifests],
        }
        args.output_root.mkdir(parents=True, exist_ok=True)
        out_path = args.output_root / "pilot_run_summary.json"
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
