#!/usr/bin/env python3
"""Generate MD reference FES NPZ files for paper Figure 3 (landscape calibration).

Wraps ``scripts/estimate_mdd_fes.py`` for the MDD TPS panel plus ubiquitin
(gb99dms train split). Outputs land under ``outputs/mdd_fes/<target>/`` and
``outputs/gb99dms_fes/ubiquitin/`` as referenced by benchmark manifests.

Examples
--------
Generate panel + ubiquitin reference FES (requires MD trajectories on disk):

    pixi run python scripts/paper_generate_reference_fes.py

Dry-run (list targets only):

    pixi run python scripts/paper_generate_reference_fes.py --dry-run
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

MDD_PANEL_TARGETS = (
    "1a9u",
    "2nq6",
    "1dzm",
    "1sv3",
    "1br5",
    "1std",
    "4dgm",
    "1qy1",
    "3nwb",
    "4huo",
)

GB99DMS_TARGETS = ("ubiquitin",)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-mdd",
        type=Path,
        default=REPO_ROOT / "outputs/mdd_fes",
        help="Root for MDD reference FES outputs",
    )
    parser.add_argument(
        "--output-gb99",
        type=Path,
        default=REPO_ROOT / "outputs/gb99dms_fes",
        help="Root for gb99dms reference FES outputs",
    )
    parser.add_argument(
        "--methods",
        default="histogram,kde,gpr",
        help="Comma-separated FES methods passed to estimate_mdd_fes.py",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print targets and exit without running estimation",
    )
    parser.add_argument(
        "--skip-missing",
        action="store_true",
        help="Skip targets whose MD trajectories are unavailable",
    )
    return parser.parse_args()


def _run_estimate(target: str, output: Path, methods: str) -> int:
    script = REPO_ROOT / "scripts/estimate_mdd_fes.py"
    cmd = [
        sys.executable,
        str(script),
        "--target",
        target,
        "--output",
        str(output / target),
        "--methods",
        methods,
    ]
    print(f"[paper_generate_reference_fes] {' '.join(cmd)}")
    return subprocess.call(cmd, cwd=REPO_ROOT)


def main() -> int:
    args = _parse_args()
    jobs: list[tuple[str, Path]] = []
    for target in MDD_PANEL_TARGETS:
        jobs.append((target, args.output_mdd))
    for target in GB99DMS_TARGETS:
        jobs.append((target, args.output_gb99))

    if args.dry_run:
        for target, out_root in jobs:
            print(f"would estimate: {target} -> {out_root / target}")
        return 0

    failures = 0
    for target, out_root in jobs:
        code = _run_estimate(target, out_root, args.methods)
        if code != 0:
            failures += 1
            msg = f"FES estimation failed for {target} (exit {code})"
            if args.skip_missing:
                print(f"WARNING: {msg}; continuing", file=sys.stderr)
            else:
                print(f"ERROR: {msg}", file=sys.stderr)
                return code

    manifest_out = REPO_ROOT / "outputs/paper/reference_fes_manifest.json"
    manifest_out.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "{",
        '  "mdd_panel": [',
    ]
    for target in MDD_PANEL_TARGETS:
        path = args.output_mdd / target / "fes_ligand_rmsd_ligand_contacts.npz"
        lines.append(f'    "{path.as_posix()}",')
    lines.append("  ],")
    lines.append('  "gb99dms": [')
    for target in GB99DMS_TARGETS:
        path = args.output_gb99 / target / "fes_rg_rmsd.npz"
        lines.append(f'    "{path.as_posix()}",')
    lines.append("  ]")
    lines.append("}")
    manifest_out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote reference FES manifest: {manifest_out}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
