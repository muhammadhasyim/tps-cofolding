#!/usr/bin/env python3
"""Generate MD reference FES NPZ files for paper Figure 3 (landscape calibration).

Wraps ``estimate_mdd_fes.py`` for the MDD TPS panel, ``estimate_gb99dms_fes.py``
for ubiquitin, and optional trypsin/hero targets. Outputs land under
``outputs/mdd_fes/<target>/``, ``outputs/gb99dms_fes/ubiquitin/``, etc.

Examples
--------
Generate panel + ubiquitin reference FES (requires MD trajectories on disk):

    pixi run python scripts/paper_generate_reference_fes.py

Dry-run (list targets only):

    pixi run python scripts/paper_generate_reference_fes.py --dry-run
"""

from __future__ import annotations

import argparse
import json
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
TRYPSIN_TARGETS = ("benzamidine",)
TORCHMD_PANEL_TARGETS = ("chignolin",)
HERO_TARGETS = ("mek1_fzc_7xlp",)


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
        "--output-trypsin",
        type=Path,
        default=REPO_ROOT / "outputs/trypsin_fes",
        help="Root for trypsin reference FES outputs",
    )
    parser.add_argument(
        "--methods",
        default="histogram,kde,gpr",
        help="Comma-separated FES methods passed to estimate scripts",
    )
    parser.add_argument(
        "--cv-reference",
        default="boltz_x1",
        help="CV reference mode for MDD FES (boltz_x1 or mdtraj)",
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
    parser.add_argument(
        "--include-trypsin",
        action="store_true",
        help="Also estimate trypsin/benzamidine reference FES",
    )
    parser.add_argument(
        "--include-torchmd",
        action="store_true",
        help="Also estimate TorchMD chignolin rg/rmsd reference FES (F6 pilot)",
    )
    parser.add_argument(
        "--include-hero",
        action="store_true",
        help="Also estimate hero MEK1/FZC reference FES when MD trajectories exist",
    )
    return parser.parse_args()


def _run_mdd_estimate(target: str, output: Path, methods: str, cv_reference: str) -> int:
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
        "--cv-reference",
        cv_reference,
    ]
    print(f"[paper_generate_reference_fes] {' '.join(cmd)}")
    return subprocess.call(cmd, cwd=REPO_ROOT)


def _run_gb99dms_estimate(target: str, output: Path, methods: str) -> int:
    script = REPO_ROOT / "scripts/estimate_gb99dms_fes.py"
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


def _run_trypsin_estimate(target: str, output: Path, methods: str) -> int:
    script = REPO_ROOT / "scripts/estimate_trypsin_fes.py"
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
    print(f"[paper_generate_reference_fes] trypsin {' '.join(cmd)}")
    return subprocess.call(cmd, cwd=REPO_ROOT)


def _run_torchmd_estimate(target: str, output: Path, methods: str) -> int:
    script = REPO_ROOT / "scripts/estimate_torchmd_fes.py"
    cmd = [
        sys.executable,
        str(script),
        "--target",
        target,
        "--output",
        str(output / target),
        "--methods",
        methods,
        "--cv-x",
        "rg",
        "--cv-y",
        "rmsd",
    ]
    print(f"[paper_generate_reference_fes] torchmd {' '.join(cmd)}")
    return subprocess.call(cmd, cwd=REPO_ROOT)


def _run_hero_estimate(target: str, output: Path, methods: str, cv_reference: str) -> int:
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
        "--cv-reference",
        cv_reference,
    ]
    print(f"[paper_generate_reference_fes] hero {' '.join(cmd)}")
    return subprocess.call(cmd, cwd=REPO_ROOT)


def main() -> int:
    args = _parse_args()
    jobs: list[tuple[str, str, Path]] = []
    for target in MDD_PANEL_TARGETS:
        jobs.append(("mdd", target, args.output_mdd))
    for target in GB99DMS_TARGETS:
        jobs.append(("gb99dms", target, args.output_gb99))
    if args.include_trypsin:
        for target in TRYPSIN_TARGETS:
            jobs.append(("trypsin", target, args.output_trypsin))
    if args.include_torchmd:
        for target in TORCHMD_PANEL_TARGETS:
            jobs.append(("torchmd", target, REPO_ROOT / "outputs/torchmd_fes"))
    if args.include_hero:
        for target in HERO_TARGETS:
            jobs.append(("hero", target, REPO_ROOT / "outputs/hero_fes"))

    if args.dry_run:
        for kind, target, out_root in jobs:
            print(f"would estimate ({kind}): {target} -> {out_root / target}")
        return 0

    failures = 0
    manifest_entries: dict[str, list[str]] = {
        "mdd_panel": [],
        "gb99dms": [],
        "trypsin": [],
        "torchmd": [],
        "hero": [],
    }
    for kind, target, out_root in jobs:
        if kind == "mdd":
            code = _run_mdd_estimate(target, out_root, args.methods, args.cv_reference)
            npz = out_root / target / "fes_ligand_rmsd_ligand_contacts.npz"
            manifest_entries["mdd_panel"].append(str(npz.relative_to(REPO_ROOT)))
        elif kind == "gb99dms":
            code = _run_gb99dms_estimate(target, out_root, args.methods)
            npz = out_root / target / "fes_rg_rmsd.npz"
            manifest_entries["gb99dms"].append(str(npz.relative_to(REPO_ROOT)))
        elif kind == "trypsin":
            code = _run_trypsin_estimate(target, out_root, args.methods)
            npz = out_root / target / "fes_ligand_rmsd_ligand_contacts.npz"
            manifest_entries["trypsin"].append(str(npz.relative_to(REPO_ROOT)))
        elif kind == "torchmd":
            code = _run_torchmd_estimate(target, out_root, args.methods)
            npz = out_root / target / "fes_rg_rmsd.npz"
            manifest_entries["torchmd"].append(str(npz.relative_to(REPO_ROOT)))
        else:
            code = _run_hero_estimate(target, out_root, args.methods, args.cv_reference)
            npz = out_root / target / "fes_ligand_rmsd_ligand_contacts.npz"
            manifest_entries["hero"].append(str(npz.relative_to(REPO_ROOT)))

        if code != 0:
            failures += 1
            msg = f"FES estimation failed for {kind}/{target} (exit {code})"
            if args.skip_missing:
                print(f"WARNING: {msg}; continuing", file=sys.stderr)
            else:
                print(f"ERROR: {msg}", file=sys.stderr)
                return code

    manifest_out = REPO_ROOT / "outputs/paper/reference_fes_manifest.json"
    manifest_out.parent.mkdir(parents=True, exist_ok=True)
    manifest_out.write_text(json.dumps(manifest_entries, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote reference FES manifest: {manifest_out}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
