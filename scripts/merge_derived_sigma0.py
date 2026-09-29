#!/usr/bin/env python3
"""Merge short i.i.d. sigma-pilot runs into ``derived_sigma0.json``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from scripts.ablation_matrix import TARGETS
from scripts.derive_oneopes_sigma_from_checkpoints import (
    _load_latest_dump,
    sigma0_from_iid_dump,
)

DEFAULT_INTO = Path("data/campaigns/studies/ablation_5x11/derived_sigma0.json")


def merge_pilot_root(
    pilot_root: Path,
    *,
    into: Path,
    overwrite_production: bool = False,
    pad_frac: float = 0.08,
) -> dict[str, int]:
    """Merge pilot ``outputs/sigma_pilot/<target>/iid`` dumps into ``into``."""
    table: dict = {"targets": {}}
    if into.is_file():
        table = json.loads(into.read_text(encoding="utf-8"))
    targets_block = table.setdefault("targets", {})

    stats = {"merged": 0, "skipped": 0, "missing_dump": 0}
    for target in TARGETS:
        run_dir = pilot_root / target / "iid"
        if not run_dir.is_dir():
            continue
        if target in targets_block and not overwrite_production:
            prior = str((targets_block[target] or {}).get("run_dir", ""))
            if prior and "sigma_pilot" not in prior:
                stats["skipped"] += 1
                continue
        try:
            dump = _load_latest_dump(run_dir)
        except FileNotFoundError:
            stats["missing_dump"] += 1
            print(f"skip {target}: no all_replicas_cv_dump.json under {run_dir}", file=sys.stderr)
            continue
        rec = sigma0_from_iid_dump(dump, pad_frac=float(pad_frac))
        rec["target"] = target
        rec["run_dir"] = str(run_dir)
        rec["pilot"] = True
        targets_block[target] = rec
        stats["merged"] += 1
        print(
            f"merged {target}: n_samples={rec['n_samples']} "
            f"sigma0={[round(s, 5) for s in rec['sigma0']]}"
        )

    into.parent.mkdir(parents=True, exist_ok=True)
    into.write_text(json.dumps(table, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {into} ({len(targets_block)} targets total)")
    return stats


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pilot-root",
        type=Path,
        default=Path("outputs/sigma_pilot"),
    )
    parser.add_argument("--into", type=Path, default=DEFAULT_INTO)
    parser.add_argument(
        "--overwrite-production",
        action="store_true",
        help="Replace cluster i.i.d. records with pilot measurements.",
    )
    parser.add_argument("--pad-frac", type=float, default=0.08)
    args = parser.parse_args()
    merge_pilot_root(
        args.pilot_root,
        into=args.into,
        overwrite_production=bool(args.overwrite_production),
        pad_frac=float(args.pad_frac),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
