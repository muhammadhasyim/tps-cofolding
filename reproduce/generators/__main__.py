"""Regenerate all 75 run definitions of the paper into one folder, in dependency order.

    python -m reproduce.generators --out <folder>

``<folder>`` gets the layout of ``reproduce/campaigns`` (``matrix/``, ``p38_two_site/``, ``eftu_inputs/``,
``runs_n_poses/``, ``activation/``); every group after the first is cloned from the files written before it into
the same folder. ``--tables`` and ``--templates`` point at other inputs than the released ones.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from reproduce.generators import activation, common, cryptic_swing, eftu_inputs, matrix, p38_two_site, runs_n_poses, tilt


def run(out: Path, *, tables: Path = common.TABLES, templates: Path = common.TEMPLATES) -> list[Path]:
    out = Path(out)
    written = matrix.run(out, tables=tables, templates=templates)
    written += tilt.run(out, tables=tables, templates=templates)
    written += cryptic_swing.run(out)
    written += p38_two_site.run(out)
    written += eftu_inputs.run(out, tables=tables)
    written += runs_n_poses.run(out, tables=tables, templates=templates)
    written += activation.run(out)
    return written


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True, help="campaign root to write")
    ap.add_argument("--tables", type=Path, default=common.TABLES, help="folder with derived_sigma0.json and ladder_plan.json")
    ap.add_argument("--templates", type=Path, default=common.TEMPLATES, help="folder with the survey campaigns")
    args = ap.parse_args(argv)
    written = run(args.out, tables=args.tables, templates=args.templates)
    print(f"wrote {len(written)} files under {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
