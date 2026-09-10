#!/usr/bin/env python3
"""Stage PF0708 transfer-ladder assets and optionally build ColabFold batches.

Does not modify the official 15-row ``references.csv`` in git. Scratch assets
get the three homologs appended so evaluate.py can find templated IF/OF refs.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from scripts.fetch_membrane_colabfold_msa import fetch_one
from scripts.membrane_targets import repo_root
from scripts.pf0708_transfer_ladder import LADDER, stage_ladder_into_assets
from scripts.prep_membrane_official_batches import featurize_one
from scripts.prep_tm0287v2_official_batches import (
    DEFAULT_ASSETS,
    MIN_COLABFOLD_ROWS,
    ensure_usalign,
)

logger = logging.getLogger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=None)
    p.add_argument("--assets-dir", type=Path, default=DEFAULT_ASSETS)
    p.add_argument("--min-msa-rows", type=int, default=MIN_COLABFOLD_ROWS)
    p.add_argument("--skip-msa", action="store_true")
    p.add_argument("--skip-featurize", action="store_true")
    p.add_argument("--skip-existing", action="store_true")
    p.add_argument("--skip-verify", action="store_true")
    p.add_argument("--force-msa", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args(argv)
    root = (args.root or repo_root()).resolve()
    assets_dir = args.assets_dir.resolve()
    refs = stage_ladder_into_assets(root, assets_dir)
    ensure_usalign(root)
    logger.info("merged references %s", refs)
    names = [row.test_case for row in LADDER]
    if not args.skip_msa:
        for tid in names:
            fetch_one(
                root,
                tid,
                min_rows=int(args.min_msa_rows),
                force=bool(args.force_msa),
                skip_preflight=False,
                settings_yaml=None,
                write_query_only=False,
                strict_min_rows=False,
            )
    if args.skip_featurize:
        return 0
    for tid in names:
        featurize_one(
            root,
            assets_dir,
            tid,
            min_msa_rows=int(args.min_msa_rows),
            skip_existing=bool(args.skip_existing),
            skip_verify=bool(args.skip_verify),
            strict_min_rows=False,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
