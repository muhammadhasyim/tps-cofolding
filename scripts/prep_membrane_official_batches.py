#!/usr/bin/env python3
"""Stage all 15 membrane test cases and featurize ColabFold batches.

Does not delete an existing TM_0287v2.pt. Uses the ColabFold species-cap
so OF3 can redraw 1024 MSA rows. One protein at a time.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
from pathlib import Path

from scripts.membrane_targets import (
    load_membrane_rows,
    membrane_test_cases,
    official_query_json,
    other_membrane_test_cases,
    repo_root,
)
from scripts.pf0708_transfer_ladder import merge_ladder_references, write_ladder_assets
from scripts.prep_tm0287v2_official_batches import (
    COLABFOLD_MAX_SEQ_PER_SPECIES,
    MIN_COLABFOLD_ROWS,
    count_colabfold_npz_rows,
    ensure_usalign,
    featurize_batches,
    verify_batch,
)

logger = logging.getLogger(__name__)
DEFAULT_ASSETS = Path("/scratch/mh7373/confornet_assets")


def stage_all_membrane_assets(root: Path, assets_dir: Path) -> Path:
    src_assets = root / "third_party" / "confornets" / "assets"
    src_mem = src_assets / "membrane"
    dest_mem = assets_dir / "membrane"
    dest_tc_root = dest_mem / "test_cases"
    dest_tc_root.mkdir(parents=True, exist_ok=True)
    dest_mem.joinpath("batch").mkdir(parents=True, exist_ok=True)
    for tid, _i, _j in load_membrane_rows(root):
        src = src_mem / "test_cases" / tid
        dest = dest_tc_root / tid
        if not src.is_dir():
            raise FileNotFoundError(src)
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(src, dest)
    dest_mem.joinpath("references.csv").write_text(
        src_mem.joinpath("references.csv").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    ladder_csv = src_mem / "transfer_ladder.csv"
    if ladder_csv.is_file():
        write_ladder_assets(src_mem, dest_mem)
        merge_ladder_references(dest_mem / "references.csv", dest_mem / "transfer_ladder.csv")
    shutil.copy2(src_assets / "config.yaml", assets_dir / "config.yaml")
    return dest_mem


def official_colabfold_query_msa(root: Path, test_case: str) -> Path:
    path = root / "cache" / "of3p_msa" / "confornets" / test_case / "query_msa.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"missing ColabFold query_msa.json for {test_case}: {path}. "
            "Run scripts/fetch_membrane_colabfold_msa.py --test-case "
            f"{test_case}"
        )
    return path.resolve()


def colabfold_row_count(query_msa: Path, test_case: str) -> int:
    payload = json.loads(query_msa.read_text(encoding="utf-8"))
    n_raw = 0
    for chain in (payload.get("queries") or {}).get(test_case, {}).get("chains") or []:
        raw = chain.get("main_msa_file_paths") or []
        if isinstance(raw, str):
            raw = [raw]
        for item in raw:
            path = Path(item)
            if path.suffix == ".npz" and path.is_file():
                n_raw = max(n_raw, count_colabfold_npz_rows(path))
    return n_raw


def featurize_one(
    root: Path,
    assets_dir: Path,
    test_case: str,
    *,
    min_msa_rows: int,
    skip_existing: bool,
    skip_verify: bool,
    strict_min_rows: bool = False,
) -> Path:
    dest_mem = assets_dir / "membrane"
    out = dest_mem / "batch" / f"{test_case}.pt"
    if skip_existing and out.is_file():
        logger.info("skip existing %s", out)
        return out
    if not official_query_json(test_case, root).is_file():
        raise FileNotFoundError(official_query_json(test_case, root))
    query_msa = official_colabfold_query_msa(root, test_case)
    n_raw = colabfold_row_count(query_msa, test_case)
    verify_min = int(min_msa_rows)
    if n_raw < int(min_msa_rows):
        msg = (
            f"{query_msa} ColabFold npz has {n_raw} rows; paper redraw wants "
            f">= {min_msa_rows}. Featurizing the real ColabFold MSA."
        )
        if strict_min_rows:
            raise SystemExit(msg)
        logger.warning(msg)
        verify_min = 1
    staged = dest_mem / f"query_msa_{test_case}.json"
    shutil.copy2(query_msa, staged)
    confornets_root = root / "third_party" / "confornets"
    batch_path = featurize_batches(
        staged,
        dest_mem / "batch",
        confornets_root,
        max_seq_per_species=COLABFOLD_MAX_SEQ_PER_SPECIES,
    )
    expected = dest_mem / "batch" / f"{test_case}.pt"
    if batch_path.resolve() != expected.resolve():
        raise RuntimeError(f"expected {expected}, wrote {batch_path}")
    logger.info("wrote %s n_raw_msa=%d", batch_path, n_raw)
    if not skip_verify:
        verify_batch(
            batch_path,
            confornets_root,
            min_msa_rows=verify_min,
        )
    return batch_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=None)
    p.add_argument("--assets-dir", type=Path, default=DEFAULT_ASSETS)
    p.add_argument("--test-case", action="append", dest="test_cases")
    p.add_argument("--all-others", action="store_true")
    p.add_argument("--all", action="store_true")
    p.add_argument("--min-msa-rows", type=int, default=MIN_COLABFOLD_ROWS)
    p.add_argument(
        "--strict-min-rows",
        action="store_true",
        help="Abort if a ColabFold MSA is shallower than --min-msa-rows.",
    )
    p.add_argument("--skip-existing", action="store_true")
    p.add_argument("--skip-featurize", action="store_true")
    p.add_argument("--skip-verify", action="store_true")
    return p.parse_args(argv)


def selected_cases(args: argparse.Namespace, root: Path) -> list[str]:
    if args.all:
        return list(membrane_test_cases(root))
    if args.all_others:
        return list(other_membrane_test_cases(root))
    if args.test_cases:
        return list(args.test_cases)
    raise SystemExit("pass --test-case NAME, --all-others, or --all")


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args(argv)
    root = (args.root or repo_root()).resolve()
    assets_dir = args.assets_dir.resolve()
    stage_all_membrane_assets(root, assets_dir)
    ensure_usalign(root)
    if args.skip_featurize:
        return 0
    for tid in selected_cases(args, root):
        featurize_one(
            root,
            assets_dir,
            tid,
            min_msa_rows=int(args.min_msa_rows),
            skip_existing=bool(args.skip_existing),
            skip_verify=bool(args.skip_verify),
            strict_min_rows=bool(args.strict_min_rows),
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
