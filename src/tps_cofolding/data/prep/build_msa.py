#!/usr/bin/env python3
"""Build MSA caches for any pool (source-agnostic)."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from tps_cofolding.data.prep.msa_backends import run_msa_step
from tps_cofolding.data.prep.pool_spec import PRESET_NAMES, resolve_pool_spec
from tps_cofolding.data.prep.prep_common import load_manifest_records

logger = logging.getLogger(__name__)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Attach MSA paths to Boltz YAMLs for any pool.",
    )
    p.add_argument(
        "--source",
        choices=PRESET_NAMES,
        default=None,
        help="Built-in preset (ignored if --pool is set).",
    )
    p.add_argument(
        "--pool",
        type=Path,
        default=None,
        help="Custom pool directory with pool.yaml.",
    )
    p.add_argument("--manifest", type=Path, default=None)
    p.add_argument("--yaml-dir", type=Path, default=None)
    p.add_argument("--msa-cache-root", type=Path, default=None)
    p.add_argument("--data-root", type=Path, default=None)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--only", nargs="*", default=None)
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s  %(message)s",
        stream=sys.stdout,
    )
    args = _parse_args(argv)

    overrides: dict = {}
    if args.manifest is not None:
        overrides["manifest_path"] = args.manifest
    if args.yaml_dir is not None:
        overrides["yaml_dir"] = args.yaml_dir
    if args.msa_cache_root is not None:
        overrides["msa_cache_root"] = args.msa_cache_root
    if args.data_root is not None:
        overrides["data_root"] = args.data_root

    if args.pool is not None:
        spec = resolve_pool_spec(pool_dir=args.pool, overrides=overrides or None)
    elif args.source is not None:
        spec = resolve_pool_spec(preset=args.source, overrides=overrides or None)
    else:
        logger.error("One of --source or --pool is required.")
        return 1

    if not spec.manifest_path.is_file():
        logger.error("manifest not found: %s", spec.manifest_path)
        return 1

    records = load_manifest_records(
        spec.manifest_path,
        only=set(args.only) if args.only else None,
        limit=args.limit,
    )
    patched, not_found = run_msa_step(spec, records, dry_run=args.dry_run)
    logger.info("MSA attach: patched=%d yaml_not_found=%d", patched, not_found)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
