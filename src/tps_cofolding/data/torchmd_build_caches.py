"""Build TorchMD MSA caches and Boltz prep bundles for bridge-matching."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

_REPO_ROOT = __import__("tps_cofolding.paths", fromlist=["repo_root"]).repo_root()
_DEFAULT_MANIFEST = _REPO_ROOT / "data" / "boltz_yamls" / "torchmd" / "manifest.json"
_DEFAULT_YAML_DIR = _REPO_ROOT / "data" / "boltz_yamls" / "torchmd"
_DEFAULT_PREP_ROOT = _REPO_ROOT / "outputs" / "bm_pretrain" / "torchmd_shared_boltz_prep"
_DEFAULT_MSA_CACHE = _REPO_ROOT / "cache" / "msa" / "torchmd"


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    import os

    default_boltz_cache = Path(os.environ.get("BOLTZ_CACHE", str(Path.home() / ".boltz")))
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, default=_DEFAULT_MANIFEST)
    p.add_argument("--yaml-dir", type=Path, default=_DEFAULT_YAML_DIR)
    p.add_argument("--prep-root", type=Path, default=_DEFAULT_PREP_ROOT)
    p.add_argument("--msa-cache-root", type=Path, default=_DEFAULT_MSA_CACHE)
    p.add_argument("--boltz-cache", type=Path, default=default_boltz_cache)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--only", nargs="*", default=None)
    p.add_argument("--skip-msa", action="store_true")
    p.add_argument("--skip-prep", action="store_true")
    p.add_argument("--force-rebuild-prep", action="store_true")
    p.add_argument("--no-skip-existing-msa", dest="skip_existing_msa", action="store_false")
    p.set_defaults(skip_existing_msa=True)
    return p.parse_args(argv)


def _load_records(
    manifest: Path,
    only: set[str] | None,
    limit: int | None,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = json.loads(manifest.read_text(encoding="utf-8"))
    if only:
        records = [r for r in records if str(r["name"]) in only]
    if limit is not None:
        records = records[: max(0, int(limit))]
    return records


def _do_msa_step(records: list[dict[str, Any]], args: argparse.Namespace) -> None:
    from tps_cofolding.data.torchmd_msa import TorchmdMsaCache

    cache = TorchmdMsaCache(
        manifest_path=args.manifest,
        yaml_dir=args.yaml_dir,
        cache_root=args.msa_cache_root,
    )
    cache.build_shard(
        shard_id=0,
        n_shards=1,
        threads=int(args.threads),
        skip_existing=bool(args.skip_existing_msa),
        limit=args.limit,
    )
    patched = 0
    for rec in records:
        name = str(rec["name"])
        if cache.patch_yaml(name, name):
            patched += 1
    log.info("MSA step: patched %d YAML(s)", patched)


def _do_prep_step(records: list[dict[str, Any]], args: argparse.Namespace) -> dict[str, bool]:
    from tps_cofolding.backends.boltz.boltz_prep_validation import boltz_prep_cache_ready
    from tps_cofolding.backends.boltz.inference import run_boltz_prep_for_yaml
    from tps_cofolding.config.boltz_all_atom import configure_boltz_all_atom_env

    configure_boltz_all_atom_env({"system": {"boltz_all_atom": True}})
    args.prep_root.mkdir(parents=True, exist_ok=True)
    success: dict[str, bool] = {}
    for rec in records:
        name = str(rec["name"])
        yaml_path = args.yaml_dir / f"{name}.yaml"
        boltz_run_dir = args.prep_root / f"boltz_prep_{name}"
        if (
            not args.force_rebuild_prep
            and boltz_prep_cache_ready(boltz_run_dir, boltz_all_atom=True)
        ):
            log.info("Prep skip (ready): %s", name)
            success[name] = True
            continue
        if not yaml_path.is_file():
            log.error("YAML missing for prep: %s", yaml_path)
            success[name] = False
            continue
        try:
            run_boltz_prep_for_yaml(
                yaml_path,
                cache=args.boltz_cache,
                boltz_prep_dir=args.prep_root,
                force=bool(args.force_rebuild_prep),
            )
            success[name] = True
            log.info("Prep OK: %s", name)
        except Exception as exc:
            log.warning("Boltz prep failed for %s: %s", name, exc)
            success[name] = False
    return success


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s  %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        stream=sys.stdout,
    )
    args = _parse_args(argv)
    if not args.manifest.is_file():
        log.error("manifest not found: %s", args.manifest)
        return 1

    only = set(args.only) if args.only else None
    records = _load_records(args.manifest, only, args.limit)
    log.info("Processing %d TorchMD manifest entries from %s", len(records), args.manifest)

    if not args.skip_msa:
        _do_msa_step(records, args)

    prep_success: dict[str, bool] = {str(r["name"]): True for r in records}
    if not args.skip_prep:
        prep_success = _do_prep_step(records, args)

    failures = sum(1 for ok in prep_success.values() if not ok)
    if failures:
        log.error("TorchMD cache build finished with %d prep failure(s)", failures)
        return 1
    log.info("TorchMD MSA + prep build complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
