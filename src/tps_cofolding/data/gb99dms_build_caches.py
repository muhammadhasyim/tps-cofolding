"""Build GB99dms MSA + native X_1* caches for bridge-matching targets."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

_REPO_ROOT = __import__("tps_cofolding.paths", fromlist=["repo_root"]).repo_root()
_DEFAULT_MANIFEST = _REPO_ROOT / "data" / "boltz_yamls" / "gb99dms" / "train" / "manifest.json"
_DEFAULT_YAML_DIR = _REPO_ROOT / "data" / "boltz_yamls" / "gb99dms" / "train"
_DEFAULT_PREP_ROOT = _REPO_ROOT / "cache" / "boltz_prep" / "gb99dms"
_DEFAULT_X1_DIR = _REPO_ROOT / "cache" / "bm_targets" / "gb99dms"
_DEFAULT_MSA_CACHE = _REPO_ROOT / "cache" / "msa" / "gb99dms"


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    import os

    default_boltz_cache = Path(os.environ.get("BOLTZ_CACHE", str(Path.home() / ".boltz")))
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, default=_DEFAULT_MANIFEST)
    p.add_argument("--yaml-dir", type=Path, default=_DEFAULT_YAML_DIR)
    p.add_argument("--prep-root", type=Path, default=_DEFAULT_PREP_ROOT)
    p.add_argument("--x1-dir", type=Path, default=_DEFAULT_X1_DIR)
    p.add_argument("--msa-cache-root", type=Path, default=_DEFAULT_MSA_CACHE)
    p.add_argument("--boltz-cache", type=Path, default=default_boltz_cache)
    p.add_argument("--device", default="cpu")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--only", nargs="*", default=None)
    p.add_argument("--force-rebuild", action="store_true")
    p.add_argument("--skip-msa", action="store_true")
    p.add_argument("--skip-prep", action="store_true")
    p.add_argument("--skip-x1", action="store_true")
    p.add_argument("--no-skip-existing", dest="skip_existing", action="store_false")
    p.set_defaults(skip_existing=True)
    return p.parse_args(argv)


def ensure_gb99dms_native_x1_cache(
    *,
    name: str,
    pdb_path: Path,
    yaml_path: Path,
    bundle: Any,
    cache_dir: Path,
    reference_pdb: str = "",
    force_rebuild: bool = False,
) -> Path:
    """Map GB99dms starting-structure coordinates to Boltz order and save .npz."""
    from tps_cofolding.io.boltz_npz_export import load_topo
    from tps_cofolding.training.bm_target_holo import X1_CACHE_VERSION
    from tps_cofolding.training.bm_target_pool import resolve_bm_target_cache_path
    from tps_cofolding.training.bm_target_pdb import (
        load_native_x1_from_pdb,
        load_x1_cache,
        save_x1_cache,
    )

    cache_path = resolve_bm_target_cache_path(cache_dir, name)
    if cache_path.is_file() and not force_rebuild:
        _x1, _mask, version, _prov = load_x1_cache(cache_path)
        if version == X1_CACHE_VERSION:
            return cache_path

    if bundle.topo_npz is None:
        raise ValueError(f"Boltz bundle for {name} has no topo_npz; run Boltz prep first.")

    structure, _n_atoms = load_topo(bundle.topo_npz)
    atom_mask = bundle.atom_mask
    all_atom_topology = getattr(bundle, "all_atom_topology", None)
    x1, mask, h_provenance = load_native_x1_from_pdb(
        pdb_path,
        structure=structure,
        atom_mask=atom_mask,
        all_atom_topology=all_atom_topology,
        use_pdbfixer=False,
        target_name=name,
    )
    from tps_cofolding.training.h_placement_provenance import provenance_for_structure_backend

    save_x1_cache(
        x1,
        mask,
        cache_path,
        x1_source="gb99dms_pdb",
        pdb_id=reference_pdb,
        target_name=name,
        h_provenance=h_provenance or provenance_for_structure_backend("local_pdb"),
    )
    return cache_path


def main(argv: list[str] | None = None) -> int:
    from tps_cofolding.data.prep.engine import BuildCachesOptions, run_build_caches
    from tps_cofolding.data.prep.pool_spec import resolve_pool_spec
    from tps_cofolding.training.bm_target_pdb import load_manifest_clean_ops_map

    logging.basicConfig(level=logging.INFO, stream=sys.stdout)
    args = _parse_args(argv)
    overrides = {
        "manifest_path": args.manifest,
        "yaml_dir": args.yaml_dir,
        "prep_root": args.prep_root,
        "x1_dir": args.x1_dir,
        "msa_cache_root": args.msa_cache_root,
    }
    spec = resolve_pool_spec(preset="gb99dms", overrides=overrides)
    clean_ops_map = (
        load_manifest_clean_ops_map(spec.manifest_path)
        if spec.manifest_path.is_file()
        else None
    )
    opts = BuildCachesOptions(
        device=args.device,
        boltz_cache=args.boltz_cache,
        force_rebuild=bool(args.force_rebuild),
        skip_msa=args.skip_msa,
        skip_prep=args.skip_prep,
        skip_x1=args.skip_x1,
        skip_existing=args.skip_existing,
        limit=args.limit,
        only=set(args.only) if args.only else None,
        clean_ops_map=clean_ops_map,
    )
    return run_build_caches(spec, opts)


if __name__ == "__main__":
    raise SystemExit(main())
