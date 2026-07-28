"""Unified BM / Boltz prep cache builder."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from tps_cofolding.data.prep.engine import BuildCachesOptions, run_build_caches
from tps_cofolding.data.prep.pool_spec import PRESET_NAMES, resolve_pool_spec
from tps_cofolding.data.prep.prep_common import default_boltz_cache

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Build bridge-matching / Boltz prep caches (source-agnostic).",
    )
    p.add_argument(
        "--source",
        choices=(*PRESET_NAMES, "custom"),
        default=None,
        help="Built-in pool preset (backward compatible). Ignored if --pool is set.",
    )
    p.add_argument(
        "--pool",
        type=Path,
        default=None,
        help="Custom pool directory containing pool.yaml + manifest.json.",
    )
    p.add_argument(
        "--yaml",
        "-y",
        type=Path,
        default=None,
        help="Campaign YAML (torchmd bridge-matching layout); alternative to --source/--pool.",
    )
    p.add_argument("--manifest", type=Path, default=None)
    p.add_argument("--yaml-dir", type=Path, default=None)
    p.add_argument("--prep-root", type=Path, default=None)
    p.add_argument("--x1-dir", type=Path, default=None)
    p.add_argument("--msa-cache-root", type=Path, default=None)
    p.add_argument("--pdb-dir", type=Path, default=None)
    p.add_argument("--data-root", type=Path, default=None)
    p.add_argument("--amber-artifact-dir", type=Path, default=None)
    p.add_argument(
        "--structure-backend",
        choices=(
            "rcsb_pdb",
            "local_pdb",
            "mdd_holo",
            "protenix_bioassembly",
            "plinder_cif",
        ),
        default=None,
    )
    p.add_argument(
        "--msa-backend",
        choices=("colabfold", "protenix_lookup", "none"),
        default=None,
    )
    p.add_argument("--cache", type=Path, default=None, help="Boltz model cache (BOLTZ_CACHE).")
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--only", nargs="*", default=None)
    p.add_argument("--shard-id", type=int, default=None)
    p.add_argument("--n-shards", type=int, default=None)
    p.add_argument("--force-rebuild", action="store_true")
    p.add_argument("--skip-msa", action="store_true")
    p.add_argument("--skip-prep", action="store_true")
    p.add_argument("--skip-x1", action="store_true")
    p.add_argument("--skip-bake", action="store_true")
    p.add_argument("--no-skip-existing", dest="skip_existing", action="store_false")
    p.set_defaults(skip_existing=True)
    return p



def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s  %(message)s",
        stream=sys.stdout,
    )
    args = build_parser().parse_args(argv)

    import torch

    overrides: dict = {}
    if args.manifest is not None:
        overrides["manifest_path"] = args.manifest
    if args.yaml_dir is not None:
        overrides["yaml_dir"] = args.yaml_dir
    if args.prep_root is not None:
        overrides["prep_root"] = args.prep_root
    if args.x1_dir is not None:
        overrides["x1_dir"] = args.x1_dir
    if args.msa_cache_root is not None:
        overrides["msa_cache_root"] = args.msa_cache_root
    if args.pdb_dir is not None:
        overrides["pdb_dir"] = args.pdb_dir
    if args.data_root is not None:
        overrides["data_root"] = args.data_root
    if args.amber_artifact_dir is not None:
        overrides["amber_artifact_dir"] = args.amber_artifact_dir
    if args.structure_backend is not None:
        overrides["structure_backend"] = args.structure_backend
    if args.msa_backend is not None:
        overrides["msa_backend"] = args.msa_backend

    torch_amber_artifact = None
    diffusion_steps = 32
    recycling_steps = 3
    activation_checkpointing = True
    inference_dtype = torch.bfloat16
    compile_model = False
    clean_ops_map = None

    if args.yaml is not None:
        from tps_cofolding.data.native_targets.bm_target_pdb import load_manifest_clean_ops_map

        spec = resolve_pool_spec(campaign_yaml=args.yaml, overrides=overrides or None)
        import json

        try:
            import yaml as _yaml
        except ImportError:
            raw = json.loads(args.yaml.read_text(encoding="utf-8"))
        else:
            raw = _yaml.safe_load(args.yaml.read_text(encoding="utf-8")) or {}
        sys_cfg = raw.get("system", {})
        torch_amber = raw.get("torchmd_amber") or {}
        if torch_amber.get("artifact"):
            torch_amber_artifact = Path(str(torch_amber["artifact"]))
            if not torch_amber_artifact.is_absolute():
                from tps_cofolding.data.prep.prep_common import REPO_ROOT

                torch_amber_artifact = (REPO_ROOT / torch_amber_artifact).resolve()
        diffusion_steps = int(sys_cfg.get("diffusion_steps", 32))
        recycling_steps = int(sys_cfg.get("recycling_steps", 3))
        activation_checkpointing = bool(sys_cfg.get("boltz_activation_checkpointing", True))
        dtype_str = str(sys_cfg.get("boltz_inference_dtype", "bfloat16"))
        inference_dtype = getattr(torch, dtype_str, torch.bfloat16)
        compile_model = bool(sys_cfg.get("boltz_compile", False))
        clean_ops_map = load_manifest_clean_ops_map(spec.manifest_path)
    elif args.pool is not None:
        spec = resolve_pool_spec(pool_dir=args.pool, overrides=overrides or None)
    elif args.source is not None:
        preset = "torchmd" if args.source == "custom" else args.source
        spec = resolve_pool_spec(preset=preset, overrides=overrides or None)
    else:
        logger.error("One of --source, --pool, or --yaml is required.")
        return 1

    if clean_ops_map is None and spec.manifest_path.is_file():
        from tps_cofolding.data.native_targets.bm_target_pdb import load_manifest_clean_ops_map

        clean_ops_map = load_manifest_clean_ops_map(spec.manifest_path)

    opts = BuildCachesOptions(
        device=args.device,
        boltz_cache=args.cache or default_boltz_cache(),
        force_rebuild=bool(args.force_rebuild),
        skip_msa=args.skip_msa,
        skip_prep=args.skip_prep,
        skip_x1=args.skip_x1,
        skip_bake=args.skip_bake,
        skip_existing=args.skip_existing,
        limit=args.limit,
        only=set(args.only) if args.only else None,
        shard_id=args.shard_id,
        n_shards=args.n_shards,
        diffusion_steps=diffusion_steps,
        recycling_steps=recycling_steps,
        activation_checkpointing=activation_checkpointing,
        inference_dtype=inference_dtype,
        compile_model=compile_model,
        clean_ops_map=clean_ops_map,
        torch_amber_artifact=torch_amber_artifact,
    )
    return run_build_caches(spec, opts)


if __name__ == "__main__":
    raise SystemExit(main())
