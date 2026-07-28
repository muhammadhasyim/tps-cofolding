"""Source-agnostic prep cache build engine."""

from __future__ import annotations

import dataclasses
import logging
from pathlib import Path
from typing import Any

import torch

from tps_cofolding.data.prep.bake_step import ensure_torch_amber_artifact
from tps_cofolding.data.prep.msa_backends import run_msa_step
from tps_cofolding.data.prep.pool_spec import PoolSpec
from tps_cofolding.data.prep.prep_common import load_manifest_records
from tps_cofolding.data.prep.structure_backends import build_native_x1_cache

logger = logging.getLogger(__name__)


@dataclasses.dataclass
class BuildCachesOptions:
    """Runtime options for :func:`run_build_caches`."""

    device: str = "cpu"
    boltz_cache: Path | None = None
    force_rebuild: bool = False
    skip_msa: bool = False
    skip_prep: bool = False
    skip_x1: bool = False
    skip_bake: bool = False
    skip_existing: bool = True
    limit: int | None = None
    only: set[str] | None = None
    shard_id: int | None = None
    n_shards: int | None = None
    diffusion_steps: int = 32
    recycling_steps: int = 3
    activation_checkpointing: bool = True
    inference_dtype: torch.dtype | None = torch.bfloat16
    compile_model: bool = False
    clean_ops_map: dict[str, dict[str, Any]] | None = None
    torch_amber_artifact: Path | str | None = None


def run_boltz_prep_step(
    spec: PoolSpec,
    records: list[dict[str, Any]],
    *,
    boltz_cache: Path,
    skip_existing: bool = True,
    force_rebuild: bool = False,
) -> dict[str, bool]:
    """Run Boltz ``process_inputs`` for each manifest record."""
    from tps_cofolding.backends.boltz.boltz_prep_validation import boltz_prep_cache_ready
    from tps_cofolding.backends.boltz.inference import run_boltz_prep_for_yaml
    from tps_cofolding.config.boltz_all_atom import configure_boltz_all_atom_env

    if spec.boltz_all_atom:
        configure_boltz_all_atom_env({"system": {"boltz_all_atom": True}})

    spec.prep_root.mkdir(parents=True, exist_ok=True)
    success: dict[str, bool] = {}
    for rec in records:
        name = str(rec["name"])
        yaml_path = spec.yaml_path_for(rec)
        boltz_run_dir = spec.boltz_prep_dir_for(name)
        if (
            skip_existing
            and not force_rebuild
            and boltz_prep_cache_ready(boltz_run_dir, boltz_all_atom=spec.boltz_all_atom)
        ):
            success[name] = True
            continue
        if not yaml_path.is_file():
            logger.warning("YAML missing for prep: %s", yaml_path)
            success[name] = False
            continue
        try:
            run_boltz_prep_for_yaml(
                yaml_path,
                cache=boltz_cache,
                boltz_prep_dir=spec.prep_root,
                force=force_rebuild,
            )
            success[name] = True
        except Exception as exc:
            logger.warning("Boltz prep failed for %s: %s", name, exc)
            success[name] = False
    return success


def _summon_bundle_factory(
    spec: PoolSpec,
    opts: BuildCachesOptions,
    *,
    boltz_cache: Path,
):
    """Return a callable ``yaml_path -> bundle`` reusing one loaded model."""
    from tps_cofolding.backends.boltz.inference import (
        build_boltz_inference_bundle_given_model,
        build_boltz_inference_session,
    )

    device = torch.device(opts.device)
    shared_model: Any | None = None

    def summon(yaml_path: Path) -> Any:
        nonlocal shared_model
        if shared_model is not None:
            return build_boltz_inference_bundle_given_model(
                shared_model,
                yaml_path=yaml_path,
                cache=boltz_cache,
                boltz_prep_dir=spec.prep_root,
                device=device,
                diffusion_steps=opts.diffusion_steps,
                recycling_steps=opts.recycling_steps,
                activation_checkpointing=opts.activation_checkpointing,
                inference_dtype=opts.inference_dtype,
                compile_model=opts.compile_model,
                boltz_all_atom=spec.boltz_all_atom,
            )
        bundle = build_boltz_inference_session(
            yaml_path=yaml_path,
            cache=boltz_cache,
            boltz_prep_dir=spec.prep_root,
            device=device,
            diffusion_steps=opts.diffusion_steps,
            recycling_steps=opts.recycling_steps,
            activation_checkpointing=opts.activation_checkpointing,
            inference_dtype=opts.inference_dtype,
            compile_model=opts.compile_model,
            boltz_all_atom=spec.boltz_all_atom,
        )
        shared_model = bundle.model
        return bundle

    return summon


def run_x1_step(
    spec: PoolSpec,
    records: list[dict[str, Any]],
    *,
    opts: BuildCachesOptions,
    prep_success: dict[str, bool],
    boltz_cache: Path,
) -> int:
    """Build native X_1* caches (with optional bake + H polish). Returns failure count."""
    summon = _summon_bundle_factory(spec, opts, boltz_cache=boltz_cache)
    failures = 0

    for rec in records:
        name = str(rec["name"])
        if not prep_success.get(name, False):
            logger.debug("Skipping X_1* for %s — prep failed or skipped", name)
            failures += 1
            continue

        yaml_path = spec.yaml_path_for(rec)
        cache_path = spec.x1_cache_path_for(name)
        if (
            opts.skip_existing
            and not opts.force_rebuild
            and cache_path.is_file()
            and spec.amber_artifact_dir is None
            and opts.torch_amber_artifact is None
        ):
            continue

        try:
            bundle = summon(yaml_path)
        except Exception as exc:
            logger.warning("Bundle summon failed for %s: %s", name, exc)
            failures += 1
            continue

        clean_ops = None
        if opts.clean_ops_map is not None:
            clean_ops = opts.clean_ops_map.get(name)

        artifact: Path | str | None = opts.torch_amber_artifact
        if artifact is None and spec.amber_artifact_path_for(name) is not None:
            artifact = spec.amber_artifact_path_for(name)

        try:
            build_native_x1_cache(
                spec=spec,
                record=rec,
                bundle=bundle,
                force_rebuild=opts.force_rebuild,
                torch_amber_artifact=None if spec.amber_artifact_dir else artifact,
                clean_ops=clean_ops,
            )
        except Exception as exc:
            logger.warning("Native X_1* failed for %s: %s", name, exc)
            failures += 1
            continue

        if spec.amber_artifact_dir is not None and not opts.skip_bake:
            x1_path = cache_path
            if x1_path.is_file():
                from tps_cofolding.data.native_targets.bm_target_pdb import load_x1_cache

                x1_cached, mask_cached, _, _ = load_x1_cache(x1_path)
                n_real = int(mask_cached.reshape(-1).sum().item())
                ref_coords = (
                    x1_cached[0, :n_real].detach().cpu().numpy().astype("float64", copy=False)
                )
            else:
                ref_coords = None

            baked = ensure_torch_amber_artifact(
                bundle=bundle,
                artifact_path=spec.amber_artifact_path_for(name),
                boltz_cache=boltz_cache,
                skip_bake=opts.skip_bake,
                reference_coords_angstrom=ref_coords,
            )
            if baked is not None:
                try:
                    build_native_x1_cache(
                        spec=spec,
                        record=rec,
                        bundle=bundle,
                        force_rebuild=True,
                        torch_amber_artifact=baked,
                        clean_ops=clean_ops,
                    )
                except Exception as exc:
                    logger.warning("H-polish X_1* rebuild failed for %s: %s", name, exc)
                    failures += 1

    return failures


def run_build_caches(spec: PoolSpec, opts: BuildCachesOptions) -> int:
    """Execute MSA -> Boltz prep -> native X_1* (+ optional bake) for *spec*."""
    from tps_cofolding.config.boltz_all_atom import configure_boltz_all_atom_env
    from tps_cofolding.data.prep.prep_common import default_boltz_cache

    if spec.boltz_all_atom:
        configure_boltz_all_atom_env({"system": {"boltz_all_atom": True}})

    if spec.data_root is not None and spec.structure_backend == "protenix_bioassembly":
        if not spec.data_root.is_dir():
            logger.error("data_root not found: %s", spec.data_root)
            return 1

    if not spec.manifest_path.is_file():
        logger.error("manifest not found: %s", spec.manifest_path)
        return 1

    records = load_manifest_records(
        spec.manifest_path,
        only=opts.only,
        limit=opts.limit,
        shard_id=opts.shard_id,
        n_shards=opts.n_shards,
    )
    logger.info(
        "Building caches for pool %r: %d entries (backend=%s, msa=%s)",
        spec.name,
        len(records),
        spec.structure_backend,
        spec.msa_backend,
    )

    boltz_cache = opts.boltz_cache or default_boltz_cache()

    if not opts.skip_msa:
        patched, not_found = run_msa_step(spec, records)
        logger.info("MSA step: patched=%d yaml_not_found=%d", patched, not_found)

    prep_success = {str(r["name"]): True for r in records}
    if not opts.skip_prep:
        prep_success = run_boltz_prep_step(
            spec,
            records,
            boltz_cache=boltz_cache,
            skip_existing=opts.skip_existing,
            force_rebuild=opts.force_rebuild,
        )
        n_fail = sum(1 for ok in prep_success.values() if not ok)
        logger.info("Prep step: ok=%d failed=%d", len(prep_success) - n_fail, n_fail)

    failures = 0
    if not opts.skip_x1:
        failures = run_x1_step(
            spec,
            records,
            opts=opts,
            prep_success=prep_success,
            boltz_cache=boltz_cache,
        )

    if failures:
        logger.error("Cache build finished with %d X_1* failure(s)", failures)
        return 1
    logger.info("Cache build complete for pool %r", spec.name)
    return 0


__all__ = ["BuildCachesOptions", "run_build_caches", "run_boltz_prep_step", "run_x1_step"]
