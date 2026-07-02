"""MSA-backend registry for source-agnostic prep."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from tps_cofolding.data.prep.pool_spec import PoolSpec

logger = logging.getLogger(__name__)


def run_msa_step(
    spec: PoolSpec,
    records: list[dict[str, Any]],
    *,
    dry_run: bool = False,
) -> tuple[int, int]:
    """Attach MSA paths to Boltz YAMLs. Returns (patched, not_found)."""
    if spec.msa_backend == "none":
        logger.info("MSA backend 'none' — skipping MSA attach.")
        return 0, 0

    patched = not_found = 0

    if spec.msa_backend == "protenix_lookup":
        if spec.data_root is None:
            raise ValueError("protenix_lookup MSA requires PoolSpec.data_root")
        from tps_cofolding.data.protenix_msa import ProtenixMsaCache

        cache = ProtenixMsaCache(
            data_root=spec.data_root,
            cache_root=spec.msa_cache_root,
        )
        for rec in records:
            yaml_path = spec.yaml_path_for(rec)
            if not yaml_path.is_file():
                not_found += 1
                continue
            ok = cache.patch_yaml(yaml_path, dry_run=dry_run)
            if ok:
                patched += 1
        return patched, not_found

    if spec.msa_backend == "colabfold":
        cache_cls = _colabfold_cache_class(spec.preset or spec.name)
        cache = cache_cls(
            manifest_path=spec.manifest_path,
            yaml_dir=spec.yaml_dir,
            cache_root=spec.msa_cache_root,
        )
        for rec in records:
            yaml_path = spec.yaml_path_for(rec)
            if not yaml_path.is_file():
                not_found += 1
                continue
            system_id = str(rec.get("system_id", rec["name"]))
            ok = cache.patch_yaml(system_id, rec["name"], dry_run=dry_run)
            if ok:
                patched += 1
        return patched, not_found

    raise ValueError(f"Unknown MSA backend {spec.msa_backend!r}")


def _colabfold_cache_class(preset_name: str) -> type:
    name = preset_name.strip().lower()
    if name in ("torchmd", "custom", "rcsb"):
        from tps_cofolding.data.torchmd_msa import TorchmdMsaCache

        return TorchmdMsaCache
    if name == "gb99dms":
        from tps_cofolding.data.gb99dms_msa import Gb99dmsMsaCache

        return Gb99dmsMsaCache
    if name == "mdd":
        from tps_cofolding.data.mdd_msa import MddMsaCache

        return MddMsaCache
    if name == "plinder":
        from tps_cofolding.data.plinder_msa import PlinderMsaCache

        return PlinderMsaCache
    from tps_cofolding.data.plinder_msa import PlinderMsaCache

    return PlinderMsaCache


__all__ = ["run_msa_step"]
