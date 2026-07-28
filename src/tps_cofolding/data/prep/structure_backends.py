"""Structure-backend registry for native X_1* cache building.

Hydrogen placement policies per backend are documented in
``docs/all_atom_audit.md`` and ``training.h_placement_provenance``.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import torch

from tps_cofolding.data.prep.pool_spec import PoolSpec
from tps_cofolding.data.native_targets.bm_target_pool import (
    download_rcsb_pdb,
    ensure_native_x1_cache,
    ensure_plinder_native_x1_cache,
)

logger = logging.getLogger(__name__)


def build_native_x1_cache(
    *,
    spec: PoolSpec,
    record: dict[str, Any],
    bundle: Any,
    force_rebuild: bool = False,
    torch_amber_artifact: Path | str | None = None,
    clean_ops: dict[str, Any] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build native X_1* for one manifest record using the pool structure backend."""
    name = str(record["name"])
    backend = spec.structure_backend

    if backend == "rcsb_pdb":
        pdb_id = str(record.get("pdb") or record.get("reference_pdb") or name).strip().upper()
        pdb_dir = spec.pdb_dir or (spec.x1_dir.parent / "pdb")
        pdb_path = download_rcsb_pdb(pdb_id, pdb_dir)
        cache_path = spec.x1_cache_path_for(name)
        return ensure_native_x1_cache(
            pdb_path=pdb_path,
            bundle=bundle,
            cache_path=cache_path,
            use_pdbfixer=spec.use_pdbfixer,
            target_source=spec.target_source,
            force_rebuild=force_rebuild,
            target_name=name,
            clean_ops=clean_ops,
            torch_amber_artifact=torch_amber_artifact,
        )

    if backend == "local_pdb":
        from tps_cofolding.data.gb99dms_build_caches import ensure_gb99dms_native_x1_cache
        from tps_cofolding.data.prep.prep_common import REPO_ROOT

        pdb_path = REPO_ROOT / str(record["pdb_path"])
        yaml_path = spec.yaml_path_for(record)
        ensure_gb99dms_native_x1_cache(
            name=name,
            pdb_path=pdb_path,
            yaml_path=yaml_path,
            bundle=bundle,
            cache_dir=spec.x1_dir,
            reference_pdb=str(record.get("reference_pdb", "")),
            force_rebuild=force_rebuild,
        )
        from tps_cofolding.data.native_targets.bm_target_pool import assert_native_x1_cache_aligned

        return assert_native_x1_cache_aligned(
            cache_path=spec.x1_cache_path_for(name),
            bundle=bundle,
            target_name=name,
        )

    if backend == "protenix_bioassembly":
        from tps_cofolding.data.protenix_native_x1 import (
            load_bioassembly_for_pdb,
            load_native_x1_from_bioassembly,
        )
        from tps_cofolding.data.native_targets.bm_target_pdb import load_x1_cache, save_x1_cache
        from tps_cofolding.data.native_targets.bm_target_holo import X1_CACHE_VERSION
        from tps_cofolding.data.native_targets.h_placement_provenance import (
            provenance_for_structure_backend,
        )

        if spec.data_root is None:
            raise ValueError("protenix_bioassembly requires PoolSpec.data_root")
        pdb_id = str(record["pdb"])
        cache_path = spec.x1_cache_path_for(name)
        if cache_path.is_file() and not force_rebuild:
            x1, mask, version, _ = load_x1_cache(cache_path)
            if version == X1_CACHE_VERSION:
                return x1, mask

        bio = load_bioassembly_for_pdb(spec.data_root, pdb_id)
        if bio is None:
            raise FileNotFoundError(f"Bioassembly not found for {pdb_id}")
        x1, mask = load_native_x1_from_bioassembly(bio, bundle)
        save_x1_cache(
            x1,
            mask,
            cache_path,
            x1_source="protenix_bioassembly",
            pdb_id=pdb_id,
            target_name=name,
            h_provenance=provenance_for_structure_backend("protenix_bioassembly"),
        )
        from tps_cofolding.data.native_targets.bm_target_pool import assert_native_x1_cache_aligned

        return assert_native_x1_cache_aligned(
            cache_path=cache_path, bundle=bundle, target_name=name
        )

    if backend == "mdd_holo":
        from tps_cofolding.data.mdd_build_caches import ensure_mdd_native_x1_cache
        from tps_cofolding.data.prep.prep_common import REPO_ROOT

        pdb_path = REPO_ROOT / str(record["pdb_path"])
        ensure_mdd_native_x1_cache(
            name=name,
            pdb_path=pdb_path,
            bundle=bundle,
            cache_dir=spec.x1_dir,
            force_rebuild=force_rebuild,
        )
        from tps_cofolding.data.native_targets.bm_target_pool import assert_native_x1_cache_aligned

        return assert_native_x1_cache_aligned(
            cache_path=spec.x1_cache_path_for(name),
            bundle=bundle,
            target_name=name,
        )

    if backend == "plinder_cif":
        if spec.data_root is None:
            raise ValueError("plinder_cif requires PoolSpec.data_root")
        system_id = str(record.get("system_id", name))
        prev = os.environ.get("PLINDER_DATA_ROOT_DIR")
        os.environ["PLINDER_DATA_ROOT_DIR"] = str(spec.data_root)
        try:
            return ensure_plinder_native_x1_cache(
                system_id=system_id,
                data_root=spec.data_root,
                bundle=bundle,
                cache_path=spec.x1_cache_path_for(name),
                pdb_id=str(record.get("pdb", "")),
                force_rebuild=force_rebuild,
                target_name=name,
            )
        finally:
            if prev is None:
                os.environ.pop("PLINDER_DATA_ROOT_DIR", None)
            else:
                os.environ["PLINDER_DATA_ROOT_DIR"] = prev

    raise ValueError(f"Unknown structure backend {backend!r}")


__all__ = ["build_native_x1_cache"]
