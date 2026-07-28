"""MDD native X1 cache builder (protein-ligand holo structures)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from tps_cofolding.data.native_targets.bm_target_holo import X1_CACHE_VERSION
from tps_cofolding.data.native_targets.bm_target_pdb import load_x1_cache, resolve_bm_pdb_text, save_x1_cache

logger = logging.getLogger(__name__)

_REPO_ROOT = __import__("tps_cofolding.paths", fromlist=["repo_root"]).repo_root()


def ensure_mdd_native_x1_cache(
    *,
    name: str,
    pdb_path: Path,
    bundle: Any,
    cache_dir: Path,
    force_rebuild: bool = False,
) -> Path:
    """Build or load native X1* cache for one MDD holo PDB."""
    from tps_cofolding.io.ligand_h_inventory import resolve_mol_dirs_for_bundle
    from tps_cofolding.data.native_targets.bm_target_holo import load_native_x1_holo_all_atom

    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{name}_native_x1.npz"
    if cache_path.is_file() and not force_rebuild:
        x1, mask, version, _ = load_x1_cache(cache_path)
        if version == X1_CACHE_VERSION:
            return cache_path

    aa_topo = getattr(bundle, "all_atom_topology", None)
    if aa_topo is None:
        raise ValueError(
            f"bundle for {name!r} missing all_atom_topology; rebuild Boltz prep with all-atom extension"
        )
    topo_npz = getattr(bundle, "topo_npz", None)
    if topo_npz is None:
        raise ValueError(f"bundle for {name!r} missing topo_npz")
    from tps_cofolding.io.boltz_npz_export import load_topo

    structure, _ = load_topo(topo_npz)

    pdb_text = resolve_bm_pdb_text(
        pdb_path,
        use_pdbfixer=False,
        keep_ligands=True,
        remove_heterogens=False,
    )
    x1, mask, h_provenance = load_native_x1_holo_all_atom(
        pdb_path,
        pdb_text=pdb_text,
        structure=structure,
        atom_mask=bundle.atom_mask,
        all_atom_topology=aa_topo,
        target_name=name,
        mol_dirs=resolve_mol_dirs_for_bundle(bundle),
        use_openmm_protein_h=False,
        use_rdkit_ligand_h=False,
    )
    from tps_cofolding.data.native_targets.h_placement_provenance import provenance_for_structure_backend

    save_x1_cache(
        x1,
        mask,
        cache_path,
        x1_source="mdd_holo",
        pdb_id=name,
        target_name=name,
        h_provenance=h_provenance or provenance_for_structure_backend("mdd_holo"),
    )
    logger.info("Wrote MDD native X1 cache: %s", cache_path)
    return cache_path


__all__ = ["ensure_mdd_native_x1_cache"]
