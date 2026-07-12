"""TPS collective-variable setup: native reference resolution and atom-count guards."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class MddTpsCvContext:
    """Inputs required to build MDD/hero ligand CV functions for one TPS session."""

    native_ang: np.ndarray
    topo_npz: Path
    all_atom_topology: Any | None = None


def native_atom_count(native_ang: np.ndarray) -> int:
    native = np.asarray(native_ang, dtype=np.float64)
    if native.ndim == 3:
        return int(native.shape[1])
    if native.ndim == 2:
        return int(native.shape[0])
    raise ValueError(f"native coords must be (N,3) or (1,N,3); got shape {native.shape}")


def kernel_atom_count(session: object) -> int:
    atom_mask = getattr(session, "atom_mask", None)  # type: ignore[attr-defined]
    if atom_mask is not None:
        return int(atom_mask.shape[-1])
    bundle = session.bundle  # type: ignore[attr-defined]
    aa_topo = getattr(bundle, "all_atom_topology", None)
    if aa_topo is not None:
        return int(getattr(aa_topo, "n_all", 0))
    return int(getattr(session, "n_real", 0))  # type: ignore[attr-defined]


def assert_kernel_native_atom_consistency(
    session: object,
    native_ang: np.ndarray,
    *,
    target: str,
) -> None:
    """Fail fast when TPS kernel atom width disagrees with native reference caches."""
    n_native = native_atom_count(native_ang)
    n_kernel = kernel_atom_count(session)
    if n_kernel != n_native:
        raise RuntimeError(
            f"Atom-count mismatch for {target}: kernel={n_kernel} native_x1={n_native}. "
            "Rebuild native X1* with all-atom inventory or disable boltz_all_atom."
        )


def _resolve_holo_pdb_for_target(
    target_name: str,
    *,
    repo_root: Path,
    structures_dir: Path = Path("cache/bm_targets/mdd_structures"),
) -> Path:
    from tps_cofolding.evaluation.mdd_fes import find_target, resolve_repo_path

    name = str(target_name).strip().lower()
    holo_pdb = resolve_repo_path(Path(structures_dir) / f"{name}.pdb", repo_root=repo_root)
    if holo_pdb.is_file():
        return holo_pdb
    cif = repo_root / "data/external/hero/7XLP.cif"
    if name == "mek1_fzc_7xlp" and cif.is_file():
        return cif
    target = find_target(name, repo_root=repo_root)
    holo_pdb = resolve_repo_path(target.pdb_path, repo_root=repo_root)
    if holo_pdb.is_file():
        return holo_pdb
    raise FileNotFoundError(f"No holo reference PDB/CIF for target {name!r}")


def native_geometry_sanity_check(
    native_ang: np.ndarray,
    all_atom_topology: Any,
    *,
    min_protein_ca_rg_ang: float = 8.0,
    max_pocket_protein_heavy_fraction: float = 0.35,
) -> tuple[bool, str]:
    """Return ``(ok, reason)`` for holo native used in ligand pocket CV indexing.

    Catches collapsed Boltz ``inventory_ref_coords`` placeholders where the whole
    kinase fits in a few ångströms and every residue is marked as pocket lining.
    """
    from tps_cofolding.backends.boltz.cv_pose import build_pose_cv_indexer

    native = np.asarray(native_ang, dtype=np.float64)
    if native.ndim == 3:
        native = native[0]
    indexer = build_pose_cv_indexer(native, all_atom_topology=all_atom_topology)
    n_ca = int(indexer.protein_ca_idx.size)
    if n_ca < 3:
        return False, f"protein_ca_idx too small ({n_ca})"
    ca = native[indexer.protein_ca_idx]
    ca_rg = float(np.sqrt(np.mean(np.sum((ca - ca.mean(axis=0)) ** 2, axis=1))))
    if ca_rg < min_protein_ca_rg_ang:
        return False, (
            f"protein Cα Rg {ca_rg:.2f} Å < {min_protein_ca_rg_ang} Å "
            "(collapsed native; rebuild from holo deposition)"
        )
    heavy_mask = np.asarray(all_atom_topology.heavy_atom_mask, dtype=bool)
    n_prot_heavy = int(np.count_nonzero(heavy_mask[np.asarray(indexer.protein_idx, dtype=np.int64)]))
    n_pocket = int(indexer.pocket_heavy_idx.size)
    if n_prot_heavy > 0:
        frac = n_pocket / n_prot_heavy
        if frac > max_pocket_protein_heavy_fraction:
            return False, (
                f"pocket_heavy_idx covers {frac:.0%} of protein heavy atoms "
                f"({n_pocket}/{n_prot_heavy}); expected a local binding-site shell"
            )
    return True, ""


_HERO_NATIVE_TARGETS = frozenset({"mek1_fzc_7xlp"})


def _hero_boltz_fallback_coords(repo_root: Path, *, n_all: int) -> np.ndarray | None:
    """Return a representative Boltz terminal frame for holo overlay fallback."""
    candidates = [
        repo_root / "outputs/hero/mek1_fzc_7xlp/opes_explore_60k/tps_terminal_ensemble.npz",
        repo_root / "outputs/hero/mek1_fzc_7xlp/opes_metad_60k/tps_terminal_ensemble.npz",
        Path("/tmp/explore_ensemble_snapshot.npz"),
    ]
    for path in candidates:
        if not path.is_file():
            continue
        try:
            data = np.load(path, allow_pickle=True)
            coords = np.asarray(data["coords"], dtype=np.float64)
            if coords.ndim == 3:
                if coords.shape[0] == 0 or coords.shape[2] != 3:
                    continue
                if coords.shape[1] < n_all:
                    continue
                return coords[len(coords) // 2]
            if coords.ndim == 2 and coords.shape[1] >= n_all:
                return coords
        except Exception:
            continue
    return None


def _rebuild_all_atom_native_x1_cache(
    *,
    name: str,
    session: object,
    bundle: object,
    aa_topo: Any,
    topo_npz: Path,
    cache_dir: Path,
    n_kernel: int,
    holo_pdb: Path | None,
    repo_root: Path,
) -> None:
    """Rebuild native X1* from holo deposition when cache width or geometry is invalid."""
    import torch

    from tps_cofolding.io.boltz_npz_export import load_topo
    from tps_cofolding.training.bm_target_pdb import resolve_bm_pdb_text, save_x1_cache

    atom_mask = getattr(bundle, "atom_mask", None)
    if atom_mask is None:
        atom_mask = torch.zeros(1, n_kernel, dtype=torch.float32)
        atom_mask[0, : int(getattr(session, "n_real", n_kernel))] = 1.0

    cache_path = cache_dir / f"{name}_native_x1.npz"
    pdb_path = holo_pdb if holo_pdb is not None else _resolve_holo_pdb_for_target(
        name,
        repo_root=repo_root,
    )
    structure, _ = load_topo(topo_npz)

    if name in _HERO_NATIVE_TARGETS:
        from tps_cofolding.io.ligand_h_inventory import resolve_mol_dirs_for_bundle
        from tps_cofolding.training.bm_target_holo import (
            load_native_x1_holo_all_atom_with_fallback,
        )

        fallback = _hero_boltz_fallback_coords(repo_root, n_all=int(aa_topo.n_all))
        if fallback is None:
            raise RuntimeError(
                f"Cannot rebuild hero native for {name}: no Boltz terminal fallback coords "
                "and holo deposition alone is incomplete for this construct."
            )
        pdb_text = resolve_bm_pdb_text(
            pdb_path,
            use_pdbfixer=False,
            keep_ligands=True,
            remove_heterogens=False,
        )
        x1, mask, h_prov = load_native_x1_holo_all_atom_with_fallback(
            pdb_path,
            pdb_text=pdb_text,
            structure=structure,
            atom_mask=atom_mask,
            all_atom_topology=aa_topo,
            target_name=name,
            fallback_coords_ang=fallback,
            mol_dirs=resolve_mol_dirs_for_bundle(bundle),
            use_openmm_protein_h=True,
            use_rdkit_ligand_h=True,
        )
        save_x1_cache(
            x1,
            mask,
            cache_path,
            x1_source="mdd_holo_boltz_fallback",
            target_name=name,
            h_provenance=h_prov,
        )
        return

    from tps_cofolding.data.mdd_build_caches import ensure_mdd_native_x1_cache

    pdb_path = holo_pdb if holo_pdb is not None else _resolve_holo_pdb_for_target(
        name,
        repo_root=repo_root,
    )
    holo_bundle = bundle
    if getattr(holo_bundle, "atom_mask", None) is None:
        holo_bundle = type("_BundleShim", (), {
            "all_atom_topology": aa_topo,
            "topo_npz": topo_npz,
            "atom_mask": atom_mask,
            "processed_dir": getattr(bundle, "processed_dir", None),
        })()
    ensure_mdd_native_x1_cache(
        name=name,
        pdb_path=pdb_path,
        bundle=holo_bundle,
        cache_dir=cache_dir,
        force_rebuild=True,
    )


def resolve_mdd_tps_cv_context(
    session: object,
    target_name: str,
    *,
    topo_npz: Path,
    cache_dir: Path | str = "cache/bm_targets/mdd",
    repo_root: Path | str | None = None,
    holo_pdb: Path | str | None = None,
    force_rebuild_native: bool = False,
) -> MddTpsCvContext:
    """Return native coordinates and topology metadata aligned with the TPS kernel."""
    from tps_cofolding.evaluation.mdd_fes import load_native_coords_angstrom
    from tps_cofolding.paths import repo_root as default_repo_root

    root = Path(repo_root) if repo_root is not None else default_repo_root()
    name = str(target_name).strip().lower()
    bundle = session.bundle  # type: ignore[attr-defined]
    aa_topo = getattr(bundle, "all_atom_topology", None)
    n_kernel = kernel_atom_count(session)

    native = load_native_coords_angstrom(name, cache_dir=cache_dir, repo_root=root)
    if native.ndim == 3:
        native = native[0]

    needs_rebuild = force_rebuild_native
    if aa_topo is not None and int(native.shape[0]) != n_kernel:
        logger.warning(
            "Rebuilding all-atom native X1* for %s (cache=%d atoms, kernel=%d atoms)",
            name,
            int(native.shape[0]),
            n_kernel,
        )
        needs_rebuild = True
    elif aa_topo is not None:
        ok, reason = native_geometry_sanity_check(native, aa_topo)
        if not ok:
            logger.warning(
                "Rebuilding native X1* for %s: geometry sanity failed (%s)",
                name,
                reason,
            )
            needs_rebuild = True

    if needs_rebuild and aa_topo is not None:
        _rebuild_all_atom_native_x1_cache(
            name=name,
            session=session,
            bundle=bundle,
            aa_topo=aa_topo,
            topo_npz=Path(topo_npz),
            cache_dir=Path(cache_dir),
            n_kernel=n_kernel,
            holo_pdb=Path(holo_pdb) if holo_pdb is not None else None,
            repo_root=root,
        )
        native = load_native_coords_angstrom(name, cache_dir=cache_dir, repo_root=root)
        if native.ndim == 3:
            native = native[0]
        ok, reason = native_geometry_sanity_check(native, aa_topo)
        if not ok:
            raise RuntimeError(
                f"Native X1* for {name} still invalid after holo rebuild: {reason}"
            )

    assert_kernel_native_atom_consistency(session, native, target=name)
    return MddTpsCvContext(
        native_ang=np.asarray(native, dtype=np.float64),
        topo_npz=Path(topo_npz),
        all_atom_topology=aa_topo,
    )


__all__ = [
    "MddTpsCvContext",
    "assert_kernel_native_atom_consistency",
    "kernel_atom_count",
    "native_atom_count",
    "native_geometry_sanity_check",
    "resolve_mdd_tps_cv_context",
]
