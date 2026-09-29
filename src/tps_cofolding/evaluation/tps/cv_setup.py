"""TPS collective-variable setup: native reference resolution and atom-count guards."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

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


def native_real_atom_count(
    native_ang: np.ndarray,
    native_cache_path: object | None = None,
) -> int:
    """Return the number of real (non-padding) atoms in a native reference."""
    if native_cache_path is not None:
        path = Path(native_cache_path)
        if path.is_file():
            from tps_cofolding.data.native_targets.bm_target_pdb import load_x1_cache

            _, mask, _, _ = load_x1_cache(path)
            return int(mask.reshape(-1).sum().item())
    return native_atom_count(native_ang)


def _window_padded_atom_count(n_real: int) -> int:
    from tps_cofolding.backends.boltz.all_atom_batch import ATOMS_PER_WINDOW

    return ((int(n_real) - 1) // ATOMS_PER_WINDOW + 1) * ATOMS_PER_WINDOW


def kernel_atom_count(session: object) -> int:
    n_real = getattr(session, "n_real", None)
    if n_real is not None and int(n_real) > 0:
        return int(n_real)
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
    native_cache_path: object | None = None,
) -> None:
    """Fail fast when TPS kernel atom width disagrees with native reference caches."""
    n_native_rows = native_atom_count(native_ang)
    n_native_real = native_real_atom_count(native_ang, native_cache_path)
    n_kernel = kernel_atom_count(session)
    bundle = getattr(session, "bundle", None)
    aa_topo = getattr(bundle, "all_atom_topology", None) if bundle is not None else None
    if aa_topo is not None:
        if n_kernel != n_native_real:
            raise RuntimeError(
                f"Atom-count mismatch for {target}: kernel={n_kernel} "
                f"native_real={n_native_real} native_rows={n_native_rows}. "
                "Rebuild native X1* with all-atom inventory or disable boltz_all_atom."
            )
    elif n_kernel not in {n_native_real, n_native_rows}:
        raise RuntimeError(
            f"Atom-count mismatch for {target}: kernel={n_kernel} "
            f"native_real={n_native_real} native_rows={n_native_rows}. "
            "Rebuild native X1* with all-atom inventory or disable boltz_all_atom."
        )
    if n_native_rows != n_kernel:
        expected_pad = _window_padded_atom_count(n_kernel)
        if n_native_rows not in {n_kernel, expected_pad}:
            raise RuntimeError(
                f"Native row width mismatch for {target}: kernel={n_kernel} "
                f"native_rows={n_native_rows} expected_pad={expected_pad}."
            )
    # Optional layout-id check when both sides expose atom keys / sidecar.
    from tps_cofolding.backends.atom_layout import (
        layout_fingerprint,
        read_layout_sidecar,
        strict_layout_enabled,
    )

    backend_keys = getattr(session, "backend_atom_keys", None) or getattr(
        session, "boltz_atom_keys", None
    )
    if backend_keys is None:
        bundle = getattr(session, "bundle", None)
        aa = getattr(bundle, "all_atom_topology", None) if bundle is not None else None
        if aa is not None:
            backend_keys = getattr(aa, "atom_keys", None)
    if native_cache_path is not None and backend_keys is not None:
        sidecar = read_layout_sidecar(native_cache_path)  # type: ignore[arg-type]
        actual = layout_fingerprint(backend_keys)
        if sidecar is None:
            if strict_layout_enabled():
                raise RuntimeError(
                    f"layout sidecar missing for {target} under TPS_STRICT_LAYOUT"
                )
        elif str(sidecar.get("fingerprint", "")) not in {"", actual}:
            raise RuntimeError(
                f"layout fingerprint mismatch for {target}: "
                f"native={str(sidecar.get('fingerprint', ''))[:16]}… "
                f"kernel={actual[:16]}…"
            )


def _resolve_holo_pdb_for_target(
    target_name: str,
    *,
    repo_root: Path,
    structures_dir: Path = Path("cache/bm_targets/mdd_structures"),
) -> Path:
    from tps_cofolding.evaluation.mdd_fes import find_target, resolve_repo_path

    name = str(target_name).strip().lower()
    if name == "chignolin":
        chignolin_ref = (
            repo_root / "third_party/OneOPES/Chignolin/OneOPES/0/chignolin-ref.pdb"
        )
        if chignolin_ref.is_file():
            return chignolin_ref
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


def resolve_all_atom_topology_for_mdd_native(
    session: object | None,
    topo_npz: Path | str | None,
) -> Any | None:
    """Load ``AllAtomTopology`` for holo native rebuild when the live bundle lacks it.

    Heavy-atom Boltz inference often runs without ``apply_all_atom_extension``; the
    persisted prep inventory beside ``topo_npz`` is enough to rebuild ``native_x1``.
    """
    bundle = getattr(session, "bundle", session) if session is not None else None
    aa_topo = getattr(bundle, "all_atom_topology", None) if bundle is not None else None
    if aa_topo is not None:
        return aa_topo
    if topo_npz is None:
        return None
    topo_path = Path(topo_npz)
    if not topo_path.is_file():
        return None
    processed_dir = topo_path.resolve().parent.parent
    from tps_cofolding.backends.boltz.boltz_prep_validation import load_all_atom_inventory

    aa_topo = load_all_atom_inventory(processed_dir)
    if aa_topo is not None:
        return aa_topo
    if bundle is None or getattr(bundle, "batch", None) is None:
        return None
    from tps_cofolding.io.boltz_npz_export import load_topo
    from tps_cofolding.io.all_atom_topology import build_all_atom_topology
    from tps_cofolding.io.ligand_h_inventory import resolve_mol_dirs_for_bundle

    structure, _ = load_topo(topo_path)
    return build_all_atom_topology(
        structure,
        batch=bundle.batch,
        mol_dirs=resolve_mol_dirs_for_bundle(bundle),
        processed_dir=getattr(bundle, "processed_dir", processed_dir),
    )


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
    from tps_cofolding.data.native_targets.bm_target_pdb import resolve_bm_pdb_text, save_x1_cache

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
        from tps_cofolding.data.native_targets.bm_target_holo import (
            load_native_x1_holo_all_atom_with_fallback,
        )

        fallback = _hero_boltz_fallback_coords(repo_root, n_all=int(aa_topo.n_all))
        if fallback is None:
            logger.warning(
                "No Boltz terminal fallback for %s; unmapped inventory slots "
                "will be left at the origin after 7XLP holo overlay.",
                name,
            )
            fallback = np.zeros((int(aa_topo.n_all), 3), dtype=np.float64)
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
        overlay = x1.detach().cpu().numpy()
        if overlay.ndim == 3:
            overlay = overlay[0]
        ok_overlay, overlay_reason = native_geometry_sanity_check(overlay, aa_topo)
        if not ok_overlay:
            raise RuntimeError(
                f"Holo overlay for {name} still invalid ({overlay_reason}). "
                "Refusing to write a collapsed native cache."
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
    aa_topo = resolve_all_atom_topology_for_mdd_native(session, topo_npz)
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


MDD_HOLO_X1_SOURCES: frozenset[str] = frozenset({"mdd_holo", "mdd_holo_boltz_fallback"})


def _mdd_target_stem(campaign_cfg: dict[str, Any]) -> str:
    boltz_yaml = (campaign_cfg.get("system") or {}).get("boltz_yaml")
    if not boltz_yaml:
        return ""
    return Path(str(boltz_yaml)).stem.strip().lower()


def _overlay_mdd_holo_reference_on_kernel(
    *,
    session: object,
    campaign_cfg: dict[str, Any],
    target: str,
    topo_npz: Path,
    n_live: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Map a holo deposition onto the live session's padded atom layout.

    Full CCD hydrogen inventories can exceed the kernel ``atom_mask`` width.
    ``rmsd_to_bound`` compares row ``i`` against row ``i`` of live coords, so
    the reference is built in the same key order as the running session rather
    than via the all-atom scatter path used for wide native caches.
    """
    from tps_cofolding.data.native_targets.bm_target_holo import (
        _fill_coords_from_deposited_holo,
        _remap_inventory_ligand_heavy_from_deposited_holo,
        map_heavy_coords_from_holo,
        parse_pdb_holo_records,
    )
    from tps_cofolding.data.native_targets.bm_target_pdb import resolve_bm_pdb_text
    from tps_cofolding.evaluation.tps.studies._kernel_build import _atom_keys_from_kernel_session
    from tps_cofolding.io.boltz_npz_export import load_topo
    from tps_cofolding.io.ligand_h_inventory import resolve_mol_dirs_for_bundle
    from tps_cofolding.paths import repo_root

    bundle = getattr(session, "bundle", session)
    keys = _atom_keys_from_kernel_session(session, campaign_cfg)
    pdb_path = _resolve_holo_pdb_for_target(target, repo_root=repo_root())
    structure, _ = load_topo(topo_npz)
    pdb_text = resolve_bm_pdb_text(
        pdb_path,
        use_pdbfixer=False,
        keep_ligands=True,
        remove_heterogens=False,
    )
    holo_coords = parse_pdb_holo_records(pdb_path, pdb_text=pdb_text)
    _heavy_np, _n_miss, inv_keys, aligned_plut = map_heavy_coords_from_holo(
        structure,
        holo_coords,
        target_name=target,
    )
    coord_by_key: dict[tuple[str, int, str], list[float]] = {}
    _fill_coords_from_deposited_holo(
        inv_keys=inv_keys,
        holo_coords=holo_coords,
        aligned_protein_lookup=aligned_plut,
        coord_by_key=coord_by_key,
    )
    _remap_inventory_ligand_heavy_from_deposited_holo(
        structure=structure,
        inv_keys=inv_keys,
        holo_coords=holo_coords,
        coord_by_key=coord_by_key,
        mol_dirs=resolve_mol_dirs_for_bundle(bundle),
    )

    ref_t = torch.zeros(int(n_live), 3, dtype=torch.float64)
    mask_t = torch.zeros(int(n_live), dtype=torch.bool)
    for i, key in enumerate(keys):
        if i >= int(n_live):
            break
        slot = (str(key[0]), int(key[1]), str(key[2]).upper())
        xyz = coord_by_key.get(slot)
        if xyz is None:
            continue
        ref_t[i] = torch.tensor(xyz, dtype=torch.float64)
        mask_t[i] = True
    if not bool(mask_t.any()):
        raise RuntimeError(
            f"MDD holo overlay for {target!r} matched zero atoms in the live layout",
        )
    return ref_t, mask_t


def ensure_mdd_reference_states_match_kernel(
    reference_states: dict[str, tuple[torch.Tensor, torch.Tensor | None]],
    reference_sources: dict[str, str],
    *,
    session: object,
    campaign_cfg: dict[str, Any],
    n_live: int,
    topo_npz: Path | None,
) -> dict[str, tuple[torch.Tensor, torch.Tensor | None]]:
    """Re-overlay holo ``rmsd_to_*`` references when caches predate the live layout."""
    benchmark = str((campaign_cfg.get("system") or {}).get("benchmark") or "")
    if benchmark != "mdd" or session is None or topo_npz is None:
        return reference_states
    if resolve_all_atom_topology_for_mdd_native(session, topo_npz) is None:
        return reference_states

    target = _mdd_target_stem(campaign_cfg)
    if not target:
        return reference_states

    out: dict[str, tuple[torch.Tensor, torch.Tensor | None]] = dict(reference_states)
    for state, (ref, _mask) in reference_states.items():
        n_ref = int(ref.shape[0])
        if n_ref == int(n_live):
            continue
        if n_ref < int(n_live):
            continue
        source = reference_sources.get(state, "")
        if source not in MDD_HOLO_X1_SOURCES:
            continue
        logger.warning(
            "Realigning study.reference_states[%r] for %s from %d atoms to live width %d",
            state,
            target,
            n_ref,
            n_live,
        )
        ref_t, mask_t = _overlay_mdd_holo_reference_on_kernel(
            session=session,
            campaign_cfg=campaign_cfg,
            target=target,
            topo_npz=Path(topo_npz),
            n_live=int(n_live),
        )
        out[state] = (ref_t, mask_t)
    return out


def ensure_suite_native_references(
    session: object,
    case: object,
    references: dict[str, np.ndarray],
    *,
    repo_root: Path,
    target: str,
) -> dict[str, np.ndarray]:
    """Rebuild and reload native references when layout or real-atom counts drift."""
    from tps_cofolding.backends.atom_layout import layout_fingerprint, read_layout_sidecar
    from tps_cofolding.evaluation.suite.basins import load_case_references
    from tps_cofolding.paths import resolve_repo_path

    bundle = getattr(session, "bundle", None)
    aa_topo = getattr(bundle, "all_atom_topology", None) if bundle is not None else None
    if aa_topo is None or bundle is None:
        return references

    ref_state = getattr(case, "cv_reference_state", None) or next(iter(case.references))
    spec = case.references[ref_state]
    cache_path = resolve_repo_path(spec.native_x1_npz, root=repo_root)
    native_ang = references[ref_state]
    n_kernel = kernel_atom_count(session)
    n_native_real = native_real_atom_count(native_ang, cache_path)

    needs_rebuild = n_native_real != n_kernel
    backend_keys = getattr(aa_topo, "atom_keys", None)
    if cache_path.is_file() and backend_keys is not None:
        sidecar = read_layout_sidecar(cache_path)
        if sidecar is None:
            if not needs_rebuild and n_native_real == n_kernel:
                from tps_cofolding.backends.atom_layout import write_layout_sidecar

                for _state_name, spec in case.references.items():
                    state_cache = resolve_repo_path(spec.native_x1_npz, root=repo_root)
                    write_layout_sidecar(
                        state_cache,
                        backend_keys,
                        source=str(getattr(bundle, "topo_npz", cache_path)),
                    )
                return references
            logger.warning(
                "Native layout sidecar missing for %s; rebuilding cache",
                target,
            )
            needs_rebuild = True
        elif not needs_rebuild:
            actual = layout_fingerprint(backend_keys)
            fp = str(sidecar.get("fingerprint", ""))
            if fp not in {"", actual}:
                logger.warning(
                    "Native layout fingerprint mismatch for %s; rebuilding cache",
                    target,
                )
                needs_rebuild = True

    if not needs_rebuild:
        return references

    topo_npz = getattr(bundle, "topo_npz", None)
    if topo_npz is None:
        return references

    logger.warning(
        "Rebuilding native X1* for suite target %s (native_real=%d kernel=%d)",
        target,
        n_native_real,
        n_kernel,
    )
    _rebuild_all_atom_native_x1_cache(
        name=str(target).strip().lower(),
        session=session,
        bundle=bundle,
        aa_topo=aa_topo,
        topo_npz=Path(topo_npz),
        cache_dir=cache_path.parent,
        n_kernel=n_kernel,
        holo_pdb=None,
        repo_root=repo_root,
    )
    from tps_cofolding.backends.atom_layout import write_layout_sidecar

    backend_keys = getattr(aa_topo, "atom_keys", None)
    if backend_keys is not None:
        for state_name, spec in case.references.items():
            state_cache = resolve_repo_path(spec.native_x1_npz, root=repo_root)
            write_layout_sidecar(
                state_cache,
                backend_keys,
                source=str(topo_npz),
            )
    return load_case_references(case, repo_root=repo_root)


__all__ = [
    "MddTpsCvContext",
    "assert_kernel_native_atom_consistency",
    "ensure_mdd_reference_states_match_kernel",
    "ensure_suite_native_references",
    "kernel_atom_count",
    "native_atom_count",
    "native_geometry_sanity_check",
    "native_real_atom_count",
    "resolve_all_atom_topology_for_mdd_native",
    "resolve_mdd_tps_cv_context",
]
