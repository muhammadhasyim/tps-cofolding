"""Reference coordinates checked against the atoms of the kernel."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch

logger = logging.getLogger(__name__)


HOLO_STRUCTURE_KEY = "study.holo_structure"


def _resolve_holo_pdb_for_target(
    target_name: str,
    *,
    holo_pdb: Path | str | None,
    repo_root: Path | str | None = None,
    why: str,
) -> Path:
    """The deposited holo structure (PDB or mmCIF) of ``target_name``, which the campaign has to name.

    ``holo_pdb`` is ``study.holo_structure``; ``why`` says what needs it and goes into the error. There is no
    built-in location: a reference that has to be rebuilt without one is an error.
    """
    from tps_cofolding.campaign import files as campaign_files

    if holo_pdb is None or not str(holo_pdb).strip():
        raise FileNotFoundError(
            f"{why} for target {str(target_name).strip().lower()!r} needs the deposited holo structure "
            f"(PDB or mmCIF): name it with {HOLO_STRUCTURE_KEY} in the campaign"
        )
    return campaign_files.existing_path(holo_pdb, key=HOLO_STRUCTURE_KEY, root=repo_root)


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
    from tps_cofolding.cvs.pose import build_pose_cv_indexer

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
    from tps_cofolding.backends.boltz2.prep_validation import load_all_atom_inventory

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
    from tps_cofolding.io.deposited_holo import (
        _fill_coords_from_deposited_holo,
        _remap_inventory_ligand_heavy_from_deposited_holo,
        map_heavy_coords_from_holo,
        parse_pdb_holo_records,
    )
    from tps_cofolding.io.deposited_pdb import resolve_bm_pdb_text
    from tps_cofolding.cvs.campaign_inputs import _atom_keys_from_kernel_session
    from tps_cofolding.io.boltz_npz_export import load_topo
    from tps_cofolding.io.ligand_h_inventory import resolve_mol_dirs_for_bundle

    bundle = getattr(session, "bundle", session)
    keys = _atom_keys_from_kernel_session(session, campaign_cfg)
    pdb_path = _resolve_holo_pdb_for_target(
        target,
        holo_pdb=(campaign_cfg.get("study") or {}).get("holo_structure"),
        why=(
            "re-overlaying study.reference_states on the model's atom layout (the stored reference is wider "
            "than the live layout)"
        ),
    )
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
