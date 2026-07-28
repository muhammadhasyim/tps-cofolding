"""Map mdtraj MD frames onto Boltz all-atom CCD inventory order."""

from __future__ import annotations

from typing import Any

import torch

from tps_cofolding.backends.boltz.cache_topology import CacheTopologyBundle
from tps_cofolding.core.bridge import subtract_com
from tps_cofolding.io.all_atom_topology import AllAtomTopology
from tps_cofolding.io.atom_naming import hydrogen_name_aliases, is_hydrogen_atom_name
from tps_cofolding.data.native_targets.bm_target_holo import scatter_coords_on_bundle_topology


def _norm_chain_id(chain_id: str) -> str:
    return (chain_id or "A").strip() or "A"


def _inv_keys_from_all_atom_topology(
    all_atom_topology: AllAtomTopology,
) -> list[tuple[str, int, str, str, bool]]:
    inv_keys: list[tuple[str, int, str, str, bool]] = []
    for i, (chain, resseq, aname) in enumerate(all_atom_topology.atom_keys):
        res_name = all_atom_topology.residue_names.get((chain, int(resseq)), "UNK")
        inv_keys.append(
            (str(chain), int(resseq), str(res_name), str(aname), bool(all_atom_topology.heavy_atom_mask[i])),
        )
    return inv_keys


def mdtraj_coord_by_key(traj: Any, frame_idx: int) -> dict[tuple[str, int, str], list[float]]:
    """Extract all-atom coordinates (Å) keyed by ``(chain, resseq, atom_name)``."""
    coord_by_key: dict[tuple[str, int, str], list[float]] = {}
    xyz_nm = traj.xyz[frame_idx]
    for atom in traj.topology.atoms:
        atom_name = atom.name.strip().upper()
        chain_id = _norm_chain_id(atom.residue.chain.chain_id)
        resseq = int(atom.residue.resSeq)
        key = (chain_id, resseq, atom_name)
        if key in coord_by_key:
            continue
        coord_by_key[key] = (xyz_nm[atom.index] * 10.0).tolist()
    return coord_by_key


def mdtraj_heavy_coord_by_key(traj: Any, frame_idx: int) -> dict[tuple[str, int, str], list[float]]:
    """Extract heavy-atom coordinates (Å) keyed by ``(chain, resseq, atom_name)``."""
    return {
        key: xyz
        for key, xyz in mdtraj_coord_by_key(traj, frame_idx).items()
        if not is_hydrogen_atom_name(key[2])
    }


def map_md_coords_to_boltz_inventory(
    all_atom_topology: AllAtomTopology,
    md_coord_by_key: dict[tuple[str, int, str], list[float]],
) -> dict[tuple[str, int, str], list[float]]:
    """Map MD trajectory coordinates onto Boltz CCD inventory keys."""
    coord_by_key: dict[tuple[str, int, str], list[float]] = {}
    used_md_keys: set[tuple[str, int, str]] = set()

    for i, slot_key in enumerate(all_atom_topology.atom_keys):
        chain_id = _norm_chain_id(slot_key[0])
        resseq = int(slot_key[1])
        atom_name = str(slot_key[2]).strip().upper()
        is_heavy = bool(all_atom_topology.heavy_atom_mask[i])

        if is_heavy:
            candidates = [(chain_id, resseq, atom_name)]
        else:
            candidates = [(chain_id, resseq, alias) for alias in hydrogen_name_aliases(atom_name)]

        matched_key: tuple[str, int, str] | None = None
        for candidate in candidates:
            if candidate in md_coord_by_key and candidate not in used_md_keys:
                matched_key = candidate
                break
        if matched_key is None:
            continue
        coord_by_key[slot_key] = md_coord_by_key[matched_key]
        used_md_keys.add(matched_key)

    return coord_by_key


def mdtraj_holo_coords(traj: Any, frame_idx: int) -> dict[tuple[str, int, str, str], list[float]]:
    """Extract all-atom coordinates (Å) keyed by ``(chain, resseq, resname, atom_name)``."""
    holo_coords: dict[tuple[str, int, str, str], list[float]] = {}
    xyz_nm = traj.xyz[frame_idx]
    for atom in traj.topology.atoms:
        atom_name = atom.name.strip().upper()
        chain_id = _norm_chain_id(atom.residue.chain.chain_id)
        resseq = int(atom.residue.resSeq)
        resname = str(atom.residue.name).strip().upper()
        key = (chain_id, resseq, resname, atom_name)
        if key in holo_coords:
            continue
        holo_coords[key] = (xyz_nm[atom.index] * 10.0).tolist()
    return holo_coords


def map_md_coords_to_boltz_inventory_with_ligands(
    all_atom_topology: AllAtomTopology,
    md_coord_by_key: dict[tuple[str, int, str], list[float]],
    *,
    structure: Any,
    holo_coords: dict[tuple[str, int, str, str], list[float]],
    mol_dirs: Any = None,
) -> dict[tuple[str, int, str], list[float]]:
    """Map MD coordinates onto Boltz inventory, remapping ligand heavy atoms by CCD graph."""
    from tps_cofolding.data.native_targets.bm_target_holo import _remap_inventory_ligand_heavy_from_deposited_holo

    coord_by_key = map_md_coords_to_boltz_inventory(all_atom_topology, md_coord_by_key)
    _remap_inventory_ligand_heavy_from_deposited_holo(
        structure=structure,
        inv_keys=_inv_keys_from_all_atom_topology(all_atom_topology),
        holo_coords=holo_coords,
        coord_by_key=coord_by_key,
        mol_dirs=mol_dirs,
    )
    return coord_by_key


def _fill_missing_hydrogens_from_templates(
    all_atom_topology: AllAtomTopology,
    coord_by_key: dict[tuple[str, int, str], list[float]],
) -> int:
    """CCD Kabsch gap-fill for H slots still missing after MD mapping."""
    n_missing_h = sum(
        1
        for i, key in enumerate(all_atom_topology.atom_keys)
        if not bool(all_atom_topology.heavy_atom_mask[i]) and key not in coord_by_key
    )
    if n_missing_h <= 0:
        return 0

    from tps_cofolding.io.allatom.holo_coords import fill_hydrogen_coords_from_templates

    placed_h = fill_hydrogen_coords_from_templates(
        all_atom_topology,
        coord_by_key,
        strict=False,
    )
    for key, xyz in placed_h.items():
        if key not in coord_by_key:
            coord_by_key[key] = xyz

    return sum(
        1
        for i, key in enumerate(all_atom_topology.atom_keys)
        if not bool(all_atom_topology.heavy_atom_mask[i]) and key not in coord_by_key
    )


def align_md_frame_to_boltz_x1(
    traj: Any,
    frame_idx: int,
    bundle: CacheTopologyBundle,
    *,
    require_complete_hydrogens: bool = True,
    structure: Any | None = None,
    mol_dirs: Any = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Map one all-atom MD frame onto Boltz CCD inventory."""
    if bundle.all_atom_topology is None:
        raise ValueError(f"Boltz bundle for {bundle.target_name!r} has no all_atom_topology")

    md_coord_by_key = mdtraj_coord_by_key(traj, frame_idx)
    if structure is not None:
        coord_by_key = map_md_coords_to_boltz_inventory_with_ligands(
            bundle.all_atom_topology,
            md_coord_by_key,
            structure=structure,
            holo_coords=mdtraj_holo_coords(traj, frame_idx),
            mol_dirs=mol_dirs,
        )
    else:
        coord_by_key = map_md_coords_to_boltz_inventory(
            bundle.all_atom_topology,
            md_coord_by_key,
        )
    n_missing_h = _fill_missing_hydrogens_from_templates(
        bundle.all_atom_topology,
        coord_by_key,
    )
    if require_complete_hydrogens and n_missing_h > 0:
        raise ValueError(
            f"{n_missing_h} Boltz hydrogen slot(s) remain unmatched after MD mapping "
            f"and CCD gap-fill for {bundle.target_name!r}",
        )

    atom_mask = torch.ones(bundle.n_padded, dtype=torch.float32)
    atom_mask[bundle.n_real :] = 0.0
    x1, mask = scatter_coords_on_bundle_topology(
        all_atom_topology=bundle.all_atom_topology,
        coord_by_key=coord_by_key,
        atom_mask=atom_mask,
        target_name=bundle.target_name,
    )
    x1 = subtract_com(x1, mask)
    x1 = x1 * mask.unsqueeze(-1).to(x1.dtype)
    return x1, mask


__all__ = [
    "align_md_frame_to_boltz_x1",
    "map_md_coords_to_boltz_inventory",
    "map_md_coords_to_boltz_inventory_with_ligands",
    "mdtraj_coord_by_key",
    "mdtraj_heavy_coord_by_key",
    "mdtraj_holo_coords",
]
