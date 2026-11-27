"""Build :class:`AllAtomTopology` from CCD templates (deterministic H inventory)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

from tps_cofolding.io.all_atom_topology import (
    AllAtomTopology,
    _all_atom_bonds_from_structure_and_parents,
    _assign_ligand_structure_h_parents,
    _heavy_atomic_numbers_from_batch,
    _is_ligand_residue_name,
    _ligand_residues_with_structure_h,
    _resolve_heavy_atomic_number,
    _residue_name_by_chain_resseq,
    boltz_atom_keys_from_structure,
    boltz_atom_z_from_structure,
    chain_mol_types_from_structure,
    validate_heavy_inventory,
)
from tps_cofolding.io.allatom.ccd_templates import (
    CCDTemplate,
    CCDTemplateCache,
    parse_component_template,
)
from tps_cofolding.io.allatom.protonation import (
    PROTONATION_POLICY_ID,
    ProtonationContext,
    is_amber_excluded_ccd_h_slot,
    resolve_ligand_ccd_code,
    resolve_protein_ccd_code,
)
from tps_cofolding.io.allatom.validate import validate_all_atom_build

logger = logging.getLogger(__name__)

_AMBER_PROTEIN_CAP_RESIDUES = frozenset({"ACE", "NME", "NHE", "NH2"})


def _is_amber_protein_cap_residue(res_name: str) -> bool:
    """Return True for AMBER N/C-terminal caps built from CCD like protein residues."""
    return str(res_name).strip().upper() in _AMBER_PROTEIN_CAP_RESIDUES


def _chain_residue_ranges(structure: Any) -> dict[str, list[int]]:
    """Map chain_id -> sorted list of resseq (1-based) in structure walk order."""
    ranges: dict[str, list[int]] = {}
    for chain in structure.chains:
        chain_name = chain["name"]
        if isinstance(chain_name, bytes):
            chain_name = chain_name.decode()
        chain_name = str(chain_name).strip() or "A"
        res_start = int(chain["res_idx"])
        res_end = res_start + int(chain["res_num"])
        resseqs: list[int] = []
        for ri in range(res_start, res_end):
            resseqs.append(int(structure.residues[ri]["res_idx"]) + 1)
        ranges[chain_name] = resseqs
    return ranges


def _terminal_flags(
    chain_id: str,
    resseq: int,
    chain_ranges: dict[str, list[int]],
) -> tuple[bool, bool]:
    resseqs = chain_ranges.get(chain_id, [])
    if not resseqs:
        return False, False
    return resseq == resseqs[0], resseq == resseqs[-1]


def _template_h_slots_for_residue(
    template: CCDTemplate,
    *,
    chain_id: str,
    resseq: int,
    parent_key_by_name: dict[str, tuple[str, int, str]],
) -> list[tuple[tuple[str, int, str], tuple[str, int, str]]]:
    """Return (h_key, parent_heavy_key) pairs from a CCD template."""
    slots: list[tuple[tuple[str, int, str], tuple[str, int, str]]] = []
    for i, name in enumerate(template.atom_names):
        if template.heavy_mask[i]:
            continue
        parent_idx = template.hydrogen_parent_indices[i]
        if parent_idx < 0:
            continue
        parent_name = template.atom_names[parent_idx]
        parent_key = parent_key_by_name.get(parent_name)
        if parent_key is None:
            continue
        h_key = (chain_id, resseq, name)
        slots.append((h_key, parent_key))
    return slots


def _ligand_h_from_ccd_template(
    template: CCDTemplate,
    *,
    chain_id: str,
    resseq: int,
    heavy_keys_in_res: list[tuple[str, int, str]],
) -> list[tuple[tuple[str, int, str], tuple[str, int, str]]]:
    parent_by_name = {k[2]: k for k in heavy_keys_in_res}
    return _template_h_slots_for_residue(
        template,
        chain_id=chain_id,
        resseq=resseq,
        parent_key_by_name=parent_by_name,
    )


def _protein_h_from_ccd_template(
    template: CCDTemplate,
    *,
    chain_id: str,
    resseq: int,
    heavy_keys_in_res: list[tuple[str, int, str]],
) -> list[tuple[tuple[str, int, str], tuple[str, int, str]]]:
    parent_by_name = {k[2]: k for k in heavy_keys_in_res}
    return _template_h_slots_for_residue(
        template,
        chain_id=chain_id,
        resseq=resseq,
        parent_key_by_name=parent_by_name,
    )


def _get_or_load_cache(
    ccd_cif_path: Path | None,
    template_cache: CCDTemplateCache | None,
) -> CCDTemplateCache:
    if template_cache is not None:
        return template_cache
    if ccd_cif_path is None:
        raise ValueError(
            "the all-atom hydrogen inventory is built from CCD templates and needs ccd_cif_path: the wwPDB "
            "components.cif (system.ccd_components of a campaign); there is no built-in location"
        )
    return CCDTemplateCache(ccd_cif_path=Path(ccd_cif_path))


def build_all_atom_topology_ccd(
    structure: Any,
    *,
    reference_coords_angstrom: np.ndarray | None = None,
    batch: Any | None = None,
    pH: float = 7.0,
    mol_dirs: Any = None,
    validate_gaff_ligand_h: bool = False,
    processed_dir: Path | None = None,
    ccd_cif_path: Path | None = None,
    template_cache: CCDTemplateCache | None = None,
    strict_validate: bool = False,
    fallback_rdkit_ligands: bool = True,
) -> AllAtomTopology:
    """Build all-atom inventory from CCD templates (heavy + H slots).

    **Atom order:** pass 1 = all structure-walk heavy atoms; pass 2 = hydrogen
    slots grouped by residue (block layout).  Parent links are in
    ``parent_heavy_index`` — indices are not parent-adjacent.

    Produces the same :class:`AllAtomTopology` contract as
    :func:`tps_cofolding.io.all_atom_topology.build_all_atom_topology` but derives
    hydrogen slots deterministically from CCD components instead of OpenMM
    ``addHydrogens``.
    """
    from tps_cofolding.io.all_atom_topology import _resolve_reference_coords_for_inventory
    from tps_cofolding.io.ligand_h_inventory import (
        enumerate_ligand_h_slots,
        ligand_h_by_parent_key,
    )

    heavy_keys = boltz_atom_keys_from_structure(structure)
    n_heavy = len(heavy_keys)
    structure_z = boltz_atom_z_from_structure(structure)
    batch_z = _heavy_atomic_numbers_from_batch(batch, n_heavy)
    reference_coords_angstrom = _resolve_reference_coords_for_inventory(
        structure,
        reference_coords_angstrom,
        batch=batch,
        processed_dir=processed_dir,
    )
    residue_names = _residue_name_by_chain_resseq(structure)
    chain_ranges = _chain_residue_ranges(structure)
    cache = _get_or_load_cache(ccd_cif_path, template_cache)

    # Group heavy keys by residue
    heavy_by_res: dict[tuple[str, int], list[tuple[int, tuple[str, int, str]]]] = {}
    for hi, hkey in enumerate(heavy_keys):
        heavy_by_res.setdefault((hkey[0], hkey[1]), []).append((hi, hkey))

    all_keys: list[tuple[str, int, str]] = []
    heavy_to_all: list[int] = []
    parent_heavy: list[int] = []
    all_key_set: set[tuple[str, int, str]] = set()
    atomic_numbers: list[int] = []
    heavy_mask: list[bool] = []
    heavy_key_set = set(heavy_keys)
    residue_templates: dict[tuple[str, int], CCDTemplate] = {}
    template_bond_keys: list[tuple[tuple[str, int, str], tuple[str, int, str]]] = []

    for heavy_i, hkey in enumerate(heavy_keys):
        bz = int(batch_z[heavy_i]) if batch_z is not None else None
        z_slot = _resolve_heavy_atomic_number(
            heavy_key=hkey,
            structure_z=int(structure_z[heavy_i]),
            batch_z=bz,
        )
        all_keys.append(hkey)
        all_i = len(all_keys) - 1
        heavy_to_all.append(all_i)
        all_key_set.add(hkey)
        atomic_numbers.append(max(z_slot, 1))
        is_true_heavy = z_slot > 1
        parent_heavy.append(-1)
        heavy_mask.append(is_true_heavy)

    ligand_h_slots = []
    if fallback_rdkit_ligands:
        ligand_h_slots = enumerate_ligand_h_slots(
            structure=structure,
            heavy_keys=heavy_keys,
            reference_coords_angstrom=reference_coords_angstrom,
            mol_dirs=mol_dirs,
            validate_gaff_ligand_h=validate_gaff_ligand_h,
            batch=batch,
        )
    ligand_h_by_parent = ligand_h_by_parent_key(ligand_h_slots)
    slot_by_hkey = {slot.key: slot for slot in ligand_h_slots}
    ligand_res_with_struct_h = _ligand_residues_with_structure_h(
        heavy_keys,
        structure_z,
        batch_z=batch_z,
        residue_names=residue_names,
    )

    # Second pass: add H slots per residue from CCD (protein) or CCD/RDKit (ligand)
    for res_key, res_entries in heavy_by_res.items():
        chain_id, resseq = res_key
        res_name = residue_names.get(res_key, "")
        if res_name in ("HOH", "WAT", "DOD"):
            continue
        heavy_in_res = [k for _hi, k in res_entries]
        is_ligand = _is_ligand_residue_name(res_name) and not _is_amber_protein_cap_residue(
            res_name
        )

        if is_ligand:
            if res_key in ligand_res_with_struct_h:
                continue
            ccd_code = resolve_ligand_ccd_code(res_name)
            tmpl = cache.get(ccd_code)
            h_slot_pairs: list[tuple[tuple[str, int, str], tuple[str, int, str]]] = []
            if tmpl is not None:
                residue_templates[res_key] = tmpl
                h_slot_pairs = _ligand_h_from_ccd_template(
                    tmpl,
                    chain_id=chain_id,
                    resseq=resseq,
                    heavy_keys_in_res=heavy_in_res,
                )
            if not h_slot_pairs and fallback_rdkit_ligands:
                for hkey in heavy_in_res:
                    for lhkey in ligand_h_by_parent.get(hkey, []):
                        parent_all = all_key_set  # parent already in all_keys
                        _ = parent_all
                        if lhkey in all_key_set:
                            continue
                        parent_idx = all_keys.index(hkey)
                        all_keys.append(lhkey)
                        all_key_set.add(lhkey)
                        parent_heavy.append(parent_idx)
                        heavy_mask.append(False)
                        atomic_numbers.append(1)
                continue
            for h_key, parent_key in h_slot_pairs:
                if h_key in heavy_key_set or h_key in all_key_set:
                    continue
                parent_all = all_keys.index(parent_key)
                all_keys.append(h_key)
                all_key_set.add(h_key)
                parent_heavy.append(parent_all)
                heavy_mask.append(False)
                atomic_numbers.append(1)
            if tmpl is not None:
                key_to_idx = {k: i for i, k in enumerate(all_keys)}
                for a, b in tmpl.bonds:
                    n1, n2 = tmpl.atom_names[a], tmpl.atom_names[b]
                    k1 = (chain_id, resseq, n1)
                    k2 = (chain_id, resseq, n2)
                    if k1 in key_to_idx and k2 in key_to_idx:
                        template_bond_keys.append((k1, k2))
            continue

        is_n_term, is_c_term = _terminal_flags(chain_id, resseq, chain_ranges)
        ctx = ProtonationContext(
            res_name=res_name,
            chain_id=chain_id,
            resseq=resseq,
            is_n_terminal=is_n_term,
            is_c_terminal=is_c_term,
            pH=pH,
        )
        ccd_code = resolve_protein_ccd_code(ctx)
        tmpl = cache.get(ccd_code)
        if tmpl is None:
            tmpl = parse_component_template(
                cache.ccd_cif_path,
                ccd_code,
                keep_hydrogens=True,
            )
        if tmpl is None:
            logger.warning(
                "CCD template missing for residue %s:%d %s (code=%s); "
                "no protein H slots added for this residue.",
                chain_id,
                resseq,
                res_name,
                ccd_code,
            )
            continue
        residue_templates[res_key] = tmpl
        h_slot_pairs = _protein_h_from_ccd_template(
            tmpl,
            chain_id=chain_id,
            resseq=resseq,
            heavy_keys_in_res=heavy_in_res,
        )
        h_slot_pairs = [
            (h_key, parent_key)
            for h_key, parent_key in h_slot_pairs
            if not is_amber_excluded_ccd_h_slot(res_name, h_key[2], parent_key[2])
        ]
        for h_key, parent_key in h_slot_pairs:
            if h_key in heavy_key_set or h_key in all_key_set:
                continue
            if parent_key not in all_key_set:
                continue
            parent_all = all_keys.index(parent_key)
            all_keys.append(h_key)
            all_key_set.add(h_key)
            parent_heavy.append(parent_all)
            heavy_mask.append(False)
            atomic_numbers.append(1)

        key_to_idx = {k: i for i, k in enumerate(all_keys)}
        for a, b in tmpl.bonds:
            n1, n2 = tmpl.atom_names[a], tmpl.atom_names[b]
            k1 = (chain_id, resseq, n1)
            k2 = (chain_id, resseq, n2)
            if k1 in key_to_idx and k2 in key_to_idx:
                template_bond_keys.append((k1, k2))

    key_to_all_i = {k: i for i, k in enumerate(all_keys)}
    for i, key in enumerate(all_keys):
        if bool(heavy_mask[i]):
            continue
        slot = slot_by_hkey.get(key)
        if slot is None:
            continue
        parent_all = key_to_all_i.get(slot.parent_heavy_key)
        if parent_all is not None:
            parent_heavy[i] = parent_all

    _assign_ligand_structure_h_parents(
        all_keys=all_keys,
        heavy_mask=heavy_mask,
        parent_heavy=parent_heavy,
        heavy_keys=heavy_keys,
        structure_z=structure_z,
        batch_z=batch_z,
        reference_coords_angstrom=reference_coords_angstrom,
        residue_names=residue_names,
    )

    heavy_mask_arr = np.asarray(heavy_mask, dtype=bool)
    atomic_numbers_arr = np.asarray(atomic_numbers, dtype=np.int64)

    for heavy_i, hkey in enumerate(heavy_keys):
        bz = int(batch_z[heavy_i]) if batch_z is not None else None
        z_slot = _resolve_heavy_atomic_number(
            heavy_key=hkey,
            structure_z=int(structure_z[heavy_i]),
            batch_z=bz,
        )
        if z_slot <= 1:
            continue
        all_i = heavy_to_all[heavy_i]
        z_inv = int(atomic_numbers_arr[all_i])
        if z_inv <= 0:
            raise ValueError(
                f"All-atom inventory: heavy atom {hkey!r} has invalid Z={z_inv}."
            )

    openmm_order = np.full(len(all_keys), -1, dtype=np.int64)
    bonds = _all_atom_bonds_from_structure_and_parents(
        structure=structure,
        heavy_to_all=np.asarray(heavy_to_all, dtype=np.int64),
        parent_heavy=np.asarray(parent_heavy, dtype=np.int64),
        key_to_all=key_to_all_i,
        openmm_bond_keys=template_bond_keys,
    )
    topo = AllAtomTopology(
        atom_keys=tuple(all_keys),
        atomic_numbers=atomic_numbers_arr,
        heavy_atom_mask=heavy_mask_arr,
        parent_heavy_index=np.asarray(parent_heavy, dtype=np.int64),
        heavy_to_all_index=np.asarray(heavy_to_all, dtype=np.int64),
        openmm_atom_order=openmm_order,
        bonds=bonds,
        residue_names=dict(residue_names),
        chain_mol_types=chain_mol_types_from_structure(structure),
    )
    if batch is not None:
        validate_heavy_inventory(structure, batch, topo)

    if strict_validate:
        validate_all_atom_build(
            topo,
            None,
            cache=cache,
            residue_templates=residue_templates,
            strict=True,
        )

    logger.info(
        "CCD all-atom topology: n_heavy=%d n_h=%d n_all=%d (pH=%.1f, policy=%s)",
        topo.n_heavy,
        topo.n_h,
        topo.n_all,
        pH,
        PROTONATION_POLICY_ID,
    )
    return topo


__all__ = ["build_all_atom_topology_ccd"]
