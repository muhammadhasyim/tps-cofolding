"""RDKit-based ligand hydrogen inventory for all-atom Boltz diffusion.

RDKit ``AddHs`` is the authoritative source for ligand-H **counts**, parent-heavy
bonds, and deterministic atom names.  OpenFF/GAFF explicit-H counts are optionally
cross-checked when an AMBER+GAFF teacher is active.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from tps_cofolding.io.all_atom_topology import (
    _is_ligand_residue_name,
    _resolve_heavy_atomic_number,
    _residue_name_by_chain_resseq,
    boltz_atom_keys_from_structure,
    boltz_atom_z_from_structure,
)

logger = logging.getLogger(__name__)


def _filter_ligand_heavy_entries(
    heavy_entries: list[tuple[int, tuple[str, int, str]]],
    structure_z: np.ndarray,
    *,
    batch_z: np.ndarray | None = None,
) -> list[tuple[int, tuple[str, int, str]]]:
    """Keep only true heavy-atom Boltz slots (exclude H already in all-atom structures)."""
    out: list[tuple[int, tuple[str, int, str]]] = []
    for hi, key in heavy_entries:
        bz = int(batch_z[hi]) if batch_z is not None and hi < len(batch_z) else None
        z = _resolve_heavy_atomic_number(
            heavy_key=key,
            structure_z=int(structure_z[hi]),
            batch_z=bz,
        )
        if z > 1:
            out.append((hi, key))
    return out


@dataclass(frozen=True)
class LigandHSlot:
    """One ligand-H slot keyed to a Boltz parent heavy atom."""

    key: tuple[str, int, str]
    parent_heavy_key: tuple[str, int, str]
    parent_heavy_index: int


def _assign_ligand_h_name(
    parent_atom_name: str,
    h_index_on_parent: int,
    used: set[str],
) -> str:
    """Return a unique PDB atom name (max 4 chars) for one ligand H."""
    parent = parent_atom_name.strip().upper()
    candidates = [
        f"H{parent}"[:4],
        f"H{h_index_on_parent}{parent}"[:4],
        f"H{parent}{h_index_on_parent}"[:4],
    ]
    for cand in candidates:
        if cand and cand not in used:
            used.add(cand)
            return cand
    for n in range(1, 100):
        cand = f"H{n}"[:4]
        if cand not in used:
            used.add(cand)
            return cand
    raise RuntimeError(f"could not assign unique ligand H name for parent {parent!r}")


def _ligand_heavy_groups(
    heavy_keys: list[tuple[str, int, str]],
    residue_names: dict[tuple[str, int], str],
) -> dict[tuple[str, int], list[tuple[int, tuple[str, int, str]]]]:
    """Group Boltz heavy slots by ligand (chain, resseq)."""
    groups: dict[tuple[str, int], list[tuple[int, tuple[str, int, str]]]] = defaultdict(list)
    for hi, key in enumerate(heavy_keys):
        res_name = residue_names.get((key[0], key[1]), "")
        if _is_ligand_residue_name(res_name):
            groups[(key[0], key[1])].append((hi, key))
    return dict(groups)


def _count_explicit_h_openff(smiles: str) -> int | None:
    """Return explicit H count from OpenFF Molecule, or None if unavailable."""
    try:
        from openff.toolkit import Molecule as OFFMolecule  # noqa: PLC0415
    except ImportError:
        return None
    try:
        off = OFFMolecule.from_smiles(smiles, allow_undefined_stereo=True)
    except Exception:
        return None
    n_heavy = sum(1 for a in off.atoms if a.atomic_number > 1)
    n_all = off.n_atoms
    return int(n_all - n_heavy)


def _embed_rdkit_ligand_h(
    smiles: str,
    heavy_positions_ang: np.ndarray,
    heavy_z: np.ndarray,
    *,
    boltz_atom_names: Sequence[str] | None = None,
    ccd_code: str | None = None,
    mol_dirs: Path | str | Sequence[Any] | None = None,
) -> Any:
    """Return RDKit mol with H, heavy coords constrained to *heavy_positions_ang*."""
    from tps_cofolding.io.ccd_ligand_mol import prepare_ligand_h_mol

    if boltz_atom_names is None:
        boltz_atom_names = [f"A{i}" for i in range(heavy_positions_ang.shape[0])]

    rdmol_h, pdb_to_rk, heavy_rk_idx = prepare_ligand_h_mol(
        heavy_positions_ang=heavy_positions_ang,
        heavy_z=heavy_z,
        boltz_atom_names=boltz_atom_names,
        smiles=smiles,
        ccd_code=ccd_code,
        mol_dirs=mol_dirs,
    )
    return rdmol_h, pdb_to_rk, heavy_rk_idx


def _resolve_mol_dirs(mol_dirs: Path | str | Sequence[Any] | None) -> Any:
    """Return mol_dirs, falling back to ``$BOLTZ_CACHE/mols`` when unset."""
    if mol_dirs is not None:
        return mol_dirs
    import os
    from pathlib import Path

    cache = os.environ.get("BOLTZ_CACHE")
    if cache:
        m = Path(cache) / "mols"
        if m.is_dir():
            return (m,)
    return None


def enumerate_ligand_h_slots(
    *,
    structure: Any,
    heavy_keys: list[tuple[str, int, str]] | None = None,
    reference_coords_angstrom: np.ndarray,
    mol_dirs: Path | str | Sequence[Any] | None = None,
    validate_gaff_ligand_h: bool = False,
    batch: Any | None = None,
) -> list[LigandHSlot]:
    """Enumerate ligand-H slots from RDKit AddHs keyed to Boltz heavy parents."""
    from tps_cofolding.physics.openmm.cv import ligand_smiles_dict_for_boltz_structure

    if heavy_keys is None:
        heavy_keys = boltz_atom_keys_from_structure(structure)
    residue_names = _residue_name_by_chain_resseq(structure)
    groups = _ligand_heavy_groups(heavy_keys, residue_names)
    if not groups:
        return []

    mol_dirs = _resolve_mol_dirs(mol_dirs)
    ligand_smiles = ligand_smiles_dict_for_boltz_structure(structure, mol_dirs)
    from tps_cofolding.physics.openmm.cv import ligand_ccd_dict_for_boltz_structure

    ligand_ccd = ligand_ccd_dict_for_boltz_structure(structure, mol_dirs)
    if not ligand_smiles:
        logger.warning(
            "Ligand heavy atoms present (%d residue group(s)) but no CCD SMILES found; "
            "skipping ligand-H inventory (provide mol_dirs / BOLTZ_CACHE).",
            len(groups),
        )
        return []

    structure_z = boltz_atom_z_from_structure(structure)
    from tps_cofolding.io.all_atom_topology import _heavy_atomic_numbers_from_batch

    batch_z = _heavy_atomic_numbers_from_batch(batch, len(structure_z))
    slots: list[LigandHSlot] = []

    for (chain_id, resseq), heavy_entries in sorted(groups.items()):
        if chain_id not in ligand_smiles:
            logger.warning(
                "No SMILES for ligand chain %r resseq=%d; skipping ligand H inventory.",
                chain_id,
                resseq,
            )
            continue
        smiles = ligand_smiles[chain_id]
        ccd_code = ligand_ccd.get(chain_id)
        heavy_entries = sorted(heavy_entries, key=lambda x: x[0])
        # All-atom Boltz structures may already include ligand H in the walk order;
        # RDKit matching expects heavy-atom slots only.
        heavy_entries = _filter_ligand_heavy_entries(
            heavy_entries,
            structure_z,
            batch_z=batch_z,
        )
        if not heavy_entries:
            continue
        hi_list = [e[0] for e in heavy_entries]
        keys_list = [e[1] for e in heavy_entries]
        boltz_atom_names = [k[2] for k in keys_list]
        coords = np.asarray(
            [reference_coords_angstrom[hi] for hi in hi_list],
            dtype=np.float64,
        )
        z_arr = np.asarray(
            [
                _resolve_heavy_atomic_number(
                    heavy_key=keys_list[i],
                    structure_z=int(structure_z[hi_list[i]]),
                    batch_z=(
                        int(batch_z[hi_list[i]])
                        if batch_z is not None
                        else None
                    ),
                )
                for i in range(len(hi_list))
            ],
            dtype=np.int64,
        )

        rdmol_h, pdb_to_rk, heavy_rk_idx = _embed_rdkit_ligand_h(
            smiles,
            coords,
            z_arr,
            boltz_atom_names=boltz_atom_names,
            ccd_code=ccd_code,
            mol_dirs=mol_dirs,
        )
        rk_to_pdb = {rk: pdb for pdb, rk in pdb_to_rk.items()}

        n_h_rdkit = sum(1 for a in rdmol_h.GetAtoms() if a.GetAtomicNum() == 1)
        if validate_gaff_ligand_h:
            n_h_openff = _count_explicit_h_openff(smiles)
            if n_h_openff is not None and n_h_openff != n_h_rdkit:
                raise ValueError(
                    f"Ligand H count mismatch on chain {chain_id!r} resseq={resseq}: "
                    f"RDKit AddHs={n_h_rdkit}, OpenFF explicit H={n_h_openff}. "
                    "Check SMILES/protonation or disable validate_gaff_ligand_h for MLIP-only."
                )

        used_names: set[str] = set()
        parent_h_count: dict[tuple[str, int, str], int] = defaultdict(int)

        rk_idx_set = set(heavy_rk_idx)
        for rk_atom in rdmol_h.GetAtoms():
            if rk_atom.GetAtomicNum() != 1:
                continue
            rk_idx = rk_atom.GetIdx()
            parent_rk: int | None = None
            for bond in rk_atom.GetBonds():
                nbr = bond.GetOtherAtom(rk_atom)
                if nbr.GetIdx() in rk_idx_set:
                    parent_rk = nbr.GetIdx()
                    break
            if parent_rk is None:
                continue
            pdb_i = rk_to_pdb.get(parent_rk)
            if pdb_i is None:
                continue
            parent_key = keys_list[pdb_i]
            parent_hi = hi_list[pdb_i]
            h_on_parent = parent_h_count[parent_key]
            h_name = _assign_ligand_h_name(parent_key[2], h_on_parent, used_names)
            parent_h_count[parent_key] += 1
            h_key = (chain_id, resseq, h_name)
            slots.append(
                LigandHSlot(
                    key=h_key,
                    parent_heavy_key=parent_key,
                    parent_heavy_index=parent_hi,
                )
            )

        logger.debug(
            "Ligand H inventory chain=%r resseq=%d: %d H slot(s) from RDKit AddHs.",
            chain_id,
            resseq,
            sum(1 for s in slots if s.key[0] == chain_id and s.key[1] == resseq),
        )

    return slots


def ligand_h_by_parent_key(
    slots: list[LigandHSlot],
) -> dict[tuple[str, int, str], list[tuple[str, int, str]]]:
    """Map parent heavy key -> ordered ligand-H atom keys."""
    out: dict[tuple[str, int, str], list[tuple[str, int, str]]] = defaultdict(list)
    for slot in slots:
        out[slot.parent_heavy_key].append(slot.key)
    return dict(out)


def ligand_h_names_by_parent_from_topology(
    topo: Any,
    residue_names: dict[tuple[str, int], str],
) -> dict[tuple[str, int, str], list[str]]:
    """Extract inventory ligand-H names grouped by parent heavy key."""
    by_parent: dict[tuple[str, int, str], list[str]] = defaultdict(list)
    for i, key in enumerate(topo.atom_keys):
        if bool(topo.heavy_atom_mask[i]):
            continue
        res_name = residue_names.get((key[0], key[1]), "")
        if not _is_ligand_residue_name(res_name):
            continue
        parent_i = int(topo.parent_heavy_index[i])
        if parent_i < 0:
            continue
        parent_key = topo.atom_keys[parent_i]
        by_parent[parent_key].append(key[2])
    return dict(by_parent)


def rdkit_ligand_h_coords_by_key(
    *,
    structure: Any,
    reference_coords_angstrom: np.ndarray,
    all_atom_topology: Any,
    mol_dirs: Path | str | Sequence[Any] | None = None,
) -> dict[tuple[str, int, str], list[float]]:
    """Place ligand-H coords via RDKit constrained embed; keys match inventory."""
    from tps_cofolding.physics.openmm.cv import ligand_smiles_dict_for_boltz_structure

    residue_names = _residue_name_by_chain_resseq(structure)
    heavy_keys = boltz_atom_keys_from_structure(structure)
    slots = enumerate_ligand_h_slots(
        structure=structure,
        heavy_keys=heavy_keys,
        reference_coords_angstrom=reference_coords_angstrom,
        mol_dirs=mol_dirs,
        validate_gaff_ligand_h=False,
    )
    if not slots:
        return {}

    ligand_smiles = ligand_smiles_dict_for_boltz_structure(structure, mol_dirs)
    from tps_cofolding.physics.openmm.cv import ligand_ccd_dict_for_boltz_structure

    ligand_ccd = ligand_ccd_dict_for_boltz_structure(structure, mol_dirs)
    groups = _ligand_heavy_groups(heavy_keys, residue_names)
    structure_z = boltz_atom_z_from_structure(structure)
    slot_by_key = {slot.key: slot for slot in slots}
    out: dict[tuple[str, int, str], list[float]] = {}

    for (chain_id, resseq), heavy_entries in sorted(groups.items()):
        if chain_id not in ligand_smiles:
            continue
        heavy_entries = sorted(heavy_entries, key=lambda x: x[0])
        heavy_entries = _filter_ligand_heavy_entries(heavy_entries, structure_z)
        if not heavy_entries:
            continue
        hi_list = [e[0] for e in heavy_entries]
        keys_list = [e[1] for e in heavy_entries]
        boltz_atom_names = [k[2] for k in keys_list]
        coords = np.asarray(
            [reference_coords_angstrom[hi] for hi in hi_list],
            dtype=np.float64,
        )
        z_arr = np.asarray(
            [
                _resolve_heavy_atomic_number(
                    heavy_key=keys_list[i],
                    structure_z=int(structure_z[hi_list[i]]),
                    batch_z=None,
                )
                for i in range(len(hi_list))
            ],
            dtype=np.int64,
        )
        rdmol_h, pdb_to_rk, heavy_rk_idx = _embed_rdkit_ligand_h(
            ligand_smiles[chain_id],
            coords,
            z_arr,
            boltz_atom_names=boltz_atom_names,
            ccd_code=ligand_ccd.get(chain_id),
            mol_dirs=mol_dirs,
        )
        rk_idx_set = set(heavy_rk_idx)
        conf = rdmol_h.GetConformer()
        rk_to_pdb = {rk: pdb for pdb, rk in pdb_to_rk.items()}
        used_names: set[str] = set()
        parent_h_count: dict[tuple[str, int, str], int] = defaultdict(int)

        for rk_atom in rdmol_h.GetAtoms():
            if rk_atom.GetAtomicNum() != 1:
                continue
            parent_rk: int | None = None
            for bond in rk_atom.GetBonds():
                nbr = bond.GetOtherAtom(rk_atom)
                if nbr.GetIdx() in rk_idx_set:
                    parent_rk = nbr.GetIdx()
                    break
            if parent_rk is None:
                continue
            pdb_i = rk_to_pdb.get(parent_rk)
            if pdb_i is None:
                continue
            parent_key = keys_list[pdb_i]
            h_on_parent = parent_h_count[parent_key]
            h_name = _assign_ligand_h_name(parent_key[2], h_on_parent, used_names)
            parent_h_count[parent_key] += 1
            h_key = (chain_id, resseq, h_name)
            slot = slot_by_key.get(h_key)
            if slot is None:
                continue
            pos = conf.GetAtomPosition(rk_atom.GetIdx())
            out[slot.key] = [float(pos.x), float(pos.y), float(pos.z)]

    return out


def resolve_mol_dirs_for_bundle(bundle: Any) -> tuple[Any, ...] | None:
    """Return molecule search dirs from bundle processed_dir and Boltz cache."""
    from tps_cofolding.data.prep.prep_common import default_boltz_cache

    dirs: list[Path] = []
    processed = getattr(bundle, "processed_dir", None)
    if processed is not None:
        m = Path(processed) / "mols"
        if m.is_dir():
            dirs.append(m)
    cache_root = default_boltz_cache()
    m = cache_root / "mols"
    if m.is_dir() and m not in dirs:
        dirs.append(m)
    return tuple(dirs) if dirs else None


__all__ = [
    "LigandHSlot",
    "enumerate_ligand_h_slots",
    "ligand_h_by_parent_key",
    "ligand_h_names_by_parent_from_topology",
    "rdkit_ligand_h_coords_by_key",
    "resolve_mol_dirs_for_bundle",
]
