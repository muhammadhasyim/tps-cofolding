"""Holo-complete native X_1* mapping (protein + ligand + bundle-keyed H).

Maps experimental structure coordinates onto the bundle's authoritative
:class:`~tps_cofolding.io.all_atom_topology.AllAtomTopology` inventory without
rebuilding a fresh OpenMM topology (which can diverge in H count).
"""

from __future__ import annotations

import difflib
import io
import logging
import re
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from tps_cofolding.io.all_atom_topology import (
    AllAtomTopology,
    _is_ligand_residue_name,
    _residue_name_by_chain_resseq,
)
from tps_cofolding.io.atom_naming import (
    heavy_atom_name_aliases,
    hydrogen_name_aliases,
    is_hydrogen_atom_name,
)
from tps_cofolding.training.bm_target_pdb import STANDARD_PROTEIN_RESIDUES

logger = logging.getLogger(__name__)

X1_CACHE_VERSION = "holo-v17"
_MAX_HOLO_MISSING_FRAC = 0.20
_WATER_RESIDUES = frozenset({"HOH", "WAT", "DOD", "H2O"})
_AMBER_PROTEIN_CAP_RESIDUES = frozenset({"ACE", "NME", "NHE", "NH2"})


def _is_protein_openmm_h_residue(res_name: str) -> bool:
    """Return True for residues in the OpenMM protein ``addHydrogens`` skeleton."""
    name = res_name.strip().upper()
    if name in _WATER_RESIDUES:
        return False
    return name in STANDARD_PROTEIN_RESIDUES or name in _AMBER_PROTEIN_CAP_RESIDUES


def _record_field(record: Any, name: str, default: Any = None) -> Any:
    """Read a field from a numpy structured record or mapping."""
    if hasattr(record, "get"):
        return record.get(name, default)
    try:
        if name in getattr(record, "dtype", {}).names or name in record.dtype.names:
            return record[name]
    except (TypeError, ValueError, KeyError):
        pass
    return default


_ATOMIC_Z_BY_SYMBOL: dict[str, int] = {
    "H": 1,
    "C": 6,
    "N": 7,
    "O": 8,
    "F": 9,
    "P": 15,
    "S": 16,
    "CL": 17,
    "BR": 35,
    "I": 53,
}


def _element_from_atom_name(atom_name: str) -> str:
    """Best-effort element symbol from atom name (e.g. ``C1`` → ``C``, ``CL22`` → ``CL``)."""
    stripped = atom_name.strip().upper().lstrip("0123456789")
    if not stripped:
        return ""
    # PDB/Boltz often encode two-letter elements without separators (CL22, BR1).
    if len(stripped) >= 2 and stripped[:2] in _ATOMIC_Z_BY_SYMBOL:
        return stripped[:2]
    m = re.match(r"([A-Z][a-z]?)", stripped)
    return m.group(1).upper() if m else ""


def _atomic_number_from_atom_name(atom_name: str) -> int:
    sym = _element_from_atom_name(atom_name)
    return _ATOMIC_Z_BY_SYMBOL.get(sym, 0)


def _inventory_keys_from_structure(
    structure: Any,
) -> list[tuple[str, int, str, str, bool]]:
    """Walk Boltz topo; return (chain, resseq, res_name, atom_name, is_polymer)."""
    keys: list[tuple[str, int, str, str, bool]] = []
    for chain in structure.chains:
        chain_name = chain["name"]
        if isinstance(chain_name, bytes):
            chain_name = chain_name.decode()
        chain_name = str(chain_name).strip() or "A"

        mol_type = _record_field(chain, "mol_type", b"")
        if isinstance(mol_type, bytes):
            mol_type = mol_type.decode()
        mol_type = str(mol_type).strip().lower()
        is_polymer = mol_type in ("protein", "dna", "rna", "")

        res_start = int(chain["res_idx"])
        res_end = res_start + int(chain["res_num"])
        for ri in range(res_start, res_end):
            residue = structure.residues[ri]
            resseq = int(residue["res_idx"]) + 1
            res_name_raw = _record_field(residue, "name", b"")
            if isinstance(res_name_raw, bytes):
                res_name_raw = res_name_raw.decode()
            res_name = str(res_name_raw).strip().upper()

            atom_start = int(residue["atom_idx"])
            atom_end = atom_start + int(residue["atom_num"])
            for ai in range(atom_start, atom_end):
                atom = structure.atoms[ai]
                aname = atom["name"]
                if isinstance(aname, bytes):
                    aname = aname.decode()
                aname = str(aname).strip().upper()
                keys.append((chain_name, resseq, res_name, aname, is_polymer))
    return keys


def parse_pdb_holo_records(
    pdb_path: Path,
    *,
    pdb_text: str | None = None,
) -> dict[tuple[str, int, str, str], list[float]]:
    """Parse ATOM/HETATM records keyed by (chain, resseq, resname, atom_name)."""
    from tps_cofolding.training.bm_target_pdb import _pdb_text_lines

    coords: dict[tuple[str, int, str, str], list[float]] = {}
    in_model = False
    model_seen = False
    model_done = False

    for line in _pdb_text_lines(pdb_path, pdb_text=pdb_text):
        rec = line[:6].strip()
        if rec == "MODEL":
            if model_seen:
                model_done = True
            model_seen = True
            in_model = True
            continue
        if rec == "ENDMDL":
            if in_model:
                in_model = False
                model_done = True
            continue
        if model_done:
            break
        if model_seen and not in_model:
            continue
        if rec not in ("ATOM", "HETATM"):
            continue

        resname = line[17:20].strip().upper()
        if resname in _WATER_RESIDUES:
            continue
        atom_name = line[12:16].strip().upper()
        chain_id = line[21:22].strip() or "A"
        try:
            resseq = int(line[22:26])
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
        except ValueError:
            continue

        is_protein = resname in STANDARD_PROTEIN_RESIDUES
        is_ligand = _is_ligand_residue_name(resname)
        if not is_protein and not is_ligand:
            continue

        key = (chain_id, resseq, resname, atom_name)
        if key not in coords:
            coords[key] = [x, y, z]
    return coords


def _build_lookup_protein(
    holo_coords: dict[tuple[str, int, str, str], list[float]],
) -> dict[tuple[str, int, str], list[float]]:
    return {
        (chain, res_id, aname): xyz
        for (chain, res_id, _res_name, aname), xyz in holo_coords.items()
    }


def _align_holo_to_inventory(
    inv_keys: list[tuple[str, int, str, str, bool]],
    holo_coords: dict[tuple[str, int, str, str], list[float]],
) -> dict[tuple[str, int], tuple[str, int]]:
    """Compute a per-chain inventory_resseq -> holo_resseq alignment map.

    PDBFixer can insert N-terminal caps (ACE, NME) or model missing residues,
    shifting holo residue numbering away from the Boltz bundle inventory.
    This function aligns the two residue-name sequences using
    ``difflib.SequenceMatcher`` (no external deps) so that each inventory
    residue is mapped to the correct holo residue regardless of constant or
    gapped offsets.

    Returns
    -------
    dict mapping ``(chain, inv_resseq) -> (chain, holo_resseq)`` for every
    aligned polymer residue.  Residues with no holo match (insertions, caps)
    are omitted, so lookups that return ``None`` naturally fall through to
    zero-fill / missing-atom logic.

    Note: ``is_polymer`` from ``_inventory_keys_from_structure`` may be
    unreliable when the Boltz ``mol_type`` field is a numeric enum rather than
    a string.  We therefore identify polymer residues by residue-name
    membership in ``STANDARD_PROTEIN_RESIDUES`` for both the inventory and
    holo sequences.
    """
    from tps_cofolding.training.bm_target_pdb import STANDARD_PROTEIN_RESIDUES  # noqa: PLC0415

    # Build per-chain ordered (resseq, resname) for inventory.
    # Polymer residues are identified by resname membership, not is_polymer,
    # because the Boltz mol_type enum may not decode correctly as a string.
    inv_chain_res: dict[str, list[tuple[int, str]]] = {}
    seen_inv: set[tuple[str, int]] = set()
    for chain, resseq, resname, _aname, _is_polymer in inv_keys:
        if resname not in STANDARD_PROTEIN_RESIDUES:
            continue
        key = (chain, resseq)
        if key in seen_inv:
            continue
        seen_inv.add(key)
        inv_chain_res.setdefault(chain, []).append((resseq, resname))

    # Build per-chain ordered (resseq, resname) for holo (polymer residues only)
    holo_chain_res: dict[str, list[tuple[int, str]]] = {}
    seen_holo: set[tuple[str, int]] = set()
    for (chain, resseq, resname, _aname) in holo_coords:
        if resname not in STANDARD_PROTEIN_RESIDUES:
            continue
        key = (chain, resseq)
        if key in seen_holo:
            continue
        seen_holo.add(key)
        holo_chain_res.setdefault(chain, []).append((resseq, resname))

    # Sort both by resseq
    for chain in inv_chain_res:
        inv_chain_res[chain].sort(key=lambda t: t[0])
    for chain in holo_chain_res:
        holo_chain_res[chain].sort(key=lambda t: t[0])

    result: dict[tuple[str, int], tuple[str, int]] = {}

    for chain, inv_list in inv_chain_res.items():
        holo_list = holo_chain_res.get(chain, [])
        if not holo_list:
            continue
        inv_names = [rn for _, rn in inv_list]
        holo_names = [rn for _, rn in holo_list]

        # Use SequenceMatcher to align residue-name sequences
        sm = difflib.SequenceMatcher(None, inv_names, holo_names, autojunk=False)
        for op, i1, i2, j1, j2 in sm.get_opcodes():
            if op != "equal":
                continue
            for di in range(i2 - i1):
                inv_resseq = inv_list[i1 + di][0]
                holo_resseq = holo_list[j1 + di][0]
                result[(chain, inv_resseq)] = (chain, holo_resseq)

    return result


def _build_aligned_protein_lookup(
    holo_coords: dict[tuple[str, int, str, str], list[float]],
    inv_to_holo: dict[tuple[str, int], tuple[str, int]],
) -> dict[tuple[str, int, str], list[float]]:
    """Re-key protein coords by **inventory** (chain, resseq, atom_name).

    Caps and holo residues that were not aligned to any inventory residue are
    dropped, ensuring no foreign coordinates contaminate the mapping.
    """
    # Build reverse map: (holo_chain, holo_resseq) -> (inv_chain, inv_resseq)
    holo_to_inv: dict[tuple[str, int], tuple[str, int]] = {
        v: k for k, v in inv_to_holo.items()
    }
    out: dict[tuple[str, int, str], list[float]] = {}
    for (chain, resseq, resname, aname), xyz in holo_coords.items():
        inv_cr = holo_to_inv.get((chain, resseq))
        if inv_cr is None:
            continue
        inv_chain, inv_resseq = inv_cr
        names_to_store = {aname}
        names_to_store.update(heavy_atom_name_aliases(resname, aname))
        if is_hydrogen_atom_name(aname):
            names_to_store.update(hydrogen_name_aliases(aname))
        for store_aname in names_to_store:
            key = (inv_chain, inv_resseq, store_aname)
            if key not in out:
                out[key] = xyz
    return out


def _build_lookup_ligand(
    holo_coords: dict[tuple[str, int, str, str], list[float]],
    res_name: str,
) -> dict[str, list[float]]:
    """Map Boltz/CIF atom name -> holo xyz for one inventory ligand residue name."""
    exact = {
        aname: xyz
        for (_, _rid, rname, aname), xyz in holo_coords.items()
        if rname == res_name
    }
    if exact:
        return exact
    # Boltz SMILES ligands use synthetic names (LIG1) while deposited PDBs use
    # CCD hetero codes (VSI, XK2, …). Pool all hetero heavy atoms on the holo structure.
    pooled: dict[str, list[float]] = {}
    for (_, _rid, rname, aname), xyz in holo_coords.items():
        if not _is_ligand_residue_name(rname):
            continue
        if is_hydrogen_atom_name(aname):
            continue
        if aname not in pooled:
            pooled[aname] = xyz
    return pooled


def _lookup_holo_coord(
    *,
    chain_name: str,
    resseq: int,
    res_name: str,
    aname: str,
    is_polymer: bool,
    aligned_protein_lookup: dict[tuple[str, int, str], list[float]],
    holo_coords: dict[tuple[str, int, str, str], list[float]],
    ligand_lookups: dict[str, dict[str, list[float]]],
) -> list[float] | None:
    # Identify polymer residues by resname membership, not is_polymer.
    # The Boltz mol_type field is a numeric enum and may decode to a non-string
    # value so is_polymer can be unreliable.
    is_poly_by_name = res_name in STANDARD_PROTEIN_RESIDUES
    # Ligand residues must not use the protein alignment map.  Boltz may mark
    # ligand chains with an empty or numeric mol_type that still sets is_polymer.
    if _is_ligand_residue_name(res_name):
        pass
    elif is_polymer or is_poly_by_name:
        xyz = aligned_protein_lookup.get((chain_name, resseq, aname))
        if xyz is not None:
            return xyz
        for alias in heavy_atom_name_aliases(res_name, aname):
            xyz = aligned_protein_lookup.get((chain_name, resseq, alias))
            if xyz is not None:
                return xyz
        if is_hydrogen_atom_name(aname):
            for alias in hydrogen_name_aliases(aname):
                xyz = aligned_protein_lookup.get((chain_name, resseq, alias))
                if xyz is not None:
                    return xyz
        return None

    if res_name not in ligand_lookups:
        ligand_lookups[res_name] = _build_lookup_ligand(holo_coords, res_name)
    lig_lu = ligand_lookups[res_name]
    xyz = lig_lu.get(aname)
    if xyz is not None:
        return xyz
    if is_hydrogen_atom_name(aname):
        for alias in hydrogen_name_aliases(aname):
            xyz = lig_lu.get(alias)
            if xyz is not None:
                return xyz
    return None


def _remap_inventory_ligand_heavy_from_deposited_holo(
    *,
    structure: Any,
    inv_keys: list[tuple[str, int, str, str, bool]],
    holo_coords: dict[tuple[str, int, str, str], list[float]],
    coord_by_key: dict[tuple[str, int, str], list[float]],
    mol_dirs: Any = None,
) -> None:
    """Assign distinct holo heavy coords to Boltz ligand slots (LIG1 vs CCD names)."""
    from collections import defaultdict

    inv_heavy: dict[tuple[str, int], list[str]] = defaultdict(list)
    for chain, resseq, res_name, aname, _ in inv_keys:
        if is_hydrogen_atom_name(aname) or not _is_ligand_residue_name(res_name):
            continue
        inv_heavy[(chain, resseq)].append(aname)

    if not inv_heavy:
        return

    from tps_cofolding.io.ccd_ligand_mol import is_synthetic_lig_ccd_code, prepare_ligand_h_mol
    from tps_cofolding.io.ligand_h_inventory import _resolve_mol_dirs
    from tps_cofolding.physics.openmm.cv import (
        ligand_ccd_dict_for_boltz_structure,
        ligand_smiles_dict_for_boltz_structure,
    )

    resolved_mol_dirs = _resolve_mol_dirs(mol_dirs)
    ligand_smiles = ligand_smiles_dict_for_boltz_structure(structure, resolved_mol_dirs)
    ligand_ccd = ligand_ccd_dict_for_boltz_structure(structure, resolved_mol_dirs)

    for (chain, resseq), boltz_names in inv_heavy.items():
        inv_res_name = next(
            (rn for c, r, rn, _an, _ in inv_keys if c == chain and r == resseq),
            "",
        )
        holo_pool: list[tuple[str, list[float], int]] = []
        for (h_chain, h_resseq, rname, aname), xyz in holo_coords.items():
            if h_chain != chain or h_resseq != resseq:
                continue
            if not _is_ligand_residue_name(rname) or is_hydrogen_atom_name(aname):
                continue
            z = _atomic_number_from_atom_name(aname)
            if z > 1:
                holo_pool.append((aname.upper(), xyz, z))
        if not holo_pool and inv_res_name:
            for (_h_chain, _h_resseq, rname, aname), xyz in holo_coords.items():
                if rname != inv_res_name or is_hydrogen_atom_name(aname):
                    continue
                if not _is_ligand_residue_name(rname):
                    continue
                z = _atomic_number_from_atom_name(aname)
                if z > 1:
                    holo_pool.append((aname.upper(), xyz, z))
        if not holo_pool:
            continue

        holo_names = [entry[0] for entry in holo_pool]
        holo_pos = np.asarray([entry[1] for entry in holo_pool], dtype=np.float64)
        holo_z = np.asarray([entry[2] for entry in holo_pool], dtype=np.int64)

        if len(boltz_names) != len(holo_pool):
            logger.warning(
                "Ligand heavy remap [%s]: inventory=%d holo=%d on chain %s res %d",
                chain,
                len(boltz_names),
                len(holo_pool),
                chain,
                resseq,
            )
            continue
        smiles = ligand_smiles.get(chain)
        ccd = ligand_ccd.get(chain)
        ccd_arg = (
            str(ccd).strip().upper()
            if ccd and not is_synthetic_lig_ccd_code(str(ccd))
            else None
        )
        if smiles is None and ccd_arg is None:
            logger.warning(
                "Ligand heavy remap: no SMILES/CCD for chain %s; skipping.", chain
            )
            continue

        def _pdb_to_rk(names: list[str]) -> dict[int, int]:
            _, mapping, _ = prepare_ligand_h_mol(
                heavy_positions_ang=holo_pos,
                heavy_z=holo_z,
                boltz_atom_names=names,
                smiles=smiles,
                ccd_code=ccd_arg,
                mol_dirs=resolved_mol_dirs,
            )
            return mapping

        try:
            holo_to_rk = _pdb_to_rk(holo_names)
            boltz_to_rk = _pdb_to_rk(boltz_names)
        except ValueError as exc:
            logger.warning(
                "Ligand heavy remap failed for %s:%d: %s", chain, resseq, exc
            )
            continue

        rk_to_holo = {rk: hi for hi, rk in holo_to_rk.items()}
        for bi, bname in enumerate(boltz_names):
            rk = boltz_to_rk.get(bi)
            if rk is None:
                continue
            hi = rk_to_holo.get(rk)
            if hi is None:
                continue
            coord_by_key[(chain, resseq, bname)] = list(holo_pos[hi])


def _build_lookup_ligand_h(
    holo_coords: dict[tuple[str, int, str, str], list[float]],
    *,
    res_name: str | None = None,
) -> dict[tuple[str, int, str], list[float]]:
    """Map (chain, resseq, atom_name) -> xyz for ligand hydrogens in holo PDB."""
    out: dict[tuple[str, int, str], list[float]] = {}
    for (chain, res_id, rname, aname), xyz in holo_coords.items():
        if res_name is not None and rname != res_name:
            continue
        if not _is_ligand_residue_name(rname):
            continue
        if not is_hydrogen_atom_name(aname):
            continue
        key = (chain, res_id, aname)
        if key not in out:
            out[key] = xyz
    if out or res_name is None:
        return out
    # Holo ligand may sit on a different chain/resseq than Boltz inventory (e.g. A:352 vs B:1).
    for (chain, res_id, rname, aname), xyz in holo_coords.items():
        if rname != res_name:
            continue
        if not is_hydrogen_atom_name(aname):
            continue
        key = (chain, res_id, aname)
        if key not in out:
            out[key] = xyz
    return out


def _fill_ligand_h_coords(
    *,
    structure: Any,
    all_atom_topology: AllAtomTopology,
    coord_by_key: dict[tuple[str, int, str], list[float]],
    heavy_np: np.ndarray,
    holo_coords: dict[tuple[str, int, str, str], list[float]] | None = None,
    mol_dirs: Any = None,
    use_rdkit_fallback: bool = True,
) -> None:
    """Fill ligand-H slots: deposited holo H first, then optional RDKit embed fallback."""
    from tps_cofolding.io.ligand_h_inventory import rdkit_ligand_h_coords_by_key

    residue_names = _residue_name_by_chain_resseq(structure)
    ligand_h_by_res: dict[str, dict[tuple[str, int, str], list[float]]] = {}

    for i, key in enumerate(all_atom_topology.atom_keys):
        if bool(all_atom_topology.heavy_atom_mask[i]):
            continue
        res_name = residue_names.get((key[0], key[1]), "")
        if not _is_ligand_residue_name(res_name):
            continue
        if key in coord_by_key:
            continue
        if res_name not in ligand_h_by_res:
            ligand_h_by_res[res_name] = _build_lookup_ligand_h(
                holo_coords or {}, res_name=res_name
            )
        lig_lu = ligand_h_by_res[res_name]
        if key in lig_lu:
            coord_by_key[key] = lig_lu[key]
            continue
        # Match holo H on alternate chain/resseq by atom name within residue name.
        for (_hc, _hr, aname), xyz in lig_lu.items():
            if aname == key[2]:
                coord_by_key[key] = xyz
                break

    missing_ligand_h = [
        key
        for i, key in enumerate(all_atom_topology.atom_keys)
        if not bool(all_atom_topology.heavy_atom_mask[i])
        and _is_ligand_residue_name(residue_names.get((key[0], key[1]), ""))
        and key not in coord_by_key
    ]
    if missing_ligand_h and use_rdkit_fallback:
        try:
            rdkit_h = rdkit_ligand_h_coords_by_key(
                structure=structure,
                reference_coords_angstrom=heavy_np,
                all_atom_topology=all_atom_topology,
                mol_dirs=mol_dirs,
            )
        except RuntimeError as exc:
            logger.warning(
                "RDKit ligand H embed failed (%s); geometric repair may fill gaps.",
                exc,
            )
            rdkit_h = {}
        for key in missing_ligand_h:
            if key in rdkit_h:
                coord_by_key[key] = rdkit_h[key]


def _norm_chain_id(chain_id: str) -> str:
    return (str(chain_id).strip() or "A")


def _hydrogen_name_aliases(name: str, *, residue_name: str | None = None) -> tuple[str, ...]:
    """Backward-compatible alias for :func:`hydrogen_name_aliases`."""
    return hydrogen_name_aliases(name, residue_name=residue_name)


def _fill_protein_h_from_openmm_modeller(
    modeller: Any,
    all_atom_topology: AllAtomTopology,
    coord_by_key: dict[tuple[str, int, str], list[float]],
    *,
    structure: Any | None = None,
) -> None:
    """Map OpenMM ``addHydrogens`` output onto bundle inventory H slots."""
    pos_ang = np.array(
        [[p.x, p.y, p.z] for p in modeller.positions],
        dtype=np.float64,
    ) * 10.0

    omm_h_by_key: dict[tuple[str, int, str], list[float]] = {}
    for atom in modeller.topology.atoms():
        elem = atom.element.symbol.upper() if atom.element is not None else ""
        if elem != "H":
            continue
        key = (
            _norm_chain_id(atom.residue.chain.id or "A"),
            int(atom.residue.id),
            str(atom.name).strip().upper(),
        )
        omm_h_by_key[key] = list(pos_ang[int(atom.index)])

    residue_names = dict(getattr(all_atom_topology, "residue_names", {}) or {})
    if structure is not None:
        residue_names = {**residue_names, **_residue_name_by_chain_resseq(structure)}

    inv_h_by_parent: dict[tuple[str, int, str], list[tuple[str, int, str]]] = {}
    for i, key in enumerate(all_atom_topology.atom_keys):
        if bool(all_atom_topology.heavy_atom_mask[i]):
            continue
        res_name = residue_names.get((key[0], key[1]), "")
        if _is_ligand_residue_name(res_name):
            continue
        parent_i = int(all_atom_topology.parent_heavy_index[i])
        if parent_i < 0:
            continue
        parent_key = all_atom_topology.atom_keys[parent_i]
        parent_key = (_norm_chain_id(parent_key[0]), parent_key[1], parent_key[2])
        inv_h_by_parent.setdefault(parent_key, []).append(key)

    used_omm_keys: set[tuple[str, int, str]] = set()
    for i, slot_key in enumerate(all_atom_topology.atom_keys):
        if bool(all_atom_topology.heavy_atom_mask[i]):
            continue
        if slot_key in coord_by_key:
            continue
        res_name = residue_names.get((slot_key[0], slot_key[1]), "")
        if _is_ligand_residue_name(res_name):
            continue
        chain_id = _norm_chain_id(slot_key[0])
        resseq = int(slot_key[1])
        slot_name = str(slot_key[2]).strip().upper()
        matched_key: tuple[str, int, str] | None = None
        for alias in _hydrogen_name_aliases(slot_name, residue_name=res_name):
            candidate = (chain_id, resseq, alias)
            if candidate in omm_h_by_key and candidate not in used_omm_keys:
                matched_key = candidate
                break
        if matched_key is not None:
            coord_by_key[slot_key] = omm_h_by_key[matched_key]
            used_omm_keys.add(matched_key)

    for parent_key, inv_slots in inv_h_by_parent.items():
        remaining_slots = [k for k in inv_slots if k not in coord_by_key]
        if not remaining_slots:
            continue
        remaining_omm = [
            (key, xyz)
            for key, xyz in omm_h_by_key.items()
            if key not in used_omm_keys and key[0] == parent_key[0] and key[1] == parent_key[1]
        ]
        parent_inv_xyz = coord_by_key.get(parent_key)
        if parent_inv_xyz is not None and remaining_omm:
            parent_arr = np.asarray(parent_inv_xyz, dtype=np.float64)
            remaining_omm.sort(
                key=lambda item: float(np.linalg.norm(np.asarray(item[1], dtype=np.float64) - parent_arr)),
            )
        for slot_key, (omm_key, xyz) in zip(remaining_slots, remaining_omm, strict=False):
            if slot_key in coord_by_key:
                continue
            coord_by_key[slot_key] = xyz
            used_omm_keys.add(omm_key)


def _fill_protein_h_slots_from_openmm(
    all_atom_topology: AllAtomTopology,
    coord_by_key: dict[tuple[str, int, str], list[float]],
    omm_h: dict[tuple[str, int, str], list[float]],
    *,
    inv_keys: list[tuple[str, int, str, str, bool]] | None = None,
) -> None:
    """Merge OpenMM-placed protein H into *coord_by_key* without overwriting holo H."""
    ligand_h_keys: set[tuple[str, int, str]] = set()
    if inv_keys is not None:
        for chain, resseq, res_name, aname, _is_poly in inv_keys:
            if is_hydrogen_atom_name(aname) and _is_ligand_residue_name(res_name):
                ligand_h_keys.add((chain, resseq, aname))

    for i, key in enumerate(all_atom_topology.atom_keys):
        if bool(all_atom_topology.heavy_atom_mask[i]):
            continue
        if key in ligand_h_keys:
            continue
        if key not in coord_by_key and key in omm_h:
            coord_by_key[key] = omm_h[key]


def _protein_heavy_skeleton_pdb_string(
    all_atom_topology: AllAtomTopology,
    coords_angstrom: np.ndarray,
) -> str:
    """Build protein heavy-atom PDB for OpenMM ``addHydrogens`` (no H, no CONECT)."""
    from tps_cofolding.physics.openmm.boltz_pdb import (
        _element_symbol_from_z,
        _pdb_atom_name,
        _protein_expected_element,
        sanitize_coords_for_pdb,
    )

    n_all = int(all_atom_topology.n_all)
    fc = sanitize_coords_for_pdb(coords_angstrom, n_struct=n_all)
    res_names: dict[tuple[str, int], str] = dict(
        getattr(all_atom_topology, "residue_names", {}) or {},
    )
    lines: list[str] = []
    serial = 0
    for idx, (chain, resseq, atom_name) in enumerate(all_atom_topology.atom_keys):
        if not bool(all_atom_topology.heavy_atom_mask[idx]):
            continue
        res_name = str(res_names.get((str(chain), int(resseq)), "UNK")).strip().upper()
        if not _is_protein_openmm_h_residue(res_name):
            continue
        serial += 1
        z = int(all_atom_topology.atomic_numbers[idx])
        elem = _element_symbol_from_z(z).strip() or str(atom_name).strip()[:1].upper()
        expected = _protein_expected_element(res_name, str(atom_name))
        if expected is not None and expected != elem:
            elem = expected
        resname_field = (res_name[:3] if res_name else "UNK") or "UNK"
        atom_field = _pdb_atom_name(str(atom_name), elem)
        x, y, zc = fc[idx]
        lines.append(
            f"ATOM  {serial:5d} {atom_field} {resname_field:>3} {str(chain or 'A')[:1]:1s}"
            f"{int(resseq):4d}    {x:8.3f}{y:8.3f}{zc:8.3f}"
            f"  1.00  0.00          {elem:>2s}"
        )
    lines.append("END")
    return "\n".join(line.ljust(80) for line in lines) + "\n"


def _pdb_coords_for_all_atom_topology(
    inv_keys: list[tuple[str, int, str, str, bool]],
    structure_coords: np.ndarray,
    all_atom_topology: AllAtomTopology,
) -> np.ndarray:
    """Map structure-walk coordinates onto bundle all-atom inventory order."""
    key_to_xyz: dict[tuple[str, int, str], np.ndarray] = {}
    for i, (chain, resseq, _res_name, aname, _is_poly) in enumerate(inv_keys):
        key = (
            _norm_chain_id(chain),
            int(resseq),
            str(aname).strip().upper(),
        )
        key_to_xyz[key] = np.asarray(structure_coords[i], dtype=np.float64)

    n_all = int(all_atom_topology.n_all)
    out = np.zeros((n_all, 3), dtype=np.float64)
    for j, key in enumerate(all_atom_topology.atom_keys):
        norm_key = (
            _norm_chain_id(key[0]),
            int(key[1]),
            str(key[2]).strip().upper(),
        )
        if norm_key in key_to_xyz:
            out[j] = key_to_xyz[norm_key]
    return out


def _openmm_h_coords_for_protein(
    structure: Any,
    *,
    protein_heavy_coords: np.ndarray | None = None,
    structure_walk_coords: np.ndarray | None = None,
    all_atom_topology: AllAtomTopology | None = None,
    pH: float = 7.0,
) -> dict[tuple[str, int, str], list[float]]:
    """Return OpenMM-placed protein H coords keyed by (chain, resseq, atom_name).

    Uses Amber ff14SB ``addHydrogens(forcefield)`` (template placement plus
    frozen-heavy minimization), matching the param-bake path in
    :mod:`tps_cofolding.physics.amber.amber_system`.

    When *all_atom_topology* is provided, keys match bundle inventory H slots
    (parent-ordered), not raw OpenMM hydrogen names.
    """
    from tps_cofolding.physics.amber.amber_config import AmberGBConfig
    from tps_cofolding.physics.amber.amber_system import (
        _add_hydrogens_with_geometry_guard,
        _add_missing_c_terminal_oxt_to_pdb,
        _assign_cysteine_variants_in_pdb,
        _assign_disulfide_cyx_variants_in_modeller,
        _amber_forcefield_paths,
        clear_exact_overlaps,
    )
    from tps_cofolding.physics.openmm.boltz_pdb import boltz_coords_to_pdb_string

    import openmm.app as app  # noqa: PLC0415

    n_struct = len(structure.atoms)
    if structure_walk_coords is not None:
        walk = np.asarray(structure_walk_coords, dtype=np.float64)
        if walk.shape[0] != n_struct:
            raise ValueError(
                f"structure_walk_coords rows {walk.shape[0]} != structure atoms {n_struct}"
            )
        pdb_coords = walk
    else:
        if protein_heavy_coords is None:
            raise ValueError(
                "protein_heavy_coords or structure_walk_coords is required."
            )
        inv_keys = _inventory_keys_from_structure(structure)
        hi = 0
        pdb_coords = np.zeros((n_struct, 3), dtype=np.float64)
        for atom_i, (_chain, _resseq, _res_name, aname, _is_polymer) in enumerate(
            inv_keys
        ):
            if is_hydrogen_atom_name(aname):
                continue
            if hi >= int(protein_heavy_coords.shape[0]):
                break
            pdb_coords[atom_i] = protein_heavy_coords[hi]
            hi += 1

    if not np.isfinite(pdb_coords).all():
        logger.warning(
            "OpenMM addHydrogens skipped: non-finite structure coordinates."
        )
        return {}

    inv_keys = _inventory_keys_from_structure(structure)
    heavy_indices = [
        i
        for i, (_chain, _resseq, _res_name, aname, _is_poly) in enumerate(inv_keys)
        if not is_hydrogen_atom_name(aname)
    ]
    n_zero = sum(
        1
        for i in heavy_indices
        if float(np.linalg.norm(pdb_coords[i])) < 1e-6
    )
    if n_zero > 0:
        logger.warning(
            "OpenMM addHydrogens skipped: %d heavy atom(s) at origin "
            "(missing coordinates, zero-filled). Geometric H repair is last resort.",
            n_zero,
        )
        return {}

    pdb_str: str
    if all_atom_topology is not None:
        aa_coords = _pdb_coords_for_all_atom_topology(
            inv_keys, pdb_coords, all_atom_topology,
        )
        heavy_zero = sum(
            1
            for i in range(int(all_atom_topology.n_all))
            if bool(all_atom_topology.heavy_atom_mask[i])
            and float(np.linalg.norm(aa_coords[i])) < 1e-6
        )
        if heavy_zero > 0:
            logger.warning(
                "OpenMM addHydrogens skipped: %d heavy atom(s) at origin "
                "(missing coordinates, zero-filled). Geometric H repair is last resort.",
                heavy_zero,
            )
            return {}
        pdb_str = _protein_heavy_skeleton_pdb_string(all_atom_topology, aa_coords)
    else:
        pdb_str = boltz_coords_to_pdb_string(structure, n_struct, pdb_coords)
    pdb_str = _assign_cysteine_variants_in_pdb(
        _add_missing_c_terminal_oxt_to_pdb(pdb_str)
    )
    pdb = app.PDBFile(io.StringIO(pdb_str))
    modeller = app.Modeller(pdb.topology, pdb.positions)
    if all_atom_topology is None:
        h_atoms = [
            atom
            for atom in modeller.topology.atoms()
            if atom.element is not None and atom.element.symbol.upper() == "H"
        ]
        if h_atoms:
            modeller.delete(h_atoms)
    amber_cfg = AmberGBConfig(all_atom_mode=True)
    ff = app.ForceField(*_amber_forcefield_paths(amber_cfg))
    try:
        clear_exact_overlaps(modeller)
        _add_hydrogens_with_geometry_guard(modeller, ff, pH=pH)
        _assign_disulfide_cyx_variants_in_modeller(modeller)
    except ValueError as exc:
        logger.warning(
            "OpenMM forcefield addHydrogens failed (%s); geometric H repair is last resort.",
            exc,
        )
        return {}

    if all_atom_topology is not None:
        out: dict[tuple[str, int, str], list[float]] = {}
        _fill_protein_h_from_openmm_modeller(
            modeller, all_atom_topology, out, structure=structure,
        )
        return out

    pos_ang = np.array(
        [[p.x, p.y, p.z] for p in modeller.positions],
        dtype=np.float64,
    ) * 10.0

    out = {}
    for atom, xyz in zip(modeller.topology.atoms(), pos_ang, strict=True):
        elem = atom.element.symbol.upper() if atom.element is not None else ""
        if elem == "H":
            chain_id = atom.residue.chain.id or "A"
            resseq = int(atom.residue.id)
            name = str(atom.name).strip().upper()
            out[(chain_id, resseq, name)] = list(xyz)
    return out


def map_heavy_coords_from_holo(
    structure: Any,
    holo_coords: dict[tuple[str, int, str, str], list[float]],
    *,
    target_name: str = "",
) -> tuple[
    np.ndarray,
    int,
    list[tuple[str, int, str, str, bool]],
    dict[tuple[str, int, str], list[float]],
]:
    """Map holo heavy atoms to Boltz heavy-atom order.

    Returns
    -------
    heavy_coords : ndarray, shape (n_heavy, 3)
    n_missing    : int  — number of zero-filled atoms
    inv_keys     : list of (chain, resseq, resname, aname, is_polymer)
    aligned_protein_lookup : dict keyed by (chain, inv_resseq, aname) — the
        residue-name-aligned protein coord map, returned so callers can reuse
        it for the full atom-key build without re-running alignment.
    """
    inv_keys = _inventory_keys_from_structure(structure)
    inv_to_holo = _align_holo_to_inventory(inv_keys, holo_coords)
    aligned_plut = _build_aligned_protein_lookup(holo_coords, inv_to_holo)
    ligand_lookups: dict[str, dict[str, list[float]]] = {}

    # Log alignment coverage for polymer chains.
    # Use resname membership rather than is_polymer (mol_type may be a numeric enum).
    # Count unique (chain, resseq) pairs, not individual atoms.
    from tps_cofolding.training.bm_target_pdb import STANDARD_PROTEIN_RESIDUES as _SPR  # noqa: PLC0415
    n_inv_poly = len({(c, r) for c, r, rn, an, ip in inv_keys if rn in _SPR})
    n_aligned = len(inv_to_holo)
    if n_inv_poly > 0:
        cov = n_aligned / n_inv_poly
        label = f" [{target_name}]" if target_name else ""
        if cov < 0.50:
            raise ValueError(
                f"Holo native mapping{label}: residue-name alignment coverage "
                f"{cov:.1%} ({n_aligned}/{n_inv_poly} polymer residues matched). "
                "PDB structure may not correspond to this target."
            )
        if cov < 0.90:
            logger.warning(
                "Holo native mapping%s: alignment coverage %.1f%% (%d/%d residues).",
                label, 100.0 * cov, n_aligned, n_inv_poly,
            )
        else:
            logger.debug(
                "Holo native mapping%s: alignment coverage %.1f%% (%d/%d residues).",
                label, 100.0 * cov, n_aligned, n_inv_poly,
            )

    heavy_coords: list[list[float]] = []
    n_missing = 0
    for chain_name, resseq, res_name, aname, is_polymer in inv_keys:
        if is_hydrogen_atom_name(aname):
            continue
        xyz = _lookup_holo_coord(
            chain_name=chain_name,
            resseq=resseq,
            res_name=res_name,
            aname=aname,
            is_polymer=is_polymer,
            aligned_protein_lookup=aligned_plut,
            holo_coords=holo_coords,
            ligand_lookups=ligand_lookups,
        )
        if xyz is None:
            n_missing += 1
            heavy_coords.append([0.0, 0.0, 0.0])
        else:
            heavy_coords.append(xyz)

    n_heavy = len(heavy_coords)
    if n_missing > 0:
        frac = n_missing / max(1, n_heavy)
        label = f" [{target_name}]" if target_name else ""
        if frac > _MAX_HOLO_MISSING_FRAC:
            raise ValueError(
                f"Holo native mapping{label}: too many missing heavy atoms "
                f"({n_missing}/{n_heavy} = {frac:.1%}, threshold "
                f"{_MAX_HOLO_MISSING_FRAC:.0%}). "
                "Check structure/PDB alignment or build native X_1* offline via a prep script."
            )
        logger.warning(
            "Holo native mapping%s: %d/%d heavy atoms missing (zero-filled, %.1f%%)",
            label,
            n_missing,
            n_heavy,
            100.0 * frac,
        )
    return np.asarray(heavy_coords, dtype=np.float64), n_missing, inv_keys, aligned_plut


def _golden_angle_direction(slot: int) -> np.ndarray:
    """Unit vector at deterministic golden-angle offset for slot index *slot*."""
    golden = np.pi * (3.0 - np.sqrt(5.0))
    theta = golden * float(slot)
    phi = 0.35 + 0.25 * float(slot % 3)
    d = np.array(
        [np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)],
        dtype=np.float64,
    )
    norm = float(np.linalg.norm(d))
    return d / norm if norm >= 1e-8 else np.array([1.0, 0.0, 0.0], dtype=np.float64)


def _evict_h_clashing_with_heavy(
    all_atom_topology: AllAtomTopology,
    coord_by_key: dict[tuple[str, int, str], list[float]],
    *,
    min_dist_angstrom: float = 0.5,
    only_ligand: bool = False,
) -> int:
    """Remove H coords that clash with non-bonded heavy atoms.

    When OpenMM ``addHydrogens`` places a hydrogen in an impossible position
    (e.g. inside an aromatic ring due to unusual input geometry), the clashing
    H coordinate is removed from *coord_by_key* so that
    ``_repair_coincident_h_coords`` can replace it with a geometrically valid
    position.  Returns the number of H coords evicted.

    When *only_ligand* is True, protein H slots are left untouched (forcefield-
    minimized protein H from OpenMM must not be evicted without refill).
    """
    keys = all_atom_topology.atom_keys
    parents = all_atom_topology.parent_heavy_index
    residue_names: dict[tuple[str, int], str] = dict(
        getattr(all_atom_topology, "residue_names", {}) or {},
    )

    # Collect heavy atom positions keyed by inventory index
    heavy_xyz: list[tuple[int, np.ndarray]] = []
    for i, key in enumerate(keys):
        if not bool(all_atom_topology.heavy_atom_mask[i]):
            continue
        xyz_raw = coord_by_key.get(key)
        if xyz_raw is None:
            continue
        xyz = np.asarray(xyz_raw, dtype=np.float64)
        if not np.isfinite(xyz).all() or np.linalg.norm(xyz) < 1e-6:
            continue
        heavy_xyz.append((i, xyz))

    if not heavy_xyz:
        return 0

    heavy_indices_arr = np.array([i for i, _ in heavy_xyz], dtype=np.int64)
    heavy_pos = np.array([p for _, p in heavy_xyz], dtype=np.float64)

    # Build bonded set per H: parent heavy index
    evicted = 0
    for i, key in enumerate(keys):
        if bool(all_atom_topology.heavy_atom_mask[i]):
            continue
        res_name = str(residue_names.get((key[0], key[1]), "")).strip().upper()
        if only_ligand and not _is_ligand_residue_name(res_name):
            continue
        xyz_raw = coord_by_key.get(key)
        if xyz_raw is None:
            continue
        xyz = np.asarray(xyz_raw, dtype=np.float64)
        if not np.isfinite(xyz).all():
            continue
        parent_i = int(parents[i])

        # Find the local index in heavy_pos that corresponds to parent_i.
        parent_local: int = -1
        if parent_i >= 0:
            matches = np.nonzero(heavy_indices_arr == parent_i)[0]
            if len(matches):
                parent_local = int(matches[0])

        # Compute distances to every heavy atom.
        diffs = heavy_pos - xyz[None, :]
        dists = np.linalg.norm(diffs, axis=1)

        # Skip the bonded parent only when it IS at a physically valid bond
        # distance (> 0.7 Å).  If the topology's parent_heavy_index points to
        # the wrong atom (e.g. an adjacent ring carbon instead of the true
        # bonded atom), the "parent" may itself be within min_dist_angstrom of
        # the H, so we must NOT skip it in that case.
        for local_j in range(len(dists)):
            if local_j == parent_local and float(dists[local_j]) > 0.7:
                continue  # legitimate bonded-parent distance — skip
            if float(dists[local_j]) < min_dist_angstrom:
                del coord_by_key[key]
                evicted += 1
                break

    if evicted:
        logger.warning(
            "Evicted %d H coordinate(s) that clashed with non-bonded heavy atoms "
            "(will be re-placed geometrically).",
            evicted,
        )
    return evicted


def _repair_coincident_h_coords(
    all_atom_topology: AllAtomTopology,
    coord_by_key: dict[tuple[str, int, str], list[float]],
    *,
    min_dist_angstrom: float = 0.5,
    bond_length_angstrom: float = 1.0,
) -> int:
    """Repair or create H slots at origin, coincident with parent, or missing.

    When placing a repaired H the slot counter starts past any siblings that
    already have valid coordinates, so the new H is placed at a golden-angle
    direction that is guaranteed not to overlap with:
    - already-placed H siblings of the same parent, and
    - non-bonded heavy atoms within 2.5 Å of the parent heavy atom.
    """
    repaired = 0
    keys = all_atom_topology.atom_keys
    heavy_mask = all_atom_topology.heavy_atom_mask

    # --- Pre-build caches ---

    # Per parent_key -> list of already-placed H coords (good coords only)
    placed_h_by_parent: dict[tuple[str, int, str], list[np.ndarray]] = {}
    for i, key in enumerate(keys):
        if bool(heavy_mask[i]):
            continue
        parent_i = int(all_atom_topology.parent_heavy_index[i])
        if parent_i < 0:
            continue
        parent_key = keys[parent_i]
        xyz_raw = coord_by_key.get(key)
        if xyz_raw is None:
            continue
        xyz = np.asarray(xyz_raw, dtype=np.float64)
        parent_xyz_raw = coord_by_key.get(parent_key)
        if parent_xyz_raw is None:
            continue
        parent_xyz = np.asarray(parent_xyz_raw, dtype=np.float64)
        if (
            np.isfinite(xyz).all()
            and not np.allclose(xyz, 0.0)
            and float(np.linalg.norm(xyz - parent_xyz)) >= min_dist_angstrom
        ):
            placed_h_by_parent.setdefault(parent_key, []).append(xyz)

    # All heavy atom positions as parallel arrays for fast vectorized distance queries
    heavy_keys_list: list[tuple[str, int, str]] = []
    heavy_pos_list: list[np.ndarray] = []
    for i, key in enumerate(keys):
        if not bool(heavy_mask[i]):
            continue
        xyz_raw = coord_by_key.get(key)
        if xyz_raw is None:
            continue
        xyz = np.asarray(xyz_raw, dtype=np.float64)
        if not np.isfinite(xyz).all() or np.linalg.norm(xyz) < 1e-6:
            continue
        heavy_keys_list.append(key)
        heavy_pos_list.append(xyz)

    heavy_pos_arr: np.ndarray | None = None
    if heavy_pos_list:
        heavy_pos_arr = np.array(heavy_pos_list, dtype=np.float64)

    # Per parent_key -> sorted array of non-bonded nearby heavy atom positions
    nearby_heavy_by_parent: dict[tuple[str, int, str], np.ndarray] = {}

    # sibling_slot tracks the next trial golden-angle index per parent
    sibling_slot: dict[tuple[str, int, str], int] = {}

    for i, key in enumerate(keys):
        if bool(heavy_mask[i]):
            continue
        parent_i = int(all_atom_topology.parent_heavy_index[i])
        if parent_i < 0:
            continue
        parent_key = keys[parent_i]
        parent_xyz_raw = coord_by_key.get(parent_key)
        if parent_xyz_raw is None:
            continue
        parent_xyz = np.asarray(parent_xyz_raw, dtype=np.float64)

        xyz_raw = coord_by_key.get(key)
        xyz = None if xyz_raw is None else np.asarray(xyz_raw, dtype=np.float64)
        needs_repair = (
            xyz is None
            or not np.isfinite(xyz).all()
            or np.allclose(xyz, 0.0)
            or float(np.linalg.norm(xyz - parent_xyz)) < min_dist_angstrom
        )
        if not needs_repair:
            continue

        # Lazily build nearby-heavy cache for this parent (cached across siblings)
        if parent_key not in nearby_heavy_by_parent:
            if heavy_pos_arr is not None:
                diffs = heavy_pos_arr - parent_xyz[None, :]
                dists_to_parent = np.linalg.norm(diffs, axis=1)
                near_mask = (dists_to_parent < 2.5) & (dists_to_parent > 1e-6)
                # Exclude the bonded parent itself (dist ≈ 0)
                nearby_heavy_by_parent[parent_key] = heavy_pos_arr[near_mask]
            else:
                nearby_heavy_by_parent[parent_key] = np.empty((0, 3), dtype=np.float64)

        nearby = nearby_heavy_by_parent[parent_key]
        placed = placed_h_by_parent.get(parent_key, [])

        # Find a slot whose golden-angle direction avoids both H siblings and
        # nearby non-bonded heavy atoms.
        slot = sibling_slot.get(parent_key, 0)
        for _trial in range(slot, slot + 72):
            candidate = parent_xyz + bond_length_angstrom * _golden_angle_direction(_trial)
            ok = all(float(np.linalg.norm(candidate - p)) >= min_dist_angstrom for p in placed)
            if ok and len(nearby):
                cand_arr = candidate[None, :]
                ok = bool(np.all(np.linalg.norm(nearby - cand_arr, axis=1) >= min_dist_angstrom))
            if ok:
                slot = _trial
                break
        else:
            slot = sibling_slot.get(parent_key, 0)

        sibling_slot[parent_key] = slot + 1
        candidate_xyz = (parent_xyz + bond_length_angstrom * _golden_angle_direction(slot)).tolist()
        coord_by_key[key] = candidate_xyz
        placed_h_by_parent.setdefault(parent_key, []).append(
            np.asarray(candidate_xyz, dtype=np.float64)
        )
        repaired += 1

    if repaired:
        logger.warning(
            "Repaired/created %d H coordinate(s) using %.2f Å offset from parent heavy.",
            repaired,
            bond_length_angstrom,
        )
    return repaired


def _repair_close_hh_siblings(
    all_atom_topology: AllAtomTopology,
    coord_by_key: dict[tuple[str, int, str], list[float]],
    *,
    min_hh_dist_angstrom: float = 0.35,
    bond_length_angstrom: float = 1.0,
) -> int:
    """Reposition H atoms involved in non-bonded H–H pairs below *min_hh_dist_angstrom*."""
    from collections import defaultdict

    keys = all_atom_topology.atom_keys
    heavy_mask = all_atom_topology.heavy_atom_mask
    parents = all_atom_topology.parent_heavy_index

    h_indices = [
        i
        for i in range(all_atom_topology.n_all)
        if not bool(heavy_mask[i]) and keys[i] in coord_by_key
    ]
    if len(h_indices) < 2:
        return 0

    by_parent: dict[int, list[int]] = defaultdict(list)
    for hi in h_indices:
        parent_i = int(parents[hi])
        if parent_i >= 0:
            by_parent[parent_i].append(hi)

    def _reposition_h(hi: int, avoid: list[np.ndarray]) -> bool:
        parent_i = int(parents[hi])
        if parent_i < 0:
            return False
        parent_xyz_raw = coord_by_key.get(keys[parent_i])
        if parent_xyz_raw is None:
            return False
        parent_xyz = np.asarray(parent_xyz_raw, dtype=np.float64)
        for trial in range(72):
            candidate = parent_xyz + bond_length_angstrom * _golden_angle_direction(trial)
            if all(
                float(np.linalg.norm(candidate - other)) >= min_hh_dist_angstrom
                for other in avoid
            ):
                coord_by_key[keys[hi]] = candidate.tolist()
                return True
        return False

    repaired = 0

    # First pass: sibling groups (same parent heavy).
    for parent_i, group in by_parent.items():
        if len(group) < 2:
            continue
        placed: list[np.ndarray] = []
        for hi in group:
            xyz = np.asarray(coord_by_key[keys[hi]], dtype=np.float64)
            if all(
                float(np.linalg.norm(xyz - other)) >= min_hh_dist_angstrom
                for other in placed
            ):
                placed.append(xyz)
                continue
            if _reposition_h(hi, placed):
                placed.append(np.asarray(coord_by_key[keys[hi]], dtype=np.float64))
                repaired += 1

    # Second pass: any remaining non-bonded H–H pairs below threshold.
    coords = {
        hi: np.asarray(coord_by_key[keys[hi]], dtype=np.float64) for hi in h_indices
    }
    for a_idx in range(len(h_indices)):
        for b_idx in range(a_idx + 1, len(h_indices)):
            hi = h_indices[a_idx]
            hj = h_indices[b_idx]
            d = float(np.linalg.norm(coords[hi] - coords[hj]))
            if d >= min_hh_dist_angstrom:
                continue
            avoid = [coords[other] for other in h_indices if other != hj]
            if _reposition_h(hj, avoid):
                coords[hj] = np.asarray(coord_by_key[keys[hj]], dtype=np.float64)
                repaired += 1

    if repaired:
        logger.warning(
            "Repaired %d H–H clash(es) (min separation %.2f Å).",
            repaired,
            min_hh_dist_angstrom,
        )
    return repaired


def scatter_coords_on_bundle_topology(
    *,
    all_atom_topology: AllAtomTopology,
    coord_by_key: dict[tuple[str, int, str], list[float]],
    atom_mask: torch.Tensor,
    target_name: str = "",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build ``(x1, mask)`` in bundle atom order from a key→coord map."""
    residue_names = None  # only needed for error messages
    coords_list: list[list[float]] = []
    missing: list[tuple[str, int, str]] = []
    for key in all_atom_topology.atom_keys:
        if key in coord_by_key:
            coords_list.append(list(coord_by_key[key]))
        else:
            missing.append(key)
            coords_list.append([0.0, 0.0, 0.0])

    n_real = all_atom_topology.n_all
    if missing:
        detail = "; ".join(
            f"chain={c} res={r} atom={a}" for c, r, a in missing[:10]
        )
        label = f" [{target_name}]" if target_name else ""
        raise ValueError(
            f"Native X_1*{label}: bundle inventory missing coords for "
            f"{len(missing)} atom(s). First: {detail}. "
            "Hydrogen slots must be keyed to the bundle topology."
        )

    n_pad = int(atom_mask.shape[-1])
    if n_real > n_pad:
        raise ValueError(
            f"Native X_1* [{target_name}]: n_all={n_real} exceeds padded width "
            f"{n_pad}. Delete stale cache under cache/bm_targets/ and rebuild."
        )

    raw = torch.tensor(coords_list, dtype=torch.float32)
    com = raw.mean(dim=0)
    raw = raw - com

    x1 = torch.zeros(1, n_pad, 3, dtype=torch.float32)
    x1[0, :n_real] = raw
    mask = atom_mask.float().reshape(1, n_pad)

    n_mask_real = int((mask > 0).sum().item())
    if n_real != n_mask_real:
        raise ValueError(
            f"Native X_1* [{target_name}]: topology n_all={n_real} != "
            f"atom_mask sum={n_mask_real}."
        )

    return x1, mask


def _fill_coords_from_deposited_holo(
    *,
    inv_keys: list[tuple[str, int, str, str, bool]],
    holo_coords: Any,
    aligned_protein_lookup: dict[tuple[str, int, str], list[float]],
    coord_by_key: dict[tuple[str, int, str], list[float]],
) -> dict[str, dict[str, list[float]]]:
    """Fill ``coord_by_key`` from holo PDB records for all inventory atoms (incl. H)."""
    ligand_lookups: dict[str, dict[str, list[float]]] = {}
    for chain_name, resseq, res_name, aname, is_polymer in inv_keys:
        xyz = _lookup_holo_coord(
            chain_name=chain_name,
            resseq=resseq,
            res_name=res_name,
            aname=aname,
            is_polymer=is_polymer,
            aligned_protein_lookup=aligned_protein_lookup,
            holo_coords=holo_coords,
            ligand_lookups=ligand_lookups,
        )
        if xyz is not None:
            coord_by_key[(chain_name, resseq, aname)] = xyz
    return ligand_lookups


def load_native_x1_holo_all_atom(
    pdb_path: Path,
    *,
    pdb_text: str | None = None,
    structure: Any,
    atom_mask: torch.Tensor,
    all_atom_topology: AllAtomTopology,
    target_name: str = "",
    pH: float = 7.0,
    torch_amber_artifact: str | Path | None = None,
    mol_dirs: Sequence[Path] | None = None,
    use_openmm_protein_h: bool = True,
    use_rdkit_ligand_h: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, str]:
    """Map holo PDB (protein + ligand) onto bundle all-atom inventory.

    Returns ``(x1, atom_mask, h_provenance)`` where ``h_provenance`` documents
    how hydrogen coordinates were assigned (OpenMM, CCD gap fill, etc.).
    """
    from tps_cofolding.training.h_placement_provenance import HPlacementProvenance

    holo_coords = parse_pdb_holo_records(pdb_path, pdb_text=pdb_text)
    # map_heavy_coords_from_holo performs the residue-name alignment and
    # returns the aligned protein lookup so we reuse it below without a
    # second alignment pass.
    heavy_np, _n_miss, inv_keys, aligned_plut = map_heavy_coords_from_holo(
        structure,
        holo_coords,
        target_name=target_name,
    )

    coord_by_key: dict[tuple[str, int, str], list[float]] = {}
    ligand_lookups = _fill_coords_from_deposited_holo(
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
        mol_dirs=mol_dirs,
    )

    omm_h: dict[tuple[str, int, str], list[float]] = {}
    if use_openmm_protein_h:
        omm_h = _openmm_h_coords_for_protein(
            structure,
            protein_heavy_coords=heavy_np,
            all_atom_topology=all_atom_topology,
            pH=pH,
        )
        _fill_protein_h_slots_from_openmm(
            all_atom_topology,
            coord_by_key,
            omm_h,
            inv_keys=inv_keys,
        )

    from tps_cofolding.io.allatom.holo_coords import fill_hydrogen_coords_from_templates

    ccd_h = fill_hydrogen_coords_from_templates(
        all_atom_topology,
        coord_by_key,
        pH=pH,
        strict=False,
    )
    for key, xyz in ccd_h.items():
        if key not in coord_by_key:
            coord_by_key[key] = xyz

    _fill_ligand_h_coords(
        structure=structure,
        all_atom_topology=all_atom_topology,
        coord_by_key=coord_by_key,
        heavy_np=heavy_np,
        holo_coords=holo_coords,
        mol_dirs=mol_dirs,
        use_rdkit_fallback=use_rdkit_ligand_h,
    )

    evict_only_ligand = bool(omm_h) if use_openmm_protein_h else True
    _evict_h_clashing_with_heavy(
        all_atom_topology,
        coord_by_key,
        only_ligand=evict_only_ligand,
    )
    n_missing_h = sum(
        1
        for i, key in enumerate(all_atom_topology.atom_keys)
        if not bool(all_atom_topology.heavy_atom_mask[i]) and key not in coord_by_key
    )
    if n_missing_h > 0:
        ccd_gap = fill_hydrogen_coords_from_templates(
            all_atom_topology,
            coord_by_key,
            pH=pH,
            strict=False,
        )
        for key, xyz in ccd_gap.items():
            if key not in coord_by_key:
                coord_by_key[key] = xyz
        n_missing_h = sum(
            1
            for i, key in enumerate(all_atom_topology.atom_keys)
            if not bool(all_atom_topology.heavy_atom_mask[i]) and key not in coord_by_key
        )
    if n_missing_h > 0:
        _repair_coincident_h_coords(all_atom_topology, coord_by_key)
        _repair_close_hh_siblings(all_atom_topology, coord_by_key)
        _evict_h_clashing_with_heavy(
            all_atom_topology,
            coord_by_key,
            only_ligand=evict_only_ligand,
        )
        ccd_gap = fill_hydrogen_coords_from_templates(
            all_atom_topology,
            coord_by_key,
            pH=pH,
            strict=False,
        )
        for key, xyz in ccd_gap.items():
            if key not in coord_by_key:
                coord_by_key[key] = xyz
        n_missing_h = sum(
            1
            for i, key in enumerate(all_atom_topology.atom_keys)
            if not bool(all_atom_topology.heavy_atom_mask[i]) and key not in coord_by_key
        )
        geometric_repair = True
    else:
        geometric_repair = False

    x1, mask = scatter_coords_on_bundle_topology(
        all_atom_topology=all_atom_topology,
        coord_by_key=coord_by_key,
        atom_mask=atom_mask,
        target_name=target_name,
    )
    from tps_cofolding.training.hydrogen_relaxation import finalize_native_all_atom_x1

    x1 = finalize_native_all_atom_x1(
        x1,
        mask,
        all_atom_topology=all_atom_topology,
        torch_amber_artifact=torch_amber_artifact,
        target_name=target_name,
    )
    polish = "lbfgs" if torch_amber_artifact is not None else "none"
    if use_openmm_protein_h:
        protein_h = (
            "openmm"
            if omm_h
            else ("ccd_template" if not geometric_repair else "geometric_repair")
        )
    else:
        protein_h = (
            "holo_deposited"
            if not geometric_repair
            else "holo_deposited+geometric_repair"
        )
    h_prov = HPlacementProvenance(
        protein_h=protein_h,
        ligand_h="holo_or_rdkit",
        polish=polish,
        geometric_repair=geometric_repair,
        openmm_success=bool(omm_h),
    ).as_string()
    logger.info(
        "Loaded holo native X_1* from %s%s: n_all=%d padded=%d h_provenance=%s",
        pdb_path.name,
        f" [{target_name}]" if target_name else "",
        all_atom_topology.n_all,
        int(atom_mask.shape[-1]),
        h_prov,
    )
    return x1, mask, h_prov


def load_native_x1_holo_all_atom_with_fallback(
    pdb_path: Path,
    *,
    fallback_coords_ang: np.ndarray,
    pdb_text: str | None = None,
    structure: Any,
    atom_mask: torch.Tensor,
    all_atom_topology: AllAtomTopology,
    target_name: str = "",
    pH: float = 7.0,
    torch_amber_artifact: str | Path | None = None,
    mol_dirs: Sequence[Path] | None = None,
    use_openmm_protein_h: bool = True,
    use_rdkit_ligand_h: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, str]:
    """Holo-deposited native with Boltz-rollout fallback for unmapped inventory slots.

    Hero MEK1/FZC uses a 7XLP construct whose residue numbering differs from the
    Boltz inventory; direct holo mapping leaves N-terminal and sidechain gaps.
    *fallback_coords_ang* (typically a representative Boltz terminal frame in
    bundle order) fills any atom keys still missing after holo overlay.
    """
    from tps_cofolding.training.h_placement_provenance import HPlacementProvenance

    holo_coords = parse_pdb_holo_records(pdb_path, pdb_text=pdb_text)
    heavy_np, _n_miss, inv_keys, aligned_plut = map_heavy_coords_from_holo(
        structure,
        holo_coords,
        target_name=target_name,
    )

    coord_by_key: dict[tuple[str, int, str], list[float]] = {}
    ligand_lookups = _fill_coords_from_deposited_holo(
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
        mol_dirs=mol_dirs,
    )

    fallback = np.asarray(fallback_coords_ang, dtype=np.float64)
    if fallback.ndim == 3:
        fallback = fallback[0]
    if fallback.shape[0] < int(all_atom_topology.n_all):
        raise ValueError(
            f"fallback coords rows {fallback.shape[0]} < n_all {all_atom_topology.n_all}"
        )
    fallback = fallback[: int(all_atom_topology.n_all)]
    n_filled = 0
    for i, key in enumerate(all_atom_topology.atom_keys):
        if key not in coord_by_key:
            coord_by_key[key] = list(fallback[i])
            n_filled += 1
    if n_filled:
        logger.info(
            "Holo native overlay [%s]: filled %d atom slot(s) from Boltz fallback coords",
            target_name or pdb_path.stem,
            n_filled,
        )

    omm_h: dict[tuple[str, int, str], list[float]] = {}
    if use_openmm_protein_h:
        heavy_rows = [
            np.asarray(coord_by_key[key], dtype=np.float64)
            for i, key in enumerate(all_atom_topology.atom_keys)
            if bool(all_atom_topology.heavy_atom_mask[i]) and key in coord_by_key
        ]
        heavy_np_fb = np.asarray(heavy_rows, dtype=np.float64)
        try:
            omm_h = _openmm_h_coords_for_protein(
                structure,
                protein_heavy_coords=heavy_np_fb,
                all_atom_topology=all_atom_topology,
                pH=pH,
            )
            _fill_protein_h_slots_from_openmm(
                all_atom_topology,
                coord_by_key,
                omm_h,
                inv_keys=inv_keys,
            )
        except ModuleNotFoundError:
            logger.warning(
                "OpenMM unavailable for %s holo+fallback; using CCD template H",
                target_name or pdb_path.stem,
            )
            omm_h = {}

    from tps_cofolding.io.allatom.holo_coords import fill_hydrogen_coords_from_templates

    ccd_h = fill_hydrogen_coords_from_templates(
        all_atom_topology,
        coord_by_key,
        pH=pH,
        strict=False,
    )
    for key, xyz in ccd_h.items():
        if key not in coord_by_key:
            coord_by_key[key] = xyz

    _fill_ligand_h_coords(
        structure=structure,
        all_atom_topology=all_atom_topology,
        coord_by_key=coord_by_key,
        heavy_np=heavy_np,
        holo_coords=holo_coords,
        mol_dirs=mol_dirs,
        use_rdkit_fallback=use_rdkit_ligand_h,
    )

    evict_only_ligand = bool(omm_h) if use_openmm_protein_h else True
    _evict_h_clashing_with_heavy(
        all_atom_topology,
        coord_by_key,
        only_ligand=evict_only_ligand,
    )
    n_missing_h = sum(
        1
        for i, key in enumerate(all_atom_topology.atom_keys)
        if not bool(all_atom_topology.heavy_atom_mask[i]) and key not in coord_by_key
    )
    geometric_repair = False
    if n_missing_h > 0:
        ccd_gap = fill_hydrogen_coords_from_templates(
            all_atom_topology,
            coord_by_key,
            pH=pH,
            strict=False,
        )
        for key, xyz in ccd_gap.items():
            if key not in coord_by_key:
                coord_by_key[key] = xyz
        n_missing_h = sum(
            1
            for i, key in enumerate(all_atom_topology.atom_keys)
            if not bool(all_atom_topology.heavy_atom_mask[i]) and key not in coord_by_key
        )
        if n_missing_h > 0:
            _repair_coincident_h_coords(all_atom_topology, coord_by_key)
            _repair_close_hh_siblings(all_atom_topology, coord_by_key)
            _evict_h_clashing_with_heavy(
                all_atom_topology,
                coord_by_key,
                only_ligand=evict_only_ligand,
            )
            geometric_repair = True

    x1, mask = scatter_coords_on_bundle_topology(
        all_atom_topology=all_atom_topology,
        coord_by_key=coord_by_key,
        atom_mask=atom_mask,
        target_name=target_name,
    )
    from tps_cofolding.training.hydrogen_relaxation import finalize_native_all_atom_x1

    x1 = finalize_native_all_atom_x1(
        x1,
        mask,
        all_atom_topology=all_atom_topology,
        torch_amber_artifact=torch_amber_artifact,
        target_name=target_name,
    )
    polish = "lbfgs" if torch_amber_artifact is not None else "none"
    protein_h = "openmm" if omm_h else "holo+fallback"
    h_prov = HPlacementProvenance(
        protein_h=protein_h,
        ligand_h="holo_or_rdkit",
        polish=polish,
        geometric_repair=geometric_repair,
        openmm_success=bool(omm_h),
    ).as_string()
    logger.info(
        "Loaded holo+fallback native X_1* from %s%s: n_all=%d padded=%d h_provenance=%s",
        pdb_path.name,
        f" [{target_name}]" if target_name else "",
        all_atom_topology.n_all,
        int(atom_mask.shape[-1]),
        h_prov,
    )
    return x1, mask, h_prov


def load_native_x1_boltz_predict_bundle_keyed(
    bundle: Any,
    *,
    structure: Any,
    atom_mask: torch.Tensor,
    all_atom_topology: AllAtomTopology | None = None,
    target_name: str = "",
    torch_amber_artifact: str | Path | None = None,
    heavy_coords_np: Any | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Explicit boltz_predict path: heavy predict + bundle-keyed OpenMM H."""
    from tps_cofolding.backends.boltz.inference import predict_sample_atom_coords_numpy

    aa_topo = all_atom_topology or getattr(bundle, "all_atom_topology", None)
    if aa_topo is None:
        raise ValueError(
            "all_atom_topology is required for boltz_predict all-atom X_1*."
        )

    if heavy_coords_np is not None:
        xyz = np.asarray(heavy_coords_np, dtype=np.float32)
    else:
        xyz = predict_sample_atom_coords_numpy(bundle)
    inv_keys = _inventory_keys_from_structure(structure)
    if xyz.shape[0] != len(inv_keys):
        raise ValueError(
            f"Boltz predict [{target_name}]: coord rows {xyz.shape[0]} != "
            f"structure atom slots {len(inv_keys)}."
        )

    coord_by_key: dict[tuple[str, int, str], list[float]] = {}
    heavy_rows: list[np.ndarray] = []
    for idx, (chain_name, resseq, res_name, aname, is_polymer) in enumerate(inv_keys):
        coord_by_key[(chain_name, resseq, aname)] = list(xyz[idx])
        if not is_hydrogen_atom_name(aname):
            heavy_rows.append(np.asarray(xyz[idx], dtype=np.float64))
    heavy_np = np.asarray(heavy_rows, dtype=np.float64)
    n_true_heavy = int(aa_topo.heavy_atom_mask.sum())
    if heavy_np.shape[0] != n_true_heavy:
        raise ValueError(
            f"Boltz predict [{target_name}]: expected {n_true_heavy} heavy atoms, "
            f"got {heavy_np.shape[0]} from structure walk."
        )

    try:
        omm_h = _openmm_h_coords_for_protein(
            structure,
            protein_heavy_coords=heavy_np,
            structure_walk_coords=xyz,
            all_atom_topology=aa_topo,
        )
    except ModuleNotFoundError:
        logger.warning(
            "OpenMM unavailable for %s; falling back to CCD template H placement",
            target_name or "bundle-keyed native",
        )
        omm_h = {}
    for i, key in enumerate(aa_topo.atom_keys):
        if bool(aa_topo.heavy_atom_mask[i]):
            continue
        if key not in coord_by_key and key in omm_h:
            coord_by_key[key] = omm_h[key]

    from tps_cofolding.io.ligand_h_inventory import resolve_mol_dirs_for_bundle

    _fill_ligand_h_coords(
        structure=structure,
        all_atom_topology=aa_topo,
        coord_by_key=coord_by_key,
        heavy_np=heavy_np,
        holo_coords=None,
        mol_dirs=resolve_mol_dirs_for_bundle(bundle),
    )

    _evict_h_clashing_with_heavy(aa_topo, coord_by_key, only_ligand=bool(omm_h))
    n_missing_h = sum(
        1
        for i, key in enumerate(aa_topo.atom_keys)
        if not bool(aa_topo.heavy_atom_mask[i]) and key not in coord_by_key
    )
    if n_missing_h > 0:
        from tps_cofolding.io.allatom.holo_coords import fill_hydrogen_coords_from_templates

        ccd_gap = fill_hydrogen_coords_from_templates(
            aa_topo,
            coord_by_key,
            strict=False,
        )
        for key, xyz in ccd_gap.items():
            if key not in coord_by_key:
                coord_by_key[key] = xyz
        n_missing_h = sum(
            1
            for i, key in enumerate(aa_topo.atom_keys)
            if not bool(aa_topo.heavy_atom_mask[i]) and key not in coord_by_key
        )
    if n_missing_h > 0:
        _repair_coincident_h_coords(aa_topo, coord_by_key)
        _repair_close_hh_siblings(aa_topo, coord_by_key)
        _evict_h_clashing_with_heavy(aa_topo, coord_by_key)
        _repair_coincident_h_coords(aa_topo, coord_by_key)

    x1, mask = scatter_coords_on_bundle_topology(
        all_atom_topology=aa_topo,
        coord_by_key=coord_by_key,
        atom_mask=atom_mask,
        target_name=target_name,
    )
    from tps_cofolding.training.hydrogen_relaxation import finalize_native_all_atom_x1

    artifact = torch_amber_artifact
    if artifact is None:
        artifact = getattr(bundle, "torchmd_amber_artifact", None)
    x1 = finalize_native_all_atom_x1(
        x1,
        mask,
        all_atom_topology=aa_topo,
        torch_amber_artifact=artifact,
        target_name=target_name,
    )
    logger.info(
        "Loaded X_1* from Boltz predict + bundle-keyed H%s: n_all=%d padded=%d",
        f" [{target_name}]" if target_name else "",
        aa_topo.n_all,
        int(atom_mask.shape[-1]),
    )
    return x1, mask


__all__ = [
    "X1_CACHE_VERSION",
    "load_native_x1_boltz_predict_bundle_keyed",
    "load_native_x1_holo_all_atom",
    "load_native_x1_holo_all_atom_with_fallback",
    "map_heavy_coords_from_holo",
    "parse_pdb_holo_records",
    "scatter_coords_on_bundle_topology",
    "_align_holo_to_inventory",
    "_build_aligned_protein_lookup",
    "_evict_h_clashing_with_heavy",
    "_repair_coincident_h_coords",
    "_repair_close_hh_siblings",
]
