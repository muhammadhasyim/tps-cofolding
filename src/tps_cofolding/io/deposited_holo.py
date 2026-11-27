"""A deposited complex mapped atom by atom onto the model's atoms (protein, ligand, hydrogens).

Maps experimental structure coordinates onto the bundle's authoritative
:class:`~tps_cofolding.io.all_atom_topology.AllAtomTopology` inventory without
rebuilding a fresh OpenMM topology (which can diverge in H count).
"""

from __future__ import annotations

import difflib
import logging
import re
from pathlib import Path
from typing import Any

import numpy as np

from tps_cofolding.io.all_atom_topology import (
    _is_ligand_residue_name,
)
from tps_cofolding.io.atom_naming import (
    heavy_atom_name_aliases,
    hydrogen_name_aliases,
    is_hydrogen_atom_name,
)
from tps_cofolding.io.deposited_pdb import STANDARD_PROTEIN_RESIDUES
from tps_cofolding.io.native_cache import X1_CACHE_VERSION

logger = logging.getLogger(__name__)

_MAX_HOLO_MISSING_FRAC = 0.20
_WATER_RESIDUES = frozenset({"HOH", "WAT", "DOD", "H2O"})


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
    from tps_cofolding.io.deposited_pdb import _pdb_text_lines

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
    from tps_cofolding.io.deposited_pdb import STANDARD_PROTEIN_RESIDUES  # noqa: PLC0415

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
    from tps_cofolding.io.ligand_codes import (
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
    from tps_cofolding.io.deposited_pdb import STANDARD_PROTEIN_RESIDUES as _SPR  # noqa: PLC0415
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


__all__ = [
    "X1_CACHE_VERSION",
    "map_heavy_coords_from_holo",
    "parse_pdb_holo_records",
    "_align_holo_to_inventory",
    "_build_aligned_protein_lookup",
]
