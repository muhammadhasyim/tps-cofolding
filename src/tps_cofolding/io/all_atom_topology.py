"""All-atom topology inventory for joint heavy + hydrogen Boltz diffusion.

OpenMM ``addHydrogens`` runs **once** at inventory build time to define which H
slots exist and their parent heavy atoms.  Runtime hydrogen placement is not used
when ``boltz_all_atom`` mode is active — the neural network predicts H coords.
"""

from __future__ import annotations

import io
import logging
import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

_SYMBOL_TO_Z: dict[str, int] | None = None

# Fallback when RDKit is unavailable (protein-heavy preprocessing paths).
_STATIC_SYMBOL_TO_Z: dict[str, int] = {
    "H": 1,
    "HE": 2,
    "C": 6,
    "N": 7,
    "O": 8,
    "F": 9,
    "P": 15,
    "S": 16,
    "CL": 17,
    "BR": 35,
    "I": 53,
    "FE": 26,
    "ZN": 30,
    "MG": 12,
    "CA": 20,
    "NA": 11,
    "K": 19,
    "MN": 25,
    "CU": 29,
    "CO": 27,
    "NI": 28,
    "SE": 34,
}


def _symbol_to_z_table() -> dict[str, int]:
    """Lazy full periodic-table symbol → Z map (RDKit, with static fallback)."""
    global _SYMBOL_TO_Z
    if _SYMBOL_TO_Z is None:
        try:
            from rdkit import Chem  # noqa: PLC0415

            pt = Chem.GetPeriodicTable()
            _SYMBOL_TO_Z = {
                pt.GetElementSymbol(z).upper(): z for z in range(1, 119)
            }
        except ImportError:
            _SYMBOL_TO_Z = dict(_STATIC_SYMBOL_TO_Z)
    return _SYMBOL_TO_Z

# Standard amino-acid residue names; anything else is treated as ligand/hetero.
_STANDARD_PROTEIN_RESIDUES = frozenset({
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
    "HID", "HIE", "HIP", "CYX", "ASH", "GLH",
})


@dataclass(frozen=True)
class AllAtomTopology:
    """Fixed all-atom layout aligned with extended Boltz atom ordering.

    **CCD builder layout (default):** pass 1 appends all structure-walk heavy
    slots in Boltz order; pass 2 appends hydrogen inventory slots grouped by
    residue.  Hydrogen indices are **not** generally adjacent to their parent
    heavy atom — use ``parent_heavy_index[i]`` or ``atom_keys`` for lookups.

    **Legacy OpenMM inventory** (``use_openmm_h_inventory=True``) interleaves
    each hydrogen immediately after its parent heavy atom in pass 1.
    """

    atom_keys: tuple[tuple[str, int, str], ...]
    atomic_numbers: np.ndarray
    heavy_atom_mask: np.ndarray
    parent_heavy_index: np.ndarray
    heavy_to_all_index: np.ndarray
    openmm_atom_order: np.ndarray | None = None
    bonds: np.ndarray = field(
        default_factory=lambda: np.empty((0, 2), dtype=np.int64),
    )
    residue_names: dict[tuple[str, int], str] = field(default_factory=dict)
    #: Boltz chain type (``chains["mol_type"]``) by chain name, so writers need not guess
    #: it from residue names (an RNA chain is no ligand, a lone PHE ligand no protein).
    #: ``None`` on inventories pickled before the field existed: a plain default, not a
    #: factory, so the class attribute stands in when such a pickle is loaded.
    chain_mol_types: dict[str, int] | None = None

    @property
    def n_all(self) -> int:
        return len(self.atom_keys)

    @property
    def n_heavy(self) -> int:
        return int(self.heavy_atom_mask.sum())

    @property
    def n_batch_slots(self) -> int:
        """Boltz featurizer / structure-walk atom count (may include H slots)."""
        return len(self.heavy_to_all_index)

    @property
    def n_h(self) -> int:
        return self.n_all - self.n_heavy

    def heavy_mask_torch(self, device: Any = None) -> Any:
        import torch

        t = torch.as_tensor(self.heavy_atom_mask, dtype=torch.bool)
        return t.to(device) if device is not None else t

    def h_mask_torch(self, device: Any = None) -> Any:
        import torch

        t = torch.as_tensor(~self.heavy_atom_mask, dtype=torch.bool)
        return t.to(device) if device is not None else t


def _atomic_number_from_structure_atom(atom: Any) -> int:
    """Read nuclear charge Z from a Boltz structure atom record."""
    if "element" not in atom.dtype.names:
        return 0
    raw = atom["element"]
    if isinstance(raw, (bytes, np.bytes_)):
        sym = raw.decode().strip().upper()
        return _symbol_to_z_table().get(sym, 0)
    if isinstance(raw, str):
        sym = raw.strip().upper()
        if sym.isalpha() and len(sym) <= 2:
            return _symbol_to_z_table().get(sym, 0)
    try:
        z = int(raw)
    except (TypeError, ValueError):
        return 0
    return z if z > 0 else 0


_ORGANIC_ELEMENTS_1LETTER = frozenset({"C", "N", "O", "S", "P", "H"})
# Second character in standard protein atom names (CA, ND, OG, …).
_PROTEIN_BRANCH_SECOND = frozenset("ABGDEZXH")
# Two-letter element symbols that must not lose to organic 1-letter fallback.
_TWO_LETTER_ELEMENT_PRIORITY = frozenset({"CL", "BR", "NA", "MG", "FE", "ZN", "MN", "CU", "CO", "NI", "K", "SE"})


def _infer_atomic_number_from_name(atom_name: str) -> int:
    """Last-resort Z from atom name — prefer structure element or batch ref_element.

    For atom names whose first character is a common organic element
    (C, N, O, S, P, H), the 1-letter match takes priority.  This prevents
    protein atom names like CA, CD, CE, ND, NE from being misidentified as
    metals (calcium, cadmium, cerium, neodymium, neon).  Genuine metal atom
    names (FE, BR, etc.) whose first letter is *not* in the organic set still
    prefer the 2-letter match.
    """
    name = atom_name.strip().upper()
    if not name:
        raise ValueError(f"Cannot infer atomic number from empty atom name {atom_name!r}")
    stem = re.sub(r"\d+$", "", name)
    if not stem:
        stem = name
    table = _symbol_to_z_table()
    if len(stem) >= 2:
        sym2 = stem[:2]
        if sym2 in table:
            first = stem[:1]
            second = stem[1:2]
            if sym2 in _TWO_LETTER_ELEMENT_PRIORITY:
                return table[sym2]
            if (
                first in _ORGANIC_ELEMENTS_1LETTER
                and second in _PROTEIN_BRANCH_SECOND
                and first in table
            ):
                return table[first]
            return table[sym2]
    first = stem[:1]
    if first in _ORGANIC_ELEMENTS_1LETTER and first in table:
        return table[first]
    for length in (2, 1):
        if len(stem) >= length:
            sym = stem[:length]
            if sym in table:
                return table[sym]
    raise ValueError(
        f"Cannot infer atomic number from atom name {atom_name!r}: "
        "no recognised element symbol found. Provide ref_element in the batch "
        "or ensure structure.atoms['element'] is populated."
    )


def _resolve_heavy_atomic_number(
    *,
    heavy_key: tuple[str, int, str],
    structure_z: int,
    batch_z: int | None,
) -> int:
    """Resolve Z for one heavy slot: structure element → batch → name fallback."""
    if structure_z > 0:
        if batch_z is not None and batch_z > 0 and batch_z != structure_z:
            logger.warning(
                "Heavy atom %s: structure Z=%d disagrees with batch ref_element Z=%d "
                "(using structure element)",
                heavy_key,
                structure_z,
                batch_z,
            )
        return structure_z
    if batch_z is not None and batch_z > 0:
        return batch_z
    return _infer_atomic_number_from_name(heavy_key[2])


def _heavy_atomic_numbers_from_batch(
    batch: Any,
    n_heavy: int,
) -> np.ndarray | None:
    """Return per-heavy-slot Z from featurizer batch, or None if ref_element absent."""
    if batch is None or batch.get("ref_element") is None:
        return None
    from tps_cofolding.backends.boltz.utils import atomic_numbers_from_boltz_batch
    z = atomic_numbers_from_boltz_batch(batch)
    z_heavy = z[:n_heavy]
    if z_heavy.size != n_heavy:
        return None
    return z_heavy.astype(np.int64, copy=False)


def validate_heavy_inventory(
    structure: Any,
    batch: Any,
    topo: AllAtomTopology,
) -> None:
    """Raise if structure, batch, and topology disagree on heavy-atom count."""
    import torch

    pad = batch.get("atom_pad_mask")
    if pad is None or not torch.is_tensor(pad):
        raise ValueError("batch must contain atom_pad_mask tensor for inventory validation")
    n_batch = int((pad[0] > 0).sum().item())
    n_topo = topo.n_batch_slots
    n_map = int(topo.heavy_to_all_index.shape[0])
    n_struct = len(boltz_atom_keys_from_structure(structure))
    if n_batch == n_topo == n_map == n_struct:
        return
    raise ValueError(
        "Boltz heavy-atom inventory mismatch: "
        f"structure slots={n_struct}, batch atom_pad_mask={n_batch}, "
        f"topology n_batch_slots={n_topo}, heavy_to_all={n_map}. "
        "Likely causes: H-prefixed ligand heavy slots, structure/batch drift, or stale "
        "boltz_prep cache. Rebuild boltz_prep for this target."
    )


def _decode_residue_name(raw: Any) -> str:
    if isinstance(raw, bytes):
        return raw.decode().strip().upper()
    return str(raw).strip().upper()


def _decode_structure_atom_name(raw: Any) -> str:
    """Decode Boltz Structure atom ``name`` fields to PDB-style strings.

    Boltz-1 stores names as length-4 int arrays with ``ord(c) - 32`` encoding
    (see ``boltz.data.write.pdb`` / ``convert_atom_name``). StructureV2 may use
    plain strings or bytes.
    """
    if isinstance(raw, bytes):
        return raw.decode().strip().upper()
    if isinstance(raw, str):
        return raw.strip().upper()
    try:
        import numpy as np

        arr = np.asarray(raw).reshape(-1)
    except Exception:  # noqa: BLE001
        return str(raw).strip().upper()
    if arr.dtype.kind in {"U", "S"}:
        return "".join(str(x) for x in arr.tolist()).strip().upper()
    chars: list[str] = []
    for code in arr.tolist():
        code_i = int(code)
        if code_i == 0:
            continue
        # Boltz-1 packed ASCII: stored as ord(c)-32
        chars.append(chr(code_i + 32))
    if chars:
        return "".join(chars).strip().upper()
    return str(raw).strip().upper()


def _is_ligand_residue_name(res_name: str) -> bool:
    """Return True for non-protein hetero residues (ligands, cofactors, ions)."""
    name = res_name.strip().upper()
    if not name or name in ("HOH", "WAT", "DOD"):
        return False
    return name not in _STANDARD_PROTEIN_RESIDUES


def _residue_name_by_chain_resseq(structure: Any) -> dict[tuple[str, int], str]:
    """Map (chain_id, resseq_1based) -> residue name from StructureV2."""
    out: dict[tuple[str, int], str] = {}
    for chain in structure.chains:
        chain_name = chain["name"]
        if isinstance(chain_name, bytes):
            chain_name = chain_name.decode()
        chain_name = str(chain_name).strip() or "A"
        res_start = int(chain["res_idx"])
        res_end = res_start + int(chain["res_num"])
        for ri in range(res_start, res_end):
            residue = structure.residues[ri]
            resseq = int(residue["res_idx"]) + 1
            out[(chain_name, resseq)] = _decode_residue_name(residue["name"])
    return out


def chain_mol_types_from_structure(structure: Any) -> dict[str, int] | None:
    """Map chain name (as ``atom_keys`` name it) -> Boltz ``mol_type`` of a StructureV2.

    ``None`` when the structure has no chain table or a chain record carries no
    ``mol_type``.
    """
    chains = getattr(structure, "chains", None)
    if chains is None:
        return None
    out: dict[str, int] = {}
    for chain in chains:
        try:
            mol_type = int(chain["mol_type"])
        except (KeyError, ValueError, IndexError, TypeError):
            return None
        chain_name = chain["name"]
        if isinstance(chain_name, bytes):
            chain_name = chain_name.decode()
        out[str(chain_name).strip() or "A"] = mol_type
    return out


def ensure_chain_mol_types(topo: AllAtomTopology, structure: Any) -> AllAtomTopology:
    """Return ``topo`` with ``chain_mol_types`` from ``structure`` when it has none.

    Inventories pickled before the field existed load with ``None``; the Boltz
    structure they were built from supplies it. An inventory that has it is
    returned unchanged (same object).
    """
    if getattr(topo, "chain_mol_types", None) is not None:
        return topo
    by_chain = chain_mol_types_from_structure(structure)
    return topo if by_chain is None else replace(topo, chain_mol_types=by_chain)


def _iter_structure_heavy_atoms(structure: Any):
    """Yield (chain_name, resseq, atom_name, atom_record) in Boltz walk order."""
    for chain in structure.chains:
        chain_name = chain["name"]
        if isinstance(chain_name, bytes):
            chain_name = chain_name.decode()
        chain_name = str(chain_name).strip() or "A"
        res_start = int(chain["res_idx"])
        res_end = res_start + int(chain["res_num"])
        for ri in range(res_start, res_end):
            residue = structure.residues[ri]
            resseq = int(residue["res_idx"]) + 1
            atom_start = int(residue["atom_idx"])
            atom_end = atom_start + int(residue["atom_num"])
            for ai in range(atom_start, atom_end):
                atom = structure.atoms[ai]
                atom_name = _decode_structure_atom_name(atom["name"])
                yield chain_name, resseq, atom_name, atom


def boltz_atom_keys_from_structure(structure: Any) -> list[tuple[str, int, str]]:
    """Extract ordered (chain, resseq_1based, atom_name) keys from StructureV2."""
    return [
        (chain_name, resseq, atom_name)
        for chain_name, resseq, atom_name, _atom in _iter_structure_heavy_atoms(structure)
    ]


def boltz_atom_z_from_structure(structure: Any) -> np.ndarray:
    """Per-heavy-slot nuclear charge Z from ``structure.atoms['element']``."""
    z_vals = [
        _atomic_number_from_structure_atom(atom)
        for _chain, _resseq, _name, atom in _iter_structure_heavy_atoms(structure)
    ]
    return np.asarray(z_vals, dtype=np.int64)


def _openmm_inventory(
    pdb_string: str,
    *,
    pH: float = 7.0,
) -> tuple[
    list[tuple[str, int, str]],
    np.ndarray,
    list[tuple[int, int]],
    list[tuple[tuple[str, int, str], tuple[str, int, str]]],
]:
    """Return OMM atom keys, positions (nm), H-parent pairs, and covalent bond key pairs."""
    import openmm.app as app  # noqa: PLC0415

    pdb = app.PDBFile(io.StringIO(pdb_string))
    modeller = app.Modeller(pdb.topology, pdb.positions)
    modeller.addHydrogens(pH=pH)

    topology = modeller.topology
    positions = modeller.positions
    pos_nm = np.array(
        [[p.x, p.y, p.z] for p in positions],
        dtype=np.float64,
    )

    keys: list[tuple[str, int, str]] = []
    is_heavy: list[bool] = []
    for atom in topology.atoms():
        chain_id = atom.residue.chain.id or "A"
        resseq = int(atom.residue.id)
        name = str(atom.name).strip().upper()
        elem = atom.element.symbol.upper() if atom.element is not None else ""
        keys.append((chain_id, resseq, name))
        is_heavy.append(elem != "H")

    h_parents: list[tuple[int, int]] = []
    bond_keys: list[tuple[tuple[str, int, str], tuple[str, int, str]]] = []
    for bond in topology.bonds():
        a1, a2 = bond
        z1 = a1.element.symbol if a1.element is not None else ""
        z2 = a2.element.symbol if a2.element is not None else ""
        if z1 == "H" and z2 != "H":
            h_parents.append((a1.index, a2.index))
        elif z2 == "H" and z1 != "H":
            h_parents.append((a2.index, a1.index))
        k1 = keys[a1.index]
        k2 = keys[a2.index]
        bond_keys.append((k1, k2))

    for atom in topology.atoms():
        if atom.element is not None and atom.element.symbol == "H":
            h_idx = atom.index
            if not any(h == h_idx for h, _ in h_parents):
                continue

    return keys, pos_nm, h_parents, bond_keys


def _h_children_by_parent(
    omm_keys: list[tuple[str, int, str]],
    h_parents: list[tuple[int, int]],
) -> dict[tuple[str, int, str], list[tuple[str, int, str]]]:
    children: dict[tuple[str, int, str], list[tuple[str, int, str]]] = {}
    for h_idx, parent_idx in h_parents:
        parent_key = omm_keys[parent_idx]
        h_key = omm_keys[h_idx]
        children.setdefault(parent_key, []).append(h_key)
    for k in children:
        children[k] = sorted(set(children[k]))
    return children


def _coords_suitable_for_openmm(
    coords: np.ndarray,
    *,
    min_spread_angstrom: float = 0.5,
) -> bool:
    """Return True when *coords* are non-degenerate enough for OpenMM addHydrogens."""
    if coords.size == 0 or coords.shape[-1] != 3:
        return False
    if not np.isfinite(coords).all():
        return False
    if np.allclose(coords, 0.0):
        return False
    spread = float(np.linalg.norm(coords.max(axis=0) - coords.min(axis=0)))
    return spread >= min_spread_angstrom


def _ligand_residues_with_structure_h(
    heavy_keys: list[tuple[str, int, str]],
    structure_z: np.ndarray,
    *,
    batch_z: np.ndarray | None,
    residue_names: dict[tuple[str, int], str],
) -> set[tuple[str, int]]:
    """Residues whose Boltz structure walk already includes hydrogen atoms."""
    out: set[tuple[str, int]] = set()
    for heavy_i, hkey in enumerate(heavy_keys):
        bz = int(batch_z[heavy_i]) if batch_z is not None else None
        z = _resolve_heavy_atomic_number(
            heavy_key=hkey,
            structure_z=int(structure_z[heavy_i]),
            batch_z=bz,
        )
        if z > 1:
            continue
        res_name = residue_names.get((hkey[0], hkey[1]), "")
        if _is_ligand_residue_name(res_name):
            out.add((hkey[0], hkey[1]))
    return out


def _assign_ligand_structure_h_parents(
    *,
    all_keys: list[tuple[str, int, str]],
    heavy_mask: list[bool],
    parent_heavy: list[int],
    heavy_keys: list[tuple[str, int, str]],
    structure_z: np.ndarray,
    batch_z: np.ndarray | None,
    reference_coords_angstrom: np.ndarray,
    residue_names: dict[tuple[str, int], str],
    max_bond_angstrom: float = 2.5,
) -> None:
    """Assign parent heavy indices for ligand H already present in the Boltz walk."""
    ref = np.asarray(reference_coords_angstrom, dtype=np.float64)
    key_to_heavy_i = {heavy_keys[i]: i for i in range(len(heavy_keys))}
    key_to_all_i = {k: i for i, k in enumerate(all_keys)}

    for all_i, key in enumerate(all_keys):
        if bool(heavy_mask[all_i]):
            continue
        if int(parent_heavy[all_i]) >= 0:
            continue
        res_name = residue_names.get((key[0], key[1]), "")
        if not _is_ligand_residue_name(res_name):
            continue
        hi = key_to_heavy_i.get(key)
        if hi is None:
            continue
        h_xyz = ref[hi]
        res_key = (key[0], key[1])
        best_parent_all = -1
        best_dist = max_bond_angstrom
        for heavy_i, pkey in enumerate(heavy_keys):
            bz = int(batch_z[heavy_i]) if batch_z is not None else None
            z = _resolve_heavy_atomic_number(
                heavy_key=pkey,
                structure_z=int(structure_z[heavy_i]),
                batch_z=bz,
            )
            if z <= 1:
                continue
            if (pkey[0], pkey[1]) != res_key:
                continue
            parent_all = key_to_all_i.get(pkey)
            if parent_all is None:
                continue
            dist = float(np.linalg.norm(h_xyz - ref[heavy_i]))
            if dist < best_dist:
                best_dist = dist
                best_parent_all = parent_all
        if best_parent_all >= 0:
            parent_heavy[all_i] = best_parent_all

    # Last resort: bond to the closest heavy atom in the same ligand residue.
    for all_i, key in enumerate(all_keys):
        if bool(heavy_mask[all_i]):
            continue
        if int(parent_heavy[all_i]) >= 0:
            continue
        res_name = residue_names.get((key[0], key[1]), "")
        if not _is_ligand_residue_name(res_name):
            continue
        hi = key_to_heavy_i.get(key)
        if hi is None:
            continue
        h_xyz = ref[hi]
        res_key = (key[0], key[1])
        best_parent_all = -1
        best_dist = float("inf")
        for heavy_i, pkey in enumerate(heavy_keys):
            bz = int(batch_z[heavy_i]) if batch_z is not None else None
            z = _resolve_heavy_atomic_number(
                heavy_key=pkey,
                structure_z=int(structure_z[heavy_i]),
                batch_z=bz,
            )
            if z <= 1:
                continue
            if (pkey[0], pkey[1]) != res_key:
                continue
            parent_all = key_to_all_i.get(pkey)
            if parent_all is None:
                continue
            dist = float(np.linalg.norm(h_xyz - ref[heavy_i]))
            if dist < best_dist:
                best_dist = dist
                best_parent_all = parent_all
        if best_parent_all >= 0:
            parent_heavy[all_i] = best_parent_all


def _resolve_reference_coords_for_inventory(
    structure: Any,
    reference_coords_angstrom: np.ndarray | None,
    *,
    batch: Any | None = None,
    processed_dir: Path | None = None,
) -> np.ndarray:
    """Pick reference heavy-atom coords suitable for OpenMM ``addHydrogens``."""
    n_heavy = len(boltz_atom_keys_from_structure(structure))

    if processed_dir is not None:
        from tps_cofolding.backends.boltz.boltz_prep_validation import (
            inventory_ref_coords_path,
        )

        saved_path = inventory_ref_coords_path(processed_dir)
        if saved_path.is_file():
            coords = np.load(saved_path)[:n_heavy].astype(np.float64)
            if _coords_suitable_for_openmm(coords):
                logger.debug(
                    "Using persisted inventory_ref_coords for H inventory geometry."
                )
                return coords

    if reference_coords_angstrom is not None:
        coords = np.asarray(reference_coords_angstrom[:n_heavy], dtype=np.float64)
        if _coords_suitable_for_openmm(coords):
            return coords

    if batch is not None:
        ref_pos = batch.get("ref_pos")
        if ref_pos is not None:
            import torch

            if torch.is_tensor(ref_pos):
                coords = ref_pos[0, :n_heavy].detach().cpu().numpy().astype(np.float64)
                if _coords_suitable_for_openmm(coords):
                    logger.debug("Using batch ref_pos for H inventory geometry.")
                    return coords

    raise ValueError(
        "Cannot build all-atom H inventory: need non-degenerate heavy-atom "
        "coordinates from batch ref_pos or reference_coords_angstrom. "
        "Boltz processed structures store zero placeholders; use featurizer "
        "batch ref_pos or explicit reference coordinates."
    )


def build_all_atom_topology(
    structure: Any,
    *,
    reference_coords_angstrom: np.ndarray | None = None,
    batch: Any | None = None,
    pH: float = 7.0,
    mol_dirs: Any = None,
    validate_gaff_ligand_h: bool = False,
    processed_dir: Path | None = None,
    use_ccd_templates: bool = True,
    use_openmm_h_inventory: bool = False,
    ccd_cif_path: Path | None = None,
    template_cache: Any | None = None,
    strict_validate: bool = False,
    fallback_rdkit_ligands: bool = True,
) -> AllAtomTopology:
    """Build all-atom inventory from CCD templates (deterministic H slots).

    Atom order: all structure-walk heavy atoms first, then hydrogen slots
    appended per residue (block layout).  ``parent_heavy_index`` links each H
    slot to its parent heavy index for batch expansion and coordinate placement.
    """
    if use_ccd_templates and not use_openmm_h_inventory:
        from tps_cofolding.io.allatom.builder import build_all_atom_topology_ccd

        return build_all_atom_topology_ccd(
            structure,
            reference_coords_angstrom=reference_coords_angstrom,
            batch=batch,
            pH=pH,
            mol_dirs=mol_dirs,
            validate_gaff_ligand_h=validate_gaff_ligand_h,
            processed_dir=processed_dir,
            ccd_cif_path=ccd_cif_path,
            template_cache=template_cache,
            strict_validate=strict_validate,
            fallback_rdkit_ligands=fallback_rdkit_ligands,
        )

    from tps_cofolding.io.ligand_h_inventory import (
        enumerate_ligand_h_slots,
        ligand_h_by_parent_key,
    )
    from tps_cofolding.physics.openmm.boltz_pdb import boltz_coords_to_pdb_string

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
    pdb_string = boltz_coords_to_pdb_string(
        structure, n_heavy, reference_coords_angstrom,
    )
    omm_keys, _pos_nm, h_parents, omm_bond_keys = _openmm_inventory(pdb_string, pH=pH)
    h_by_parent = _h_children_by_parent(omm_keys, h_parents)
    residue_names = _residue_name_by_chain_resseq(structure)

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

    omm_key_to_idx = {k: i for i, k in enumerate(omm_keys)}

    all_keys: list[tuple[str, int, str]] = []
    heavy_to_all: list[int] = []
    parent_heavy: list[int] = []
    all_key_set: set[tuple[str, int, str]] = set()
    atomic_numbers: list[int] = []
    heavy_mask: list[bool] = []
    heavy_key_set = set(heavy_keys)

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

        if not is_true_heavy:
            continue

        for hkey_child in h_by_parent.get(hkey, []):
            if hkey_child not in omm_key_to_idx:
                continue
            if hkey_child in heavy_key_set:
                continue
            if hkey_child in all_key_set:
                continue
            res_name = residue_names.get((hkey_child[0], hkey_child[1]), "")
            if _is_ligand_residue_name(res_name):
                continue
            all_keys.append(hkey_child)
            all_key_set.add(hkey_child)
            parent_heavy.append(all_i)
            heavy_mask.append(False)
            atomic_numbers.append(1)

        res_key = (hkey[0], hkey[1])
        if res_key not in ligand_res_with_struct_h:
            for lhkey in ligand_h_by_parent.get(hkey, []):
                if lhkey in all_key_set:
                    continue
                all_keys.append(lhkey)
                all_key_set.add(lhkey)
                parent_heavy.append(all_i)
                heavy_mask.append(False)
                atomic_numbers.append(1)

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
            struct_z = int(structure_z[heavy_i])
            raise ValueError(
                f"All-atom inventory: heavy atom {hkey!r} has invalid Z={z_inv} "
                f"(structure element={struct_z}). Cannot build topology without "
                "authoritative element data."
            )

    openmm_order = np.array(
        [omm_key_to_idx.get(k, -1) for k in all_keys],
        dtype=np.int64,
    )

    logger.info(
        "All-atom topology: n_heavy=%d n_h=%d n_all=%d (pH=%.1f)",
        int(heavy_mask_arr.sum()),
        int((~heavy_mask_arr).sum()),
        len(all_keys),
        pH,
    )
    key_to_all_i = {k: i for i, k in enumerate(all_keys)}
    bonds = _all_atom_bonds_from_structure_and_parents(
        structure=structure,
        heavy_to_all=np.asarray(heavy_to_all, dtype=np.int64),
        parent_heavy=np.asarray(parent_heavy, dtype=np.int64),
        key_to_all=key_to_all_i,
        openmm_bond_keys=omm_bond_keys,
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
    return topo


def _all_atom_bonds_from_structure_and_parents(
    *,
    structure: Any,
    heavy_to_all: np.ndarray,
    parent_heavy: np.ndarray,
    key_to_all: dict[tuple[str, int, str], int] | None = None,
    openmm_bond_keys: list[tuple[tuple[str, int, str], tuple[str, int, str]]] | None = None,
) -> np.ndarray:
    """Return unique covalent bonds in all-atom slot order."""
    bonds: set[tuple[int, int]] = set()

    for bond in getattr(structure, "bonds", ()):
        try:
            a1 = int(bond["atom_1"])
            a2 = int(bond["atom_2"])
        except (KeyError, TypeError, ValueError):
            continue
        if a1 < 0 or a2 < 0 or a1 >= heavy_to_all.size or a2 >= heavy_to_all.size:
            continue
        i = int(heavy_to_all[a1])
        j = int(heavy_to_all[a2])
        if i == j:
            continue
        bonds.add((min(i, j), max(i, j)))

    for child_i, parent_i in enumerate(parent_heavy):
        parent = int(parent_i)
        if parent < 0 or parent == child_i:
            continue
        bonds.add((min(child_i, parent), max(child_i, parent)))

    if key_to_all and openmm_bond_keys:
        for k1, k2 in openmm_bond_keys:
            i = key_to_all.get(k1)
            j = key_to_all.get(k2)
            if i is None or j is None or i == j:
                continue
            bonds.add((min(i, j), max(i, j)))

    if not bonds:
        return np.empty((0, 2), dtype=np.int64)
    return np.asarray(sorted(bonds), dtype=np.int64)


def h_inventory_fingerprint(topo: AllAtomTopology, *, pH: float = 7.0) -> str:
    """Deterministic hash of all H slot keys (protein OpenMM + ligand RDKit inventory)."""
    import hashlib

    h_keys = [
        topo.atom_keys[i]
        for i in range(topo.n_all)
        if not bool(topo.heavy_atom_mask[i])
    ]
    payload = f"pH={pH:.1f}|" + "|".join(
        f"{k[0]}:{k[1]}:{k[2]}" for k in sorted(h_keys)
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def _structure_arrays_from_topo_npz(path: Path) -> object:
    """Load StructureV2 array fields from a Boltz topo NPZ without importing boltz."""
    data = np.load(path, allow_pickle=True)
    if not {"atoms", "chains", "residues"}.issubset(data.files):
        raise RuntimeError(f"no structure arrays in {path}")
    return type("_StructureArrays", (), {
        "atoms": data["atoms"],
        "chains": data["chains"],
        "residues": data["residues"],
    })()


def boltz_atom_keys_from_topo_npz(topo_npz: Path | str) -> list[tuple[str, int, str]]:
    """Load Boltz ``(chain, resseq, atom_name)`` keys from a topology NPZ.

    Prefers a serialized ``atom_keys`` array; otherwise rebuilds from the
    embedded ``structure`` object via :func:`build_all_atom_topology`.
    """
    path = Path(topo_npz)
    data = np.load(path, allow_pickle=True)
    if "atom_keys" in data:
        raw = data["atom_keys"]
        return [(str(c), int(r), str(a).upper()) for c, r, a in raw.tolist()]
    structure = data["structure"].item() if "structure" in data else None
    if structure is None:
        if {"atoms", "chains", "residues"}.issubset(data.files):
            structure = _structure_arrays_from_topo_npz(path)
            return boltz_atom_keys_from_structure(structure)
        raise RuntimeError(f"no structure/atom_keys in {path}")
    try:
        topo = build_all_atom_topology(structure)
        return list(topo.atom_keys)
    except Exception:  # noqa: BLE001
        return boltz_atom_keys_from_structure(structure)


__all__ = [
    "AllAtomTopology",
    "boltz_atom_keys_from_structure",
    "boltz_atom_keys_from_topo_npz",
    "boltz_atom_z_from_structure",
    "build_all_atom_topology",
    "chain_mol_types_from_structure",
    "ensure_chain_mol_types",
    "h_inventory_fingerprint",
    "validate_heavy_inventory",
]
