"""Shared Boltz topology → PDB string helper and hydrogen-placement utilities.

Both :class:`~tps_cofolding.physics.openmm.cv.OpenMMEnergy` and
:class:`~tps_cofolding.physics.openmm.amoeba_implicit_teacher.AmoebaImplicitOpenMMTeacher`
need the same "update coords in topo_npz structure → PDB string" logic.
Centralising it here prevents the two implementations from drifting.

The :func:`add_ligand_hydrogens` helper is shared between the AMOEBA teacher
and :class:`~tps_cofolding.physics.mace_polar_energy.MACEPolarAllAtomTeacher`.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np

logger = logging.getLogger(__name__)

_STANDARD_PROTEIN_RESIDUES = frozenset({
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
    "HID", "HIE", "HIP", "CYX", "ASH", "GLH",
})

_PROTEIN_ATOM_ELEMENT: dict[str, str] = {
    "N": "N", "CA": "C", "C": "C", "O": "O", "OXT": "O",
    "CB": "C", "CG": "C", "CG1": "C", "CG2": "C",
    "CD": "C", "CD1": "C", "CD2": "C",
    "CE": "C", "CE1": "C", "CE2": "C", "CE3": "C", "CZ": "C",
    "CZ2": "C", "CZ3": "C", "CH2": "C",
    "ND1": "N", "ND2": "N", "NE": "N", "NE1": "N", "NE2": "N",
    "NH1": "N", "NH2": "N", "NZ": "N",
    "OD1": "O", "OD2": "O", "OE1": "O", "OE2": "O", "OG": "O", "OG1": "O",
    "OH": "O",
    "SD": "S", "SG": "S",
    "H": "H", "HA": "H", "HB": "H",
}

# Maximum magnitude that fits PDB ATOM fixed-width %8.3f columns (sign + digits + dot).
_PDB_COORD_CLIP_ANGSTROM = 999.999
# Coordinates beyond this offset from the clip bound are unphysical; fail fast.
_PDB_COORD_REJECT_EXCESS_ANGSTROM = 100.0


def _coords_nm_xyz(pos: Any) -> tuple[float, float, float]:
    """Extract (x, y, z) in nm from OpenMM Vec3, numpy (3,), or length-3 sequence."""
    if hasattr(pos, "x") and hasattr(pos, "y") and hasattr(pos, "z"):
        return float(pos.x), float(pos.y), float(pos.z)
    arr = np.asarray(pos, dtype=np.float64).reshape(-1)
    if arr.shape[0] != 3:
        raise ValueError(f"expected 3 position components, got shape {arr.shape}")
    return float(arr[0]), float(arr[1]), float(arr[2])


def sanitize_coords_for_pdb(
    coords_angstrom: np.ndarray,
    *,
    n_struct: int | None = None,
) -> np.ndarray:
    """Clip coordinates to PDB fixed-width column limits; reject non-finite values."""
    n = int(n_struct) if n_struct is not None else coords_angstrom.shape[0]
    fc = np.asarray(coords_angstrom[:n], dtype=np.float64)
    if not np.isfinite(fc).all():
        raise ValueError("non-finite heavy-atom coordinates before PDB export")
    excess = np.maximum(
        np.abs(fc) - _PDB_COORD_CLIP_ANGSTROM,
        0.0,
    )
    if np.any(excess > _PDB_COORD_REJECT_EXCESS_ANGSTROM):
        max_excess = float(np.max(excess))
        raise ValueError(
            "coordinates exceed PDB export range by more than "
            f"{_PDB_COORD_REJECT_EXCESS_ANGSTROM:.1f} Å (max excess {max_excess:.1f} Å); "
            "skip this sample rather than emitting a corrupt PDB record"
        )
    clipped = np.clip(fc, -_PDB_COORD_CLIP_ANGSTROM, _PDB_COORD_CLIP_ANGSTROM)
    if not np.array_equal(clipped, fc):
        logger.warning(
            "boltz_coords_to_pdb: clipped %d atom coordinates to [%.3f, %.3f] Å",
            int(np.sum(clipped != fc)),
            -_PDB_COORD_CLIP_ANGSTROM,
            _PDB_COORD_CLIP_ANGSTROM,
        )
    return clipped.astype(np.float32, copy=False)


def _element_symbol_from_z(z: int) -> str:
    from rdkit import Chem  # noqa: PLC0415

    if z <= 0:
        return "  "
    return Chem.GetPeriodicTable().GetElementSymbol(int(z)).upper()


def _protein_expected_element(resname: str, atom_name: str) -> str | None:
    if resname.strip().upper() not in _STANDARD_PROTEIN_RESIDUES:
        return None
    return _PROTEIN_ATOM_ELEMENT.get(atom_name.strip().upper())


def _pdb_atom_name(atom_name: str, element: str) -> str:
    """Format atom name in the fixed-width PDB atom-name field."""
    name = atom_name.strip()[:4]
    if len(name) >= 4:
        return name
    if len(element.strip()) == 1 and not name.startswith(element.strip()):
        return f" {name:<3}"[:4]
    return f"{name:>4}"[-4:]


def fix_pdb_element_columns_from_structure(
    pdb_string: str,
    structure: Any,
    *,
    n_struct: int,
) -> str:
    """Rewrite PDB element columns (cols 77-78) from ``structure.atoms['element']``.

    Boltz-2 ``to_pdb(boltz2=True)`` infers elements from atom names, which mislabels
    ligand/cofactor atoms (e.g. ``FD3`` → F, ``CA1`` → C). OpenMM ``addHydrogens``
    needs correct element symbols.
    """
    from tps_cofolding.io.all_atom_topology import boltz_atom_z_from_structure

    z_list = boltz_atom_z_from_structure(structure)[:n_struct]
    atom_meta = list(getattr(structure, "atoms", ()))[:n_struct]
    lines_out: list[str] = []
    atom_i = 0
    for line in pdb_string.splitlines():
        if line.startswith(("ATOM  ", "HETATM")) and atom_i < len(z_list):
            sym = _element_symbol_from_z(int(z_list[atom_i])).strip()
            atom_name = ""
            if atom_i < len(atom_meta) and "name" in atom_meta[atom_i].dtype.names:
                raw_name = atom_meta[atom_i]["name"]
                if isinstance(raw_name, (bytes, np.bytes_)):
                    atom_name = raw_name.decode().strip()
                else:
                    atom_name = str(raw_name).strip()
            expected = _protein_expected_element(line[17:20], atom_name or line[12:16])
            if expected is not None and expected != sym:
                sym = expected
            if not sym and atom_name:
                expected = _PROTEIN_ATOM_ELEMENT.get(atom_name.strip().upper())
                if expected is not None:
                    sym = expected
            if not sym:
                sym = (atom_name or line[12:16]).strip()[:1].upper()
            # Pad short lines so cols 77-78 (element) are always writable.
            if len(line) < 78:
                line = line.ljust(76)
            line = line[:76] + f"{sym:>2}" + (line[78:] if len(line) > 78 else "")
            atom_i += 1
        lines_out.append(line)
    return "\n".join(lines_out)


def boltz_coords_to_pdb_string(
    topo: Any,
    n_struct: int,
    coords_angstrom: np.ndarray,
) -> str:
    """Build a PDB string from a Boltz ``Structure`` object and heavy-atom coordinates.

    Parameters
    ----------
    topo:
        Boltz :class:`boltz.data.types.Structure` (loaded from a processed
        ``structures/*.npz`` file).
    n_struct:
        Number of real (non-padded) atoms in ``topo`` — i.e.
        ``len(topo.atoms)`` or the count returned by
        :func:`tps_cofolding.io.boltz_npz_export.load_topo`.
    coords_angstrom:
        Shape ``(M, 3)`` heavy-atom coordinates in Å, where ``M >= n_struct``.
        Extra (padded) atoms are ignored.

    Returns
    -------
    str
        PDB-format string suitable for ``openmm.app.PDBFile``.
    """
    from boltz.data.types import Coords, Interface  # noqa: PLC0415
    from boltz.data.write.pdb import to_pdb  # noqa: PLC0415
    from dataclasses import replace  # noqa: PLC0415

    fc = sanitize_coords_for_pdb(coords_angstrom, n_struct=n_struct)
    atoms = topo.atoms.copy()
    atoms["coords"] = fc
    atoms["is_present"] = True
    residues = topo.residues.copy()
    residues["is_present"] = True
    coord_arr = np.array([(x,) for x in fc], dtype=Coords)
    interfaces = np.array([], dtype=Interface)
    new_s = replace(
        topo,
        atoms=atoms,
        residues=residues,
        interfaces=interfaces,
        coords=coord_arr,
    )
    return fix_pdb_element_columns_from_structure(
        to_pdb(new_s, plddts=None, boltz2=True),
        topo,
        n_struct=n_struct,
    )


def boltz_coords_to_mmcif_string(
    topo: Any,
    n_struct: int,
    coords_angstrom: np.ndarray,
) -> str:
    """Build an mmCIF string from a Boltz structure and Cartesian coordinates.

    Reuses :func:`boltz.data.write.mmcif.to_mmcif`, the same writer Boltz
    prediction jobs use. Atom names, chain IDs and residue numbers stay on
    ``topo``; only coordinates are replaced.

    Parameters
    ----------
    topo
        Boltz :class:`~boltz.data.types.Structure` or ``StructureV2`` (the
        object :func:`tps_cofolding.io.boltz_npz_export.load_topo` returns).
    n_struct
        Number of real atoms in ``topo``.
    coords_angstrom
        Shape ``(M, 3)`` coordinates in Ångströms, ``M >= n_struct``. Extra
        padded rows are ignored.

    Returns
    -------
    str
        mmCIF text suitable for gemmi / MDAnalysis.
    """
    from dataclasses import replace  # noqa: PLC0415

    from boltz.data.types import Coords, Interface  # noqa: PLC0415
    from boltz.data.write.mmcif import to_mmcif  # noqa: PLC0415

    n_atoms = int(n_struct)
    fc = np.asarray(coords_angstrom[:n_atoms], dtype=np.float32)
    if fc.shape != (n_atoms, 3):
        raise ValueError(
            f"expected coords ({n_atoms}, 3) for mmCIF export; got {fc.shape}",
        )
    if not np.isfinite(fc).all():
        raise ValueError("non-finite coordinates before mmCIF export")
    atoms = topo.atoms.copy()
    atoms["coords"] = fc
    atoms["is_present"] = True
    residues = topo.residues.copy()
    residues["is_present"] = True
    coord_arr = np.array([(row,) for row in fc], dtype=Coords)
    interfaces = np.array([], dtype=Interface)
    replace_kwargs: dict[str, Any] = {
        "atoms": atoms,
        "residues": residues,
        "interfaces": interfaces,
    }
    if hasattr(topo, "coords"):
        replace_kwargs["coords"] = coord_arr
    new_s = replace(topo, **replace_kwargs)
    boltz2 = np.dtype(topo.atoms.dtype["name"]).kind == "U"
    return to_mmcif(new_s, plddts=None, boltz2=boltz2)


def residue_contiguous_atom_indices(all_atom_topology: Any) -> np.ndarray:
    """Permutation so PDB ATOM records group each residue's heavy+H atoms together.

    CCD inventory uses block layout (all heavies, then all H). OpenMM's PDB parser
    only attaches atoms to a residue while that residue is "open", so hydrogens
    written after later residues' heavy atoms are dropped.
    """
    n_all = int(all_atom_topology.n_all)
    heavy_mask = np.asarray(all_atom_topology.heavy_atom_mask, dtype=bool)
    by_res: dict[tuple[str, int], list[int]] = defaultdict(list)
    for idx, key in enumerate(all_atom_topology.atom_keys):
        chain, resseq, _ = key
        by_res[(str(chain or "A"), int(resseq))].append(idx)

    order: list[int] = []
    for res_key in sorted(by_res.keys(), key=lambda item: (item[0], item[1])):
        indices = by_res[res_key]
        order.extend(i for i in indices if heavy_mask[i])
        order.extend(i for i in indices if not heavy_mask[i])

    if len(order) != n_all:
        raise ValueError(
            f"residue_contiguous reorder expected {n_all} atoms, got {len(order)}"
        )
    return np.asarray(order, dtype=np.int64)


def _pdb_atom_order_indices(all_atom_topology: Any, pdb_atom_order: str) -> np.ndarray:
    n_all = int(all_atom_topology.n_all)
    if pdb_atom_order == "inventory":
        return np.arange(n_all, dtype=np.int64)
    if pdb_atom_order == "residue_contiguous":
        return residue_contiguous_atom_indices(all_atom_topology)
    raise ValueError(
        f"unsupported pdb_atom_order {pdb_atom_order!r}; "
        "expected 'inventory' or 'residue_contiguous'"
    )


def boltz_all_atom_to_pdb_string(
    all_atom_topology: Any,
    coords_angstrom: np.ndarray,
    *,
    model_name: str = "UNK",
    pdb_atom_order: str = "inventory",
) -> str:
    """Build a full all-atom PDB string with explicit CONECT records."""
    n_all = int(all_atom_topology.n_all)
    fc = sanitize_coords_for_pdb(coords_angstrom, n_struct=n_all)
    res_names: dict[tuple[str, int], str] = dict(
        getattr(all_atom_topology, "residue_names", {}) or {},
    )
    perm = _pdb_atom_order_indices(all_atom_topology, pdb_atom_order)
    lines: list[str] = []

    for serial, idx in enumerate(perm):
        chain, resseq, atom_name = all_atom_topology.atom_keys[idx]
        z = int(all_atom_topology.atomic_numbers[idx])
        elem = _element_symbol_from_z(z).strip() or atom_name.strip()[:1].upper()
        resname = str(res_names.get((str(chain), int(resseq)), model_name)).strip().upper()
        expected = _protein_expected_element(resname, str(atom_name))
        if expected is not None and expected != elem:
            elem = expected
        resname = (resname[:3] if resname else str(model_name).strip().upper()[:3]) or "UNK"
        atom_field = _pdb_atom_name(str(atom_name), elem)
        x, y, zc = fc[idx]
        lines.append(
            f"ATOM  {serial + 1:5d} {atom_field} {resname:>3} {str(chain or 'A')[:1]:1s}"
            f"{int(resseq):4d}    {x:8.3f}{y:8.3f}{zc:8.3f}"
            f"  1.00  0.00          {elem:>2s}"
        )

    inv_to_serial = np.full(n_all, -1, dtype=np.int64)
    for serial, idx in enumerate(perm):
        inv_to_serial[idx] = serial
    bonds = np.asarray(getattr(all_atom_topology, "bonds", np.empty((0, 2))), dtype=np.int64)
    remapped_bonds = np.empty_like(bonds)
    for row, (a1, a2) in enumerate(bonds.reshape(-1, 2)):
        remapped_bonds[row, 0] = inv_to_serial[int(a1)]
        remapped_bonds[row, 1] = inv_to_serial[int(a2)]

    lines.extend(_conect_lines_from_bonds(remapped_bonds, n_all=n_all))
    lines.append("END")
    return "\n".join(line.ljust(80) for line in lines) + "\n"


def _conect_lines_from_bonds(bonds: np.ndarray, *, n_all: int) -> list[str]:
    """Format unique CONECT records from ``(N, 2)`` atom-index pairs."""
    seen: set[tuple[int, int]] = set()
    lines: list[str] = []
    for a1, a2 in bonds.reshape(-1, 2):
        i = int(a1)
        j = int(a2)
        if i < 0 or j < 0 or i >= n_all or j >= n_all or i == j:
            continue
        key = (min(i, j), max(i, j))
        if key in seen:
            continue
        seen.add(key)
        lines.append(f"CONECT{key[0] + 1:5d}{key[1] + 1:5d}")
    return lines


def all_atom_ca_trace_to_pdb_string(
    all_atom_topology: Any,
    coords_angstrom: np.ndarray,
    *,
    chain_id: str | None = None,
) -> str:
    """CA-only trace PDB with sequential CONECT and canonical residue names."""
    n_all = int(all_atom_topology.n_all)
    fc = sanitize_coords_for_pdb(coords_angstrom, n_struct=n_all)
    res_names: dict[tuple[str, int], str] = dict(
        getattr(all_atom_topology, "residue_names", {}) or {},
    )
    lines: list[str] = []
    conect: list[str] = []
    serial = 1
    prev_serial: int | None = None
    for idx, (chain, resseq, atom_name) in enumerate(all_atom_topology.atom_keys):
        if str(atom_name).strip().upper() != "CA":
            continue
        chain_s = str(chain_id or chain or "A")[:1]
        resname = str(res_names.get((str(chain), int(resseq)), "UNK")).strip().upper()[:3] or "UNK"
        x, y, zc = fc[idx]
        lines.append(
            f"ATOM  {serial:5d}  CA  {resname:>3} {chain_s}{int(resseq):4d}    "
            f"{x:8.3f}{y:8.3f}{zc:8.3f}  1.00  0.00           C"
        )
        if prev_serial is not None:
            conect.append(f"CONECT{prev_serial:5d}{serial:5d}")
        prev_serial = serial
        serial += 1
    lines.extend(conect)
    lines.append("END")
    return "\n".join(line.ljust(80) for line in lines) + "\n"


def topology_bonds_to_jsonable(all_atom_topology: Any) -> dict[str, Any]:
    """Return a JSON-serializable all-atom topology sidecar."""
    atoms: list[dict[str, Any]] = []
    for idx, (chain, resseq, atom_name) in enumerate(all_atom_topology.atom_keys):
        z = int(all_atom_topology.atomic_numbers[idx])
        atoms.append(
            {
                "serial": idx + 1,
                "chain": str(chain),
                "resseq": int(resseq),
                "atom_name": str(atom_name),
                "atomic_number": z,
                "element": _element_symbol_from_z(z).strip(),
                "is_heavy": bool(all_atom_topology.heavy_atom_mask[idx]),
            }
        )
    bonds_out: list[dict[str, Any]] = []
    for a1, a2 in np.asarray(getattr(all_atom_topology, "bonds", np.empty((0, 2))), dtype=np.int64).reshape(-1, 2):
        i = int(a1)
        j = int(a2)
        if i < 0 or j < 0 or i >= len(atoms) or j >= len(atoms):
            continue
        bonds_out.append(
            {
                "atom_1": i + 1,
                "atom_2": j + 1,
                "atom_1_name": atoms[i]["atom_name"],
                "atom_2_name": atoms[j]["atom_name"],
            }
        )
    return {"n_atoms": len(atoms), "atoms": atoms, "bonds": bonds_out}


def write_topology_bonds_json(all_atom_topology: Any, path: Path) -> None:
    import json

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(topology_bonds_to_jsonable(all_atom_topology), indent=2))


def load_boltz_topo(topo_npz: Path | str) -> tuple[Any, int]:
    """Load a Boltz ``Structure`` from ``structures/*.npz`` and return ``(topo, n_struct)``.

    Thin wrapper around :func:`tps_cofolding.io.boltz_npz_export.load_topo` so
    callers can import from a single subpackage.
    """
    from tps_cofolding.io.boltz_npz_export import load_topo  # noqa: PLC0415

    return load_topo(topo_npz)


def _match_pdb_to_rdkit_heavy_atoms(
    pdb_pos: np.ndarray,
    rdkit_pos: np.ndarray,
    pdb_z: np.ndarray,
    rdkit_z: np.ndarray,
) -> dict[int, int]:
    """Match PDB heavy sites to RDKit heavy atoms, forbidding element swaps."""
    if pdb_pos.shape != rdkit_pos.shape:
        raise ValueError(
            f"heavy-atom coordinate shapes differ: PDB {pdb_pos.shape}, RDKit {rdkit_pos.shape}"
        )
    if pdb_z.shape != rdkit_z.shape or pdb_z.shape != (pdb_pos.shape[0],):
        raise ValueError("atomic-number arrays must both have shape (N_heavy,)")
    from scipy.optimize import linear_sum_assignment  # noqa: PLC0415

    cost = np.linalg.norm(pdb_pos[:, None, :] - rdkit_pos[None, :, :], axis=-1)
    cost = cost.astype(np.float64, copy=False)
    cost[pdb_z[:, None] != rdkit_z[None, :]] = 1.0e9
    row_ind, col_ind = linear_sum_assignment(cost)
    if np.any(cost[row_ind, col_ind] >= 1.0e9):
        raise ValueError("no element-compatible ligand heavy-atom assignment exists")
    return {int(row_ind[k]): int(col_ind[k]) for k in range(len(row_ind))}


# ---------------------------------------------------------------------------
# Ligand hydrogen injection (RDKit constrained embedding)
# ---------------------------------------------------------------------------


def add_ligand_hydrogens(
    modeller: Any,
    ligand_smiles: dict[str, str],
    *,
    ligand_h_names_by_parent: dict[tuple[str, int, str], list[str]] | None = None,
    mol_dirs: Path | str | Sequence[Path | str] | None = None,
    ligand_ccd_by_chain: dict[str, str] | None = None,
) -> None:
    """Insert explicit-H ligand residues into *modeller* from CCD pickles or SMILES.

    ``Modeller.addHydrogens`` skips non-standard residues (e.g. ``LIG``) because
    the default residue database has no template for them.  This function:

    1. Collects the heavy-atom positions for each ligand residue from *modeller*.
    2. Loads the Boltz CCD RDKit mol (when available) and matches heavy atoms by
       exact CCD atom name; falls back to SMILES substructure / distance matching.
    3. Writes PDB coordinates onto matched RDKit atoms, relaxes H with MMFF with
       heavy atoms frozen, then rebuilds the residue using authoritative elements.
    4. Removes the heavy-atom-only residue from *modeller* and re-inserts the full-H
       version using ``Modeller.add()``.
    """
    if not ligand_smiles:
        return

    import openmm as mm  # noqa: PLC0415
    import openmm.app as app  # noqa: PLC0415
    import openmm.unit as omm_unit  # noqa: PLC0415

    try:
        from rdkit import Chem  # noqa: PLC0415
    except ImportError:
        logger.warning(
            "add_ligand_hydrogens: RDKit not available; ligand H will be missing."
        )
        return

    from tps_cofolding.io.ccd_ligand_mol import prepare_ligand_h_mol

    chain_smiles: dict[str, str] = ligand_smiles
    ccd_by_chain = ligand_ccd_by_chain or {}

    lig_residues = [
        res
        for res in modeller.topology.residues()
        if res.name == "LIG" and res.chain.id in chain_smiles
    ]

    for res in reversed(lig_residues):
        smi = chain_smiles[res.chain.id]
        chain_id = res.chain.id
        ccd_code = ccd_by_chain.get(chain_id)

        all_res_atoms = list(res.atoms())
        res_atoms = [
            atom for atom in all_res_atoms if atom.element.atomic_number > 1
        ]
        h_atoms = [
            atom for atom in all_res_atoms if atom.element.atomic_number == 1
        ]
        positions = modeller.positions
        positions_nm = positions.value_in_unit(omm_unit.nanometers)
        existing_h_positions_nm: dict[str, tuple[float, float, float]] = {}
        for atom in h_atoms:
            h_name = (getattr(atom, "name", None) or "").strip().upper()
            if not h_name:
                continue
            existing_h_positions_nm[h_name] = _coords_nm_xyz(positions_nm[atom.index])
        heavy_positions_nm = np.array(
            [_coords_nm_xyz(positions_nm[atom.index]) for atom in res_atoms],
            dtype=np.float64,
        )
        heavy_positions_ang = heavy_positions_nm * 10.0
        boltz_atom_names = [
            (getattr(atom, "name", None) or "").strip().upper() for atom in res_atoms
        ]
        # Authoritative elements from RDKit after CCD match; seed from names if needed.
        heavy_z = np.array(
            [
                Chem.GetPeriodicTable().GetAtomicNumber(
                    _element_symbol_from_z_guess(name) or "C"
                )
                for name in boltz_atom_names
            ],
            dtype=np.int64,
        )

        try:
            rdmol_h, pdb_to_rk, heavy_rk_idx = prepare_ligand_h_mol(
                heavy_positions_ang=heavy_positions_ang,
                heavy_z=heavy_z,
                boltz_atom_names=boltz_atom_names,
                smiles=smi,
                ccd_code=ccd_code,
                mol_dirs=mol_dirs,
            )
        except (ValueError, FileNotFoundError) as exc:
            logger.warning(
                "add_ligand_hydrogens: could not prepare ligand H for chain %r (%s); skipping.",
                chain_id,
                exc,
            )
            continue

        conf = rdmol_h.GetConformer()
        n_heavy_rdkit = len(heavy_rk_idx)

        new_top = app.Topology()
        new_chain = new_top.addChain(chain_id)
        new_res = new_top.addResidue(res.name, new_chain)

        element_map = {
            1: app.element.hydrogen, 6: app.element.carbon,
            7: app.element.nitrogen, 8: app.element.oxygen,
            9: app.element.fluorine, 15: app.element.phosphorus,
            16: app.element.sulfur, 17: app.element.chlorine,
            35: app.element.bromine, 53: app.element.iodine,
        }

        n_rk = rdmol_h.GetNumAtoms()
        omm_by_rk: list[Any | None] = [None] * n_rk
        h_name_by_rk_idx: dict[int, str] = {}

        # Heavy atoms: Boltz / OpenMM PDB order; elements from RDKit (authoritative).
        for pdb_i, omm_atom_src in enumerate(res_atoms):
            rk_j = pdb_to_rk[pdb_i]
            z = int(rdmol_h.GetAtomWithIdx(rk_j).GetAtomicNum())
            elem = element_map.get(z)
            if elem is None:
                sym = Chem.GetPeriodicTable().GetElementSymbol(z)
                elem = getattr(app.element, sym.lower(), app.element.carbon)
            atom_name = (getattr(omm_atom_src, "name", None) or "").strip() or f"X{rk_j}"
            omm_atom = new_top.addAtom(atom_name, elem, new_res)
            omm_by_rk[rk_j] = omm_atom

        # Hydrogens: use inventory names when provided (Boltz diffusion slots).
        parent_h_counters: dict[tuple[str, int, str], int] = defaultdict(int)
        resseq_int = int(res.id)
        for rk_atom in rdmol_h.GetAtoms():
            if rk_atom.GetAtomicNum() != 1:
                continue
            rk_idx = rk_atom.GetIdx()
            parent_rk: int | None = None
            for bond in rk_atom.GetBonds():
                nbr = bond.GetOtherAtom(rk_atom)
                if nbr.GetAtomicNum() > 1:
                    parent_rk = nbr.GetIdx()
                    break
            parent_name = ""
            if parent_rk is not None:
                for pdb_i, omm_atom_src in enumerate(res_atoms):
                    if pdb_to_rk.get(pdb_i) == parent_rk:
                        parent_name = (
                            getattr(omm_atom_src, "name", None) or ""
                        ).strip().upper()
                        break
            parent_key = (chain_id, resseq_int, parent_name)
            atom_name: str
            if ligand_h_names_by_parent and parent_name:
                names = ligand_h_names_by_parent.get(parent_key, [])
                idx = parent_h_counters[parent_key]
                if idx < len(names):
                    atom_name = names[idx]
                else:
                    atom_name = f"H{rk_idx}"
                parent_h_counters[parent_key] = idx + 1
            else:
                sym = rk_atom.GetSymbol()
                atom_name = f"{sym}{rk_idx}"
            elem = element_map[1]
            omm_atom = new_top.addAtom(atom_name, elem, new_res)
            omm_by_rk[rk_idx] = omm_atom
            h_name_by_rk_idx[rk_idx] = atom_name.strip().upper()

        if any(a is None for a in omm_by_rk):
            logger.warning(
                "add_ligand_hydrogens: incomplete OpenMM atom table; skipping H for chain %r.",
                chain_id,
            )
            continue

        new_positions_nm: list[tuple] = []
        for pdb_i, omm_atom_src in enumerate(res_atoms):
            new_positions_nm.append(_coords_nm_xyz(positions_nm[omm_atom_src.index]))
        for rk_atom in rdmol_h.GetAtoms():
            if rk_atom.GetAtomicNum() != 1:
                continue
            rk_idx = rk_atom.GetIdx()
            h_name = h_name_by_rk_idx.get(rk_idx, "")
            if h_name and h_name in existing_h_positions_nm:
                new_positions_nm.append(existing_h_positions_nm[h_name])
            else:
                pos = conf.GetAtomPosition(rk_idx)
                new_positions_nm.append((pos.x / 10.0, pos.y / 10.0, pos.z / 10.0))

        for bond in rdmol_h.GetBonds():
            a0 = omm_by_rk[bond.GetBeginAtomIdx()]
            a1 = omm_by_rk[bond.GetEndAtomIdx()]
            if a0 is None or a1 is None:
                continue
            new_top.addBond(a0, a1)

        modeller.delete(all_res_atoms)
        new_pos_q = [mm.Vec3(x, y, z) * omm_unit.nanometers for (x, y, z) in new_positions_nm]
        modeller.add(new_top, new_pos_q)

    logger.debug("add_ligand_hydrogens: processed %d ligand residue(s).", len(lig_residues))


def _element_symbol_from_z_guess(atom_name: str) -> str:
    """Best-effort element symbol from a PDB atom name (for Z seeding only)."""
    import re

    stripped = atom_name.strip().upper().lstrip("0123456789")
    if not stripped:
        return ""
    m = re.match(r"([A-Z][a-z]?)", stripped)
    if not m:
        return ""
    sym = m.group(1).upper()
    # Disambiguate common ligand names misread as metals by OpenMM.
    if sym == "CA" and stripped.startswith("CA") and len(stripped) > 2:
        return "C"
    return sym


def log_frozen_ligand_hydrogens(
    topology: Any,
    *,
    boltz_atom_keys: set[tuple[str, int, str]] | frozenset[tuple[str, int, str]],
    target_label: str = "",
) -> None:
    """Log ligand H present in OpenMM but absent from the Boltz diffusion inventory."""
    from tps_cofolding.io.all_atom_topology import _is_ligand_residue_name  # noqa: PLC0415

    frozen = 0
    for atom in topology.atoms():
        res_name = atom.residue.name or ""
        if not _is_ligand_residue_name(str(res_name)):
            continue
        sym = atom.element.symbol if atom.element is not None else ""
        if sym != "H":
            continue
        chain_id = atom.residue.chain.id or "A"
        resseq = int(atom.residue.id)
        name = str(atom.name).strip().upper()
        key = (chain_id, resseq, name)
        if key not in boltz_atom_keys:
            frozen += 1
    if frozen:
        logger.info(
            "Ligand H not diffused [%s]: %d OpenMM/RDKit hydrogen(s) have no Boltz slot "
            "(coords frozen at embed/reference during rollouts).",
            target_label or "target",
            frozen,
        )

