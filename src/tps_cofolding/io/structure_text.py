"""PDB text of a model structure: coordinates written into a Boltz topology, and ligand hydrogens added.

:func:`add_ligand_hydrogens` places the hydrogens of the ligands of such a structure.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from tps_cofolding.io.all_atom_topology import _STANDARD_PROTEIN_RESIDUES

logger = logging.getLogger(__name__)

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
    *,
    plddts: Any | None = None,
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
    plddt_t = None
    if plddts is not None:
        import torch  # noqa: PLC0415

        plddt_t = torch.as_tensor(plddts, dtype=torch.float32).reshape(-1)
    return fix_pdb_element_columns_from_structure(
        to_pdb(new_s, plddts=plddt_t, boltz2=True),
        topo,
        n_struct=n_struct,
    )


def boltz_coords_to_mmcif_string(
    topo: Any,
    n_struct: int,
    coords_angstrom: np.ndarray,
    *,
    plddts: Any | None = None,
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
    plddt_t = None
    if plddts is not None:
        import torch  # noqa: PLC0415

        plddt_t = torch.as_tensor(plddts, dtype=torch.float32).reshape(-1)
    return to_mmcif(new_s, plddts=plddt_t, boltz2=boltz2)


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
    atom_bfactors: np.ndarray | None = None,
) -> str:
    """Build a full all-atom PDB string with explicit CONECT records."""
    n_all = int(all_atom_topology.n_all)
    fc = sanitize_coords_for_pdb(coords_angstrom, n_struct=n_all)
    bfac = None
    if atom_bfactors is not None:
        bfac = np.asarray(atom_bfactors, dtype=np.float64).reshape(-1)
        if bfac.size < n_all:
            padded_b = np.zeros(n_all, dtype=np.float64)
            padded_b[: bfac.size] = np.nan_to_num(bfac, nan=0.0)
            bfac = padded_b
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
        b_val = float(bfac[idx]) if bfac is not None and np.isfinite(bfac[idx]) else 0.0
        lines.append(
            f"ATOM  {serial + 1:5d} {atom_field} {resname:>3} {str(chain or 'A')[:1]:1s}"
            f"{int(resseq):4d}    {x:8.3f}{y:8.3f}{zc:8.3f}"
            f"  1.00{b_val:6.2f}          {elem:>2s}"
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


