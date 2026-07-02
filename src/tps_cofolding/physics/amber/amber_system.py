"""OpenMM system construction for the AMBER+GB CUDA teacher."""

from __future__ import annotations

import io
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from tps_cofolding.physics.amber.amber_config import AmberGBConfig
from tps_cofolding.physics.openmm.boltz_pdb import (
    add_ligand_hydrogens,
    boltz_all_atom_to_pdb_string,
    boltz_coords_to_pdb_string,
    load_boltz_topo,
)
from tps_cofolding.physics.openmm.cv import (
    _normalized_molecule_search_dirs,
    ligand_smiles_dict_for_boltz_structure,
)
from tps_cofolding.physics.openmm.cuda_bridge_runtime import prepare_openmm_cuda_bridge_context
from tps_cofolding.physics.openmm.cuda_bridge_runtime import load_openmm_plugins_from_env

logger = logging.getLogger(__name__)

_DEVICE_INDEX_PLATFORMS = frozenset({"CUDA", "OPENCL"})


def _openmm_platform_properties(
    platform_name: str,
    cuda_device_index: int | None,
) -> dict[str, str]:
    """Return OpenMM Context properties; DeviceIndex applies only on GPU platforms."""
    props: dict[str, str] = {}
    if (
        cuda_device_index is not None
        and str(platform_name).upper() in _DEVICE_INDEX_PLATFORMS
    ):
        props["DeviceIndex"] = str(cuda_device_index)
    return props


def _validate_boltz_reference_coords(
    coords: np.ndarray,
    *,
    context: str = "Boltz reference coordinates",
) -> np.ndarray:
    """Reject placeholder topo coords that break OpenMM hydrogen placement."""
    arr = np.asarray(coords, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(
            f"{context}: expected (N, 3) coordinate array, got shape {arr.shape}"
        )
    if arr.size == 0:
        raise ValueError(f"{context}: empty coordinate array")
    if not np.isfinite(arr).all():
        raise ValueError(f"{context}: contain non-finite values")
    if float(np.max(np.abs(arr))) < 1e-6:
        raise ValueError(
            f"{context}: appear unset (all near zero); "
            "provide reference_coords_angstrom from a prepared structure cache."
        )
    return arr


def _smiles_strings_to_openff_molecules(smiles_list: list[str]) -> list[Any]:
    """Convert SMILES strings to OpenFF ``Molecule`` instances (openff-toolkit).

    The returned molecules have explicit H.  The GAFF template generator uses
    full graph isomorphism, so the topology that reaches ``createSystem`` must
    also have H for the ligand.
    """
    import sys  # noqa: PLC0415
    for _key in list(sys.modules.keys()):
        if sys.modules[_key] is None and _key.startswith("openff"):
            del sys.modules[_key]

    try:
        from openff.toolkit import Molecule as OFFMolecule  # noqa: PLC0415
    except ImportError as exc:
        msg = str(exc)
        extra = (
            " This often means openff-toolkit and openff-units are mismatched; try: "
            "conda install -c conda-forge openff-toolkit openff-units openmmforcefields"
        ) if ("openff.units" in msg or "Unit" in msg) else ""
        raise ImportError(
            "AmberGBCudaTeacher requires openff-toolkit for GAFF/SMIRNOFF "
            f"ligand templates.{extra}  Import failed: {msg}"
        ) from exc

    return [
        OFFMolecule.from_smiles(smi, allow_undefined_stereo=True) for smi in smiles_list
    ]

_STANDARD_PROTEIN_RESIDUES = {
    "ALA",
    "ARG",
    "ASN",
    "ASP",
    "CYS",
    "GLN",
    "GLU",
    "GLY",
    "HIS",
    "ILE",
    "LEU",
    "LYS",
    "MET",
    "PHE",
    "PRO",
    "SER",
    "THR",
    "TRP",
    "TYR",
    "VAL",
}


@dataclass
class AmberGBSystemBundle:
    context: Any
    topology: Any
    positions_nm: np.ndarray
    heavy_mask: np.ndarray
    all_z: np.ndarray
    heavy_z: np.ndarray
    topo: Any
    n_struct: int
    ligand_smiles: dict[str, str]
    # Per-term OpenMM force-group decomposition (term name -> force-group index).
    # Populated by :func:`_assign_force_groups`; consumed by the per-term CUDA
    # bridge path in ``AmberGBCudaTeacher.compute_force_terms_torch``.  ``None``
    # for legacy bundles that predate the decomposition.
    force_group_map: dict[str, int] | None = None
    # Static per-atom nonbonded parameters in OpenMM atom ordering (length n_omm):
    # partial charge ``q`` (e), Lennard-Jones ``sigma`` (nm), ``epsilon`` (kJ/mol).
    # Used by ``AmberGBn2RepresentationBuilder`` for the single (l=0) stream.
    atom_charges: np.ndarray | None = None
    atom_sigmas: np.ndarray | None = None
    atom_epsilons: np.ndarray | None = None


# Coarse, force-group-clean Amber+GB decomposition (no LJ/Coulomb split, no
# redundant ``total`` slot).  Each term maps to a distinct OpenMM force group so
# the CUDA bridge can evaluate per-term forces independently.
_AMBER_FORCE_TERMS: tuple[str, ...] = ("bond", "angle", "torsion", "nonbond", "gb")
_AMBER_OTHER_GROUP: int = 5


def _assign_force_groups(system: Any) -> dict[str, int]:
    """Assign one OpenMM force group per coarse Amber+GB term.

    Force groups must be set on the ``System`` *before* the ``Context`` is
    created (the context copies the system at construction).  Recognized force
    classes are routed to dedicated groups; every other force (e.g.
    ``CMMotionRemover``) goes to a shared ``_AMBER_OTHER_GROUP`` so it never
    contaminates a physics term.

    Returns
    -------
    dict[str, int]
        Mapping from term name to force-group index, restricted to the terms
        actually present in ``system``.
    """
    term_group = {
        "bond": 0,
        "angle": 1,
        "torsion": 2,
        "nonbond": 3,
        "gb": 4,
    }
    present: dict[str, int] = {}
    for force in system.getForces():
        cls = type(force).__name__
        if cls == "HarmonicBondForce":
            term = "bond"
        elif cls == "HarmonicAngleForce":
            term = "angle"
        elif cls == "PeriodicTorsionForce":
            term = "torsion"
        elif cls == "NonbondedForce":
            term = "nonbond"
        elif "GB" in cls:  # GBSAOBCForce (OBC2) or CustomGBForce (GBn2)
            term = "gb"
        else:
            force.setForceGroup(_AMBER_OTHER_GROUP)
            continue
        group = term_group[term]
        force.setForceGroup(group)
        present[term] = group
    return present


def _extract_nonbonded_params(
    system: Any,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Return static per-atom (charge_e, sigma_nm, epsilon_kJ/mol) from the NonbondedForce.

    Returns ``(None, None, None)`` when no ``NonbondedForce`` is present.
    """
    import openmm.unit as unit  # noqa: PLC0415

    nb = None
    for force in system.getForces():
        if type(force).__name__ == "NonbondedForce":
            nb = force
            break
    if nb is None:
        return None, None, None

    n = nb.getNumParticles()
    charges = np.zeros(n, dtype=np.float32)
    sigmas = np.zeros(n, dtype=np.float32)
    epsilons = np.zeros(n, dtype=np.float32)
    for i in range(n):
        q, sigma, eps = nb.getParticleParameters(i)
        charges[i] = float(q.value_in_unit(unit.elementary_charge))
        sigmas[i] = float(sigma.value_in_unit(unit.nanometer))
        epsilons[i] = float(eps.value_in_unit(unit.kilojoules_per_mole))
    return charges, sigmas, epsilons


def _format_pdb_atom_line(
    *,
    serial: int,
    name: str,
    resname: str,
    chain_id: str,
    resseq: str,
    icode: str,
    xyz: np.ndarray,
    element: str,
) -> str:
    return (
        f"ATOM  {serial:5d} {name:>4s} {resname:>3s} {chain_id:1s}"
        f"{int(resseq):4d}{icode:1s}   "
        f"{float(xyz[0]):8.3f}{float(xyz[1]):8.3f}{float(xyz[2]):8.3f}"
        f"  1.00  0.00          {element:>2s}"
    )


def _chain_has_residue_after(pdb_lines: list[str], chain_id: str, resseq_last: int) -> bool:
    """Return True when *chain_id* has any ATOM record after *resseq_last*."""
    for line in pdb_lines:
        if not line.startswith("ATOM  "):
            continue
        if line[21:22] != chain_id:
            continue
        try:
            resseq = int(line[22:26].strip())
        except ValueError:
            continue
        if resseq > resseq_last:
            return True
    return False


def _add_missing_c_terminal_oxt_to_pdb(pdb_string: str) -> str:
    """Add missing protein C-terminal OXT atoms for AMBER terminal templates."""
    lines = pdb_string.splitlines()
    residue_atoms: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    protein_order_by_chain: dict[str, list[tuple[str, str, str, str]]] = {}
    max_serial = 0
    for idx, line in enumerate(lines):
        if not line.startswith("ATOM  "):
            continue
        try:
            max_serial = max(max_serial, int(line[6:11]))
        except ValueError:
            pass
        resname = line[17:20].strip()
        if resname not in _STANDARD_PROTEIN_RESIDUES:
            continue
        chain_id = line[21:22]
        resseq = line[22:26].strip()
        icode = line[26:27]
        key = (chain_id, resseq, icode, resname)
        atom_name = line[12:16].strip()
        atom_entry = residue_atoms.setdefault(
            key,
            {"last_idx": idx, "atoms": {}, "line": line},
        )
        atom_entry["last_idx"] = idx
        atom_entry["atoms"][atom_name] = np.array(
            [
                float(line[30:38]),
                float(line[38:46]),
                float(line[46:54]),
            ],
            dtype=np.float64,
        )
        chain_order = protein_order_by_chain.setdefault(chain_id, [])
        if key not in chain_order:
            chain_order.append(key)

    insertions: dict[int, list[str]] = {}
    serial = max_serial
    for chain_order in protein_order_by_chain.values():
        if not chain_order:
            continue
        key = chain_order[-1]
        entry = residue_atoms[key]
        atoms = entry["atoms"]
        if "OXT" in atoms or "C" not in atoms or "O" not in atoms:
            continue
        chain_id, resseq, icode, resname = key
        try:
            resseq_i = int(resseq)
        except ValueError:
            continue
        if _chain_has_residue_after(lines, chain_id, resseq_i):
            continue
        c = atoms["C"]
        o = atoms["O"]
        direction = c - o
        norm = float(np.linalg.norm(direction))
        if norm < 1.0e-6:
            direction = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        else:
            direction = direction / norm
        oxt = c + 1.24 * direction
        serial += 1
        line = _format_pdb_atom_line(
            serial=serial,
            name="OXT",
            resname=resname,
            chain_id=chain_id,
            resseq=resseq,
            icode=icode,
            xyz=oxt,
            element="O",
        )
        insertions.setdefault(int(entry["last_idx"]), []).append(line)

    if not insertions:
        return pdb_string
    out: list[str] = []
    for idx, line in enumerate(lines):
        out.append(line)
        out.extend(insertions.get(idx, []))
    return "\n".join(out) + "\n"


@dataclass(frozen=True)
class GeometryViolation:
    """Coincident or too-close atom pair in an OpenMM modeller."""

    dist_angstrom: float
    atom_i: str
    atom_j: str


def _assign_cysteine_variants_in_pdb(
    pdb_string: str,
    *,
    max_sg_distance_angstrom: float = 2.2,
) -> str:
    """Assign AMBER cysteine variants before ``addHydrogens`` / ``createSystem``.

    - SG–SG pairs within ``max_sg_distance_angstrom`` → **CYX** (disulfide)
    - Remaining **CYS** are left unchanged so ``addHydrogens`` can protonate them.
      Renaming to **CYM** breaks OpenMM peptide-bond inference on large antibodies.
    """
    lines = pdb_string.splitlines()
    sg_coords: dict[tuple[str, str, str], np.ndarray] = {}

    for line in lines:
        if not line.startswith("ATOM  "):
            continue
        resname = line[17:20].strip()
        if resname not in ("CYS", "CYX", "CYM"):
            continue
        chain_id = line[21:22]
        resseq = line[22:26].strip()
        icode = line[26:27]
        res_key = (chain_id, resseq, icode)
        atom_name = line[12:16].strip()
        if atom_name == "SG":
            sg_coords[res_key] = np.array(
                [float(line[30:38]), float(line[38:46]), float(line[46:54])],
                dtype=np.float64,
            )

    disulfide_residues: set[tuple[str, str, str]] = set()
    if len(sg_coords) >= 2:
        res_keys = list(sg_coords.keys())
        threshold = float(max_sg_distance_angstrom)
        for i, key_i in enumerate(res_keys):
            for key_j in res_keys[i + 1 :]:
                dist = float(np.linalg.norm(sg_coords[key_i] - sg_coords[key_j]))
                if dist < threshold:
                    disulfide_residues.add(key_i)
                    disulfide_residues.add(key_j)

    if not disulfide_residues:
        return pdb_string

    out: list[str] = []
    cyx_records = 0
    for line in lines:
        if line.startswith("ATOM  "):
            resname = line[17:20].strip()
            if resname == "CYS":
                chain_id = line[21:22]
                resseq = line[22:26].strip()
                icode = line[26:27]
                res_key = (chain_id, resseq, icode)
                if res_key in disulfide_residues:
                    line = line[:17] + "CYX" + line[20:]
                    cyx_records += 1
        out.append(line)

    if cyx_records:
        logger.debug(
            "Cysteine variants: CYX=%d atom records (%d residues).",
            cyx_records,
            len(disulfide_residues),
        )
    return "\n".join(out) + ("\n" if pdb_string.endswith("\n") else "")


def _assign_disulfide_cysteine_variants_in_pdb(
    pdb_string: str,
    *,
    max_sg_distance_angstrom: float = 2.2,
) -> str:
    """Backward-compatible alias for :func:`_assign_cysteine_variants_in_pdb`."""
    return _assign_cysteine_variants_in_pdb(
        pdb_string,
        max_sg_distance_angstrom=max_sg_distance_angstrom,
    )


def _atom_label(atom: Any) -> str:
    res = atom.residue
    return (
        f"{res.chain.id}:{res.name}{res.id}:{atom.name}"
    )


def _modeller_positions_angstrom(modeller: Any) -> np.ndarray:
    import openmm.unit as unit  # noqa: PLC0415

    positions_nm = np.asarray(
        modeller.positions.value_in_unit(unit.nanometers),
        dtype=np.float64,
    )
    return positions_nm * 10.0


def _set_modeller_positions_angstrom(modeller: Any, positions_ang: np.ndarray) -> None:
    import openmm.unit as unit  # noqa: PLC0415

    modeller.positions = positions_ang / 10.0 * unit.nanometers


def _min_inter_set_distance(
    pos_a: np.ndarray,
    pos_b: np.ndarray,
) -> float:
    if pos_a.shape[0] == 0 or pos_b.shape[0] == 0:
        return float("inf")
    try:
        from scipy.spatial import cKDTree  # noqa: PLC0415

        if pos_a.shape[0] <= pos_b.shape[0]:
            tree = cKDTree(pos_a)
            dists, _ = tree.query(pos_b, k=1)
        else:
            tree = cKDTree(pos_b)
            dists, _ = tree.query(pos_a, k=1)
        return float(np.min(dists))
    except ImportError:
        min_dist = float("inf")
        for pa in pos_a:
            for pb in pos_b:
                min_dist = min(min_dist, float(np.linalg.norm(pa - pb)))
        return min_dist


def _radius_of_gyration(pos: np.ndarray) -> float:
    if pos.shape[0] == 0:
        return 0.0
    com = pos.mean(axis=0)
    return float(np.sqrt(np.mean(np.sum((pos - com) ** 2, axis=1))))


def separate_overlapping_protein_chains(
    modeller: Any,
    *,
    exclude_chain_ids: set[str] | None = None,
    min_inter_chain_dist_angstrom: float = 5.0,
    com_margin_angstrom: float = 20.0,
) -> list[str]:
    """Translate superimposed protein chains apart (Boltz homomer artifact).

    When Boltz cofolds a homodimer without multimer constraints, both chains can
    land on identical coordinates. OpenMM ``addHydrogens`` then fails with
    ``0.0 cannot be raised to a negative power``.
    """
    exclude = exclude_chain_ids or set()
    positions_ang = _modeller_positions_angstrom(modeller)
    atoms = list(modeller.topology.atoms())
    chain_to_indices: dict[str, list[int]] = {}
    for i, atom in enumerate(atoms):
        chain_id = atom.residue.chain.id
        if chain_id in exclude:
            continue
        chain_to_indices.setdefault(chain_id, []).append(i)

    chain_ids = sorted(chain_to_indices)
    if len(chain_ids) < 2:
        return []

    moved: list[str] = []
    anchored = [chain_ids[0]]
    for chain_id in chain_ids[1:]:
        idx_b = chain_to_indices[chain_id]
        pos_b = positions_ang[idx_b]
        min_dist = min(
            _min_inter_set_distance(positions_ang[chain_to_indices[anch]], pos_b)
            for anch in anchored
        )
        anchored_idx = [i for anch in anchored for i in chain_to_indices[anch]]
        com_anchor = positions_ang[anchored_idx].mean(axis=0)
        com_b = pos_b.mean(axis=0)
        direction = com_b - com_anchor
        dir_norm = float(np.linalg.norm(direction))
        if min_dist >= min_inter_chain_dist_angstrom:
            anchored.append(chain_id)
            continue
        # Native multichain complexes (e.g. antibody H+L) can have interface atom
        # pairs closer than min_inter_chain_dist while COMs remain well separated.
        if dir_norm >= com_margin_angstrom:
            anchored.append(chain_id)
            continue

        rg_anchor = _radius_of_gyration(positions_ang[anchored_idx])
        rg_b = _radius_of_gyration(pos_b)
        if dir_norm < 1.0:
            direction = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        else:
            direction = direction / dir_norm

        target_sep = rg_anchor + rg_b + float(com_margin_angstrom)
        current_sep = dir_norm
        shift = max(target_sep - current_sep, min_inter_chain_dist_angstrom)
        positions_ang[idx_b] = pos_b + direction * shift
        moved.append(chain_id)
        anchored.append(chain_id)

    if moved:
        _set_modeller_positions_angstrom(modeller, positions_ang)
    return moved


def audit_modeller_geometry(
    modeller: Any,
    *,
    min_dist_angstrom: float = 0.05,
    max_report: int = 10,
) -> list[GeometryViolation]:
    """Return atom pairs closer than ``min_dist_angstrom`` (excluding identical index)."""
    import openmm.unit as unit  # noqa: PLC0415

    positions_nm = np.asarray(
        modeller.positions.value_in_unit(unit.nanometers),
        dtype=np.float64,
    )
    positions_ang = positions_nm * 10.0
    n_atoms = positions_ang.shape[0]
    if n_atoms < 2:
        return []

    atoms = list(modeller.topology.atoms())
    try:
        from scipy.spatial import cKDTree  # noqa: PLC0415

        tree = cKDTree(positions_ang)
        pairs = tree.query_pairs(r=min_dist_angstrom - 1.0e-12, eps=0.0)
        dists: list[tuple[float, int, int]] = []
        for i, j in pairs:
            dist = float(np.linalg.norm(positions_ang[i] - positions_ang[j]))
            if dist < min_dist_angstrom:
                dists.append((dist, i, j))
    except ImportError:
        dists = []
        for i in range(n_atoms):
            for j in range(i + 1, n_atoms):
                dist = float(np.linalg.norm(positions_ang[i] - positions_ang[j]))
                if dist < min_dist_angstrom:
                    dists.append((dist, i, j))

    dists.sort(key=lambda x: x[0])
    violations: list[GeometryViolation] = []
    for dist, i, j in dists[:max_report]:
        violations.append(
            GeometryViolation(
                dist_angstrom=dist,
                atom_i=_atom_label(atoms[i]),
                atom_j=_atom_label(atoms[j]),
            )
        )
    return violations


def _format_geometry_violations(
    violations: list[GeometryViolation],
    *,
    total_count: int | None = None,
) -> str:
    lines = [
        f"  {v.dist_angstrom:.4g} Å  {v.atom_i}  <->  {v.atom_j}"
        for v in violations
    ]
    header = (
        f"{total_count} geometry violation(s) (< threshold); showing {len(violations)}:"
        if total_count is not None and total_count > len(violations)
        else f"{len(violations)} geometry violation(s):"
    )
    return header + "\n" + "\n".join(lines)


def separate_coincident_modeller_atoms(
    modeller: Any,
    *,
    min_dist_angstrom: float = 0.05,
    separation_angstrom: float = 0.1,
    max_passes: int = 30,
    overlap_query_angstrom: float = 1.0e-4,
) -> int:
    """Nudge overlapping atom pairs apart; returns number of pairs separated.

    Only pairs closer than ``overlap_query_angstrom`` are moved (default 1e-4 Å).
    This targets Boltz duplicate coordinates without disturbing legitimate contacts.
    """
    positions_ang = _modeller_positions_angstrom(modeller)
    n_separated = 0
    query_r = float(overlap_query_angstrom)

    for _ in range(max_passes):
        try:
            from scipy.spatial import cKDTree  # noqa: PLC0415

            tree = cKDTree(positions_ang)
            pairs = list(tree.query_pairs(r=query_r, eps=0.0))
        except ImportError:
            pairs = []
            n_atoms = positions_ang.shape[0]
            for i in range(n_atoms):
                for j in range(i + 1, n_atoms):
                    dist = float(np.linalg.norm(positions_ang[j] - positions_ang[i]))
                    if dist < query_r:
                        pairs.append((i, j))

        if not pairs:
            break

        moved = False
        for i, j in pairs:
            delta = positions_ang[j] - positions_ang[i]
            dist = float(np.linalg.norm(delta))
            if dist >= query_r:
                continue
            if dist < 1.0e-12:
                direction = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            else:
                direction = delta / dist
            shift = 0.5 * separation_angstrom * direction
            positions_ang[i] -= shift
            positions_ang[j] += shift
            n_separated += 1
            moved = True
        if not moved:
            break

    _set_modeller_positions_angstrom(modeller, positions_ang)
    return n_separated


def _atom_index_by_label(modeller: Any) -> dict[str, int]:
    return {_atom_label(atom): i for i, atom in enumerate(modeller.topology.atoms())}


def _nudge_atom_pair(
    positions_ang: np.ndarray,
    i: int,
    j: int,
    *,
    separation_angstrom: float,
) -> None:
    delta = positions_ang[j] - positions_ang[i]
    dist = float(np.linalg.norm(delta))
    if dist < 1.0e-12:
        direction = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        direction = delta / dist
    shift = 0.5 * float(separation_angstrom) * direction
    positions_ang[i] -= shift
    positions_ang[j] += shift


def clear_exact_overlaps(
    modeller: Any,
    *,
    max_rounds: int = 100,
    separation_angstrom: float = 0.5,
    overlap_threshold_angstrom: float = 1.0e-3,
) -> None:
    """Remove duplicate coordinates required for OpenMM ``addHydrogens``."""
    for round_i in range(max_rounds):
        n_sep = separate_coincident_modeller_atoms(
            modeller,
            separation_angstrom=separation_angstrom,
            overlap_query_angstrom=overlap_threshold_angstrom,
            max_passes=50,
        )
        violations = audit_modeller_geometry(
            modeller,
            min_dist_angstrom=overlap_threshold_angstrom,
            max_report=20,
        )
        if not violations:
            return

        by_label = _atom_index_by_label(modeller)
        positions_ang = _modeller_positions_angstrom(modeller)
        n_nudged = 0
        for violation in violations:
            i = by_label.get(violation.atom_i)
            j = by_label.get(violation.atom_j)
            if i is None or j is None:
                continue
            _nudge_atom_pair(
                positions_ang,
                i,
                j,
                separation_angstrom=separation_angstrom,
            )
            n_nudged += 1
        if n_nudged:
            _set_modeller_positions_angstrom(modeller, positions_ang)

        if n_sep == 0 and n_nudged == 0:
            break
        logger.debug(
            "clear_exact_overlaps round %d: kd_sep=%d targeted_nudges=%d.",
            round_i + 1,
            n_sep,
            n_nudged,
        )

    violations = audit_modeller_geometry(
        modeller,
        min_dist_angstrom=overlap_threshold_angstrom,
        max_report=10,
    )
    if violations:
        raise ValueError(
            "Exact atom overlaps remain before addHydrogens:\n"
            + _format_geometry_violations(violations)
        )


def resolve_modeller_geometry(
    modeller: Any,
    *,
    min_dist_angstrom: float = 0.05,
    auto_separate: bool = True,
    separation_angstrom: float = 0.1,
    max_passes: int = 30,
    max_rounds: int = 10,
    max_report: int = 10,
) -> None:
    """Audit modeller geometry; optionally separate overlaps; fail if still too close."""
    for _ in range(max_rounds):
        violations = audit_modeller_geometry(
            modeller,
            min_dist_angstrom=min_dist_angstrom,
            max_report=max_report,
        )
        if not violations:
            return
        if not auto_separate:
            break
        n_sep = separate_coincident_modeller_atoms(
            modeller,
            min_dist_angstrom=min_dist_angstrom,
            separation_angstrom=separation_angstrom,
            max_passes=max_passes,
            overlap_query_angstrom=min_dist_angstrom,
        )
        if n_sep == 0:
            break

    violations = audit_modeller_geometry(
        modeller,
        min_dist_angstrom=min_dist_angstrom,
        max_report=max_report,
    )
    if violations:
        raise ValueError(
            "Modeller geometry check failed before createSystem:\n"
            + _format_geometry_violations(violations)
        )


def _amber_forcefield_paths(config: AmberGBConfig) -> list[str]:
    if config.ff_name == "ff14SB":
        protein_xml = "amber14/protein.ff14SB.xml"
    elif config.ff_name == "ff19SB":
        protein_xml = "amber19/protein.ff19SB.xml"
    elif config.ff_name == "ff99SBildn":
        protein_xml = "amber/ff99SBildn.xml"
    elif config.ff_name == "ff96":
        protein_xml = "amber96.xml"
    else:  # guarded by config
        raise ValueError(f"Unsupported AMBER protein force field: {config.ff_name}")

    if config.gb_model == "OBC1":
        gb_xml = "implicit/obc1.xml"
    elif config.gb_model == "OBC2":
        gb_xml = "implicit/obc2.xml"
    elif config.gb_model == "GBNeck2":
        gb_xml = "implicit/gbn2.xml"
    else:  # guarded by config
        raise ValueError(f"Unsupported AMBER GB model: {config.gb_model}")
    return [protein_xml, gb_xml]


def _register_ligand_templates(
    ff: Any,
    ligand_smiles: dict[str, str],
    ligand_ff: str,
    ligand_ff_cache: str | None = None,
) -> None:
    if not ligand_smiles:
        return
    off_mols = _smiles_strings_to_openff_molecules(list(ligand_smiles.values()))
    try:
        from openmmforcefields.generators import GAFFTemplateGenerator  # noqa: PLC0415

        generator = GAFFTemplateGenerator(
            molecules=off_mols,
            forcefield=ligand_ff,
            cache=ligand_ff_cache,
        )
        ff.registerTemplateGenerator(generator.generator)
        logger.info("Registered %d ligand(s) with %s.", len(off_mols), ligand_ff)
        return
    except Exception as gaff_exc:  # noqa: BLE001
        try:
            from openmmforcefields.generators import SMIRNOFFTemplateGenerator  # noqa: PLC0415

            generator = SMIRNOFFTemplateGenerator(
                molecules=off_mols,
                forcefield="openff-2.0.0.offxml",
            )
            ff.registerTemplateGenerator(generator.generator)
            logger.info("Registered %d ligand(s) with SMIRNOFF (GAFF unavailable).", len(off_mols))
        except Exception as smirnoff_exc:  # noqa: BLE001
            raise ImportError(
                "Failed to register ligand templates for AMBER+GB. "
                f"GAFF error: {gaff_exc}; SMIRNOFF error: {smirnoff_exc}"
            ) from smirnoff_exc


def _assign_disulfide_cyx_variants_in_modeller(
    modeller: Any,
    *,
    max_sg_distance_angstrom: float = 2.2,
) -> set[Any]:
    """Prepare disulfide cysteines for AMBER ``CYX`` template matching.

    OpenMM's ``PDBFile`` maps ``CYX`` records back to ``CYS``, so variant
    assignment must happen on the in-memory topology after ``addHydrogens``.
    Returns the set of disulfide :class:`openmm.app.Topology.Residue` objects.
    """
    positions_ang = _modeller_positions_angstrom(modeller)
    sg_entries: list[tuple[Any, Any, np.ndarray]] = []
    for atom in modeller.topology.atoms():
        if atom.name == "SG" and atom.residue.name in ("CYS", "CYX", "CYM"):
            sg_entries.append((atom.residue, atom, positions_ang[atom.index]))

    disulfide_residues: set[Any] = set()
    disulfide_keys: set[tuple[str, str]] = set()
    threshold = float(max_sg_distance_angstrom)
    for i, (res_i, atom_i, coord_i) in enumerate(sg_entries):
        for res_j, atom_j, coord_j in sg_entries[i + 1 :]:
            if float(np.linalg.norm(coord_i - coord_j)) >= threshold:
                continue
            disulfide_keys.add((res_i.chain.id, res_i.id))
            disulfide_keys.add((res_j.chain.id, res_j.id))
            key = (min(atom_i.index, atom_j.index), max(atom_i.index, atom_j.index))
            existing = {
                (min(b[0].index, b[1].index), max(b[0].index, b[1].index))
                for b in modeller.topology.bonds()
            }
            if key not in existing:
                modeller.topology.addBond(atom_i, atom_j)

    hg_atoms = [
        atom
        for atom in modeller.topology.atoms()
        if (atom.residue.chain.id, atom.residue.id) in disulfide_keys
        and atom.name in ("HG", "OXT")
    ]
    if hg_atoms:
        modeller.delete(hg_atoms)

    for residue in modeller.topology.residues():
        if (residue.chain.id, residue.id) in disulfide_keys:
            residue.name = "CYX"
            disulfide_residues.add(residue)

    if disulfide_residues:
        logger.debug(
            "Assigned CYX variant to %d disulfide cysteine residue(s).",
            len(disulfide_residues),
        )
    return disulfide_residues


def _strip_hydrogens_from_cyx_residues(modeller: Any) -> None:
    """Remove thiol protons from CYX residues (keep backbone/sidechain H)."""
    h_atoms = [
        atom
        for atom in modeller.topology.atoms()
        if atom.residue.name == "CYX"
        and atom.name in ("HG", "HG1")
    ]
    if h_atoms:
        modeller.delete(h_atoms)


def _ionized_protein_variant_list(modeller: Any) -> list[str | None]:
    """Per-residue OpenMM variants forcing pH-7 deprotonated Asp/Glu (GLU/ASP).

    wwPDB CCD inventory slots include neutral-carboxylate H (HE2/HD2) that would
    otherwise auto-match GLH/ASH or fail at termini; explicit variants remove the
    extra H and select ionized ff14SB templates (including CGLU/CASP at termini).
    """
    variants: list[str | None] = []
    for res in modeller.topology.residues():
        name = str(res.name).strip().upper()
        if name in ("GLU", "GLH"):
            variants.append("GLU")
        elif name in ("ASP", "ASH"):
            variants.append("ASP")
        else:
            variants.append(None)
    return variants


def _strip_carboxylate_policy_hydrogens(modeller: Any) -> None:
    """Remove CCD-inventory neutral carboxylate H before ionized ff14SB placement."""
    to_delete = [
        atom
        for atom in modeller.topology.atoms()
        if (
            str(atom.residue.name).upper() in ("GLU", "GLH")
            and str(atom.name).upper() == "HE2"
        )
        or (
            str(atom.residue.name).upper() in ("ASP", "ASH")
            and str(atom.name).upper() == "HD2"
        )
    ]
    if to_delete:
        modeller.delete(to_delete)


def _add_hydrogens_with_geometry_guard(modeller: Any, ff: Any, *, pH: float = 7.0) -> None:
    """Call OpenMM ``addHydrogens``; map failures to unscoreable geometry errors."""
    import openmm as mm  # noqa: PLC0415

    _strip_carboxylate_policy_hydrogens(modeller)
    variants = _ionized_protein_variant_list(modeller)
    try:
        modeller.addHydrogens(ff, pH=pH, variants=variants)
    except (mm.OpenMMException, ValueError, ZeroDivisionError) as exc:
        raise ValueError(
            f"Modeller geometry check failed: addHydrogens: {exc}"
        ) from exc


def _add_hydrogens_for_amber(
    modeller: Any,
    ff: Any,
    ligand_smiles: dict[str, str],
    *,
    ligand_h_names_by_parent: dict[tuple[str, int, str], list[str]] | None = None,
    mol_dirs: Path | str | Sequence[Path | str] | None = None,
    ligand_ccd_by_chain: dict[str, str] | None = None,
) -> tuple[Any, set[Any]]:
    """Add protein and ligand hydrogens without AMBER matching ligand too early."""
    ligand_chain_ids = set(ligand_smiles) if ligand_smiles else set()
    disulfide_residues: set[Any] = set()
    moved_chains = separate_overlapping_protein_chains(
        modeller,
        exclude_chain_ids=ligand_chain_ids,
    )
    if moved_chains:
        logger.warning(
            "Translated superimposed protein chain(s) %s apart for Amber build "
            "(Boltz homomer overlap).",
            ", ".join(moved_chains),
        )

    if not ligand_smiles:
        clear_exact_overlaps(modeller)
        _add_hydrogens_with_geometry_guard(modeller, ff)
        disulfide_residues = _assign_disulfide_cyx_variants_in_modeller(modeller)
        return modeller, disulfide_residues

    protein_modeller = type(modeller)(modeller.topology, modeller.positions)
    protein_modeller.delete(
        [atom for atom in protein_modeller.topology.atoms() if atom.residue.chain.id in ligand_chain_ids]
    )
    clear_exact_overlaps(protein_modeller)
    _add_hydrogens_with_geometry_guard(protein_modeller, ff)
    disulfide_residues = _assign_disulfide_cyx_variants_in_modeller(protein_modeller)

    ligand_modeller = type(modeller)(modeller.topology, modeller.positions)
    ligand_modeller.delete(
        [atom for atom in ligand_modeller.topology.atoms() if atom.residue.chain.id not in ligand_chain_ids]
    )
    clear_exact_overlaps(ligand_modeller)
    add_ligand_hydrogens(
        ligand_modeller,
        ligand_smiles,
        ligand_h_names_by_parent=ligand_h_names_by_parent,
        mol_dirs=mol_dirs,
        ligand_ccd_by_chain=ligand_ccd_by_chain,
    )
    protein_modeller.add(ligand_modeller.topology, ligand_modeller.positions)
    return protein_modeller, disulfide_residues


def _cyx_residue_templates_for_topology(topology: Any, ff: Any) -> dict[Any, str]:
    """Map CYX topology residues to explicit ff14SB templates for ``createSystem``."""
    cyx = "CYX" if "CYX" in ff._templates else None
    if cyx is None:
        return {}
    return {res: cyx for res in topology.residues() if res.name == "CYX"}


_CYSTEINE_FAMILY_TEMPLATE_NAMES: tuple[str, ...] = (
    "CYS",
    "CYM",
    "CYX",
    "NCYS",
    "NCYX",
    "CCYS",
    "CCYX",
)


def _cys_residue_has_thiol_proton(residue: Any) -> bool:
    """True when a cysteine residue still carries a thiol proton (HG)."""
    return any(atom.name in ("HG", "HG1") for atom in residue.atoms())


def _residue_atom_name_set(residue: Any) -> frozenset[str]:
    """Return the set of atom names present on *residue*."""
    return frozenset(atom.name for atom in residue.atoms())


def _atom_is_heavy(atom: Any) -> bool:
    """True for non-hydrogen atoms (including unknown element)."""
    element = getattr(atom, "element", None)
    if element is None:
        return atom.name not in ("H", "HG", "HG1", "HA", "HB2", "HB3", "HD1", "HD2", "HE1", "HE2", "HZ", "HH")
    return element.symbol.upper() != "H"


def _residue_heavy_atom_name_set(residue: Any) -> frozenset[str]:
    """Return heavy-atom names present on *residue*."""
    return frozenset(atom.name for atom in residue.atoms() if _atom_is_heavy(atom))


def _cysteine_family_template_heavy_atom_sets(
    ff: Any,
) -> dict[str, frozenset[str]]:
    """Map cysteine-family FF template names to heavy-atom name sets."""
    heavy_sets: dict[str, frozenset[str]] = {}
    templates = getattr(ff, "_templates", {})
    for name in _CYSTEINE_FAMILY_TEMPLATE_NAMES:
        tmpl = templates.get(name)
        if tmpl is None:
            continue
        heavy_sets[name] = frozenset(
            atom.name for atom in tmpl.atoms if _atom_is_heavy(atom)
        )
    return heavy_sets


def _cysteine_family_template_atom_sets(ff: Any) -> dict[str, frozenset[str]]:
    """Map cysteine-family FF template names to their atom-name sets."""
    family_sets: dict[str, frozenset[str]] = {}
    templates = getattr(ff, "_templates", {})
    for name in _CYSTEINE_FAMILY_TEMPLATE_NAMES:
        tmpl = templates.get(name)
        if tmpl is None:
            continue
        family_sets[name] = frozenset(atom.name for atom in tmpl.atoms)
    return family_sets


def _is_cysteine_family_residue(
    residue: Any,
    family_sets: dict[str, frozenset[str]],
) -> bool:
    """True when *residue* is a cysteine variant by name or atom inventory."""
    if residue.name in family_sets:
        return True
    atom_set = _residue_atom_name_set(residue)
    return any(atom_set == template_atoms for template_atoms in family_sets.values())


def _assign_cysteine_template_for_residue(
    residue: Any,
    *,
    family_sets: dict[str, frozenset[str]],
    family_heavy_sets: dict[str, frozenset[str]],
    disulfide_set: set[Any],
) -> str | None:
    """Pick the unique cysteine-family template for *residue*, if any."""
    residue_atoms = _residue_atom_name_set(residue)
    exact_matches = [
        name for name, template_atoms in family_sets.items()
        if template_atoms == residue_atoms
    ]
    if len(exact_matches) == 1:
        return exact_matches[0]
    if len(exact_matches) > 1 and residue.name in exact_matches:
        return residue.name
    if len(exact_matches) > 1:
        return exact_matches[0]

    residue_heavy = _residue_heavy_atom_name_set(residue)
    heavy_matches = [
        name for name, template_heavy in family_heavy_sets.items()
        if template_heavy == residue_heavy
    ]
    if len(heavy_matches) == 1:
        return heavy_matches[0]
    if len(heavy_matches) > 1 and residue.name in heavy_matches:
        return residue.name
    if len(heavy_matches) > 1:
        return heavy_matches[0]

    cym = "CYM" if "CYM" in family_sets else None
    cyx = "CYX" if "CYX" in family_sets else None
    cys = "CYS" if "CYS" in family_sets else None
    if residue in disulfide_set or residue.name == "CYX":
        return cyx
    if _cys_residue_has_thiol_proton(residue) and cys is not None:
        return cys
    if cym is not None:
        return cym
    return None


def _cysteine_residue_templates_for_topology(
    topology: Any,
    ff: Any,
    disulfide_residues: set[Any] | None = None,
) -> dict[Any, str]:
    """Assign explicit cysteine-family templates for GB99dms ``createSystem``.

    Prefer exact atom-name-set matches against force-field templates; when
    hydrogens were stripped (e.g. CYX after ``_strip_hydrogens_from_cyx_residues``),
    fall back to heavy-atom matching, then disulfide/thiol heuristics.
    """
    cym = "CYM" if "CYM" in ff._templates else None
    cyx = "CYX" if "CYX" in ff._templates else None
    if cym is None or cyx is None:
        return _cyx_residue_templates_for_topology(topology, ff)

    family_sets = _cysteine_family_template_atom_sets(ff)
    family_heavy_sets = _cysteine_family_template_heavy_atom_sets(ff)
    disulfide_set = set(disulfide_residues or ())
    templates: dict[Any, str] = {}
    for residue in topology.residues():
        if not _is_cysteine_family_residue(residue, family_sets):
            continue
        template_name = _assign_cysteine_template_for_residue(
            residue,
            family_sets=family_sets,
            family_heavy_sets=family_heavy_sets,
            disulfide_set=disulfide_set,
        )
        if template_name is not None:
            templates[residue] = template_name
    return templates


def _amber_gb_bundle_from_modeller(
    modeller: Any,
    *,
    ff: Any,
    topo: Any,
    n_struct: int,
    ligand_smiles: dict[str, str],
    config: AmberGBConfig,
    disulfide_residues: set[Any] | None = None,
) -> AmberGBSystemBundle:
    """Create an OpenMM CUDA context from a prepared Modeller (shared tail)."""
    import openmm as mm  # noqa: PLC0415
    import openmm.app as app  # noqa: PLC0415
    import openmm.unit as unit  # noqa: PLC0415

    resolve_modeller_geometry(modeller)
    constraints = app.HBonds if config.constraints_h_bonds else None
    residue_templates = _cysteine_residue_templates_for_topology(
        modeller.topology,
        ff,
        disulfide_residues,
    )
    _strip_hydrogens_from_cyx_residues(modeller)
    system = ff.createSystem(
        modeller.topology,
        nonbondedMethod=app.NoCutoff,
        constraints=constraints,
        rigidWater=True,
        ignoreExternalBonds=True,
        soluteDielectric=float(config.interior_dielectric),
        solventDielectric=float(config.solvent_dielectric),
        implicitSolventKappa=float(config.implicit_solvent_kappa_per_nm),
        residueTemplates=residue_templates,
    )

    force_group_map = _assign_force_groups(system)
    atom_charges, atom_sigmas, atom_epsilons = _extract_nonbonded_params(system)

    integrator = mm.VerletIntegrator(1.0 * unit.femtoseconds)
    props = _openmm_platform_properties(config.platform, config.cuda_device_index)
    platform = mm.Platform.getPlatformByName(config.platform)
    context = mm.Context(system, integrator, platform, props) if props else mm.Context(
        system, integrator, platform
    )
    context.setPositions(modeller.positions)

    positions_nm = np.asarray(
        modeller.positions.value_in_unit(unit.nanometers),
        dtype=np.float32,
    )
    all_z: list[int] = []
    heavy_mask: list[bool] = []
    for atom in modeller.topology.atoms():
        z = 0 if atom.element is None else int(atom.element.atomic_number)
        all_z.append(z)
        heavy_mask.append(z > 1 and atom.name != "OXT")
    heavy_mask_arr = np.asarray(heavy_mask, dtype=bool)
    all_z_arr = np.asarray(all_z, dtype=np.int64)
    return AmberGBSystemBundle(
        context=context,
        topology=modeller.topology,
        positions_nm=positions_nm,
        heavy_mask=heavy_mask_arr,
        all_z=all_z_arr,
        heavy_z=all_z_arr[heavy_mask_arr],
        topo=topo,
        n_struct=n_struct,
        ligand_smiles=ligand_smiles,
        force_group_map=force_group_map,
        atom_charges=atom_charges,
        atom_sigmas=atom_sigmas,
        atom_epsilons=atom_epsilons,
    )


def build_amber_gb_system_from_pdb(
    pdb_path: Path | str,
    config: AmberGBConfig,
) -> AmberGBSystemBundle:
    """Build AMBER+GB from a prepared all-atom PDB (no Boltz/CCD protonation logic).

    Intended for capped peptides and other small systems where the input PDB
    already contains the correct hydrogen coordinates and residue templates.
    """
    import openmm as mm  # noqa: PLC0415
    import openmm.app as app  # noqa: PLC0415
    import openmm.unit as unit  # noqa: PLC0415

    load_openmm_plugins_from_env(mm)
    prepare_openmm_cuda_bridge_context(
        enabled=config.use_cuda_bridge,
        platform=config.platform,
    )

    pdb = app.PDBFile(str(pdb_path))
    modeller = app.Modeller(pdb.topology, pdb.positions)
    ff = app.ForceField(*_amber_forcefield_paths(config))
    return _amber_gb_bundle_from_modeller(
        modeller,
        ff=ff,
        topo=None,
        n_struct=1,
        ligand_smiles={},
        config=config,
        disulfide_residues=None,
    )


def build_amber_gb_system_from_all_atom_inventory(
    all_atom_topology: Any,
    topo_npz: Path | str,
    mol_dir: Path | str | Sequence[Path | str] | None,
    config: AmberGBConfig,
    reference_coords_angstrom: np.ndarray,
) -> AmberGBSystemBundle:
    """Build AMBER+GB from full CCD inventory coords.

    Uses ``residue_contiguous`` PDB export so OpenMM sees per-residue H atoms, then
    ``addHydrogens`` only for slots missing from inventory (e.g. histidine).
    """
    import openmm.app as app  # noqa: PLC0415

    import openmm as mm  # noqa: PLC0415

    load_openmm_plugins_from_env(mm)
    prepare_openmm_cuda_bridge_context(
        enabled=config.use_cuda_bridge,
        platform=config.platform,
    )

    topo, n_struct = load_boltz_topo(topo_npz)
    ligand_smiles = ligand_smiles_dict_for_boltz_structure(
        topo, _normalized_molecule_search_dirs(mol_dir)
    )
    from tps_cofolding.physics.openmm.cv import ligand_ccd_dict_for_boltz_structure

    ligand_ccd = ligand_ccd_dict_for_boltz_structure(
        topo, _normalized_molecule_search_dirs(mol_dir)
    )
    ff = app.ForceField(*_amber_forcefield_paths(config))
    _register_ligand_templates(
        ff,
        ligand_smiles,
        config.ligand_ff,
        ligand_ff_cache=config.ligand_ff_cache,
    )

    coords = np.asarray(reference_coords_angstrom, dtype=np.float64)
    n_all = int(all_atom_topology.n_all)
    if coords.shape[0] < n_all:
        raise ValueError(
            f"all-atom setup reference has {coords.shape[0]} rows; "
            f"inventory expects {n_all}."
        )
    pdb_string = _add_missing_c_terminal_oxt_to_pdb(
        boltz_all_atom_to_pdb_string(
            all_atom_topology,
            coords[:n_all],
            pdb_atom_order="residue_contiguous",
        )
    )
    pdb = app.PDBFile(io.StringIO(pdb_string))
    modeller = app.Modeller(pdb.topology, pdb.positions)
    ligand_chain_ids = set(ligand_smiles) if ligand_smiles else set()
    moved_chains = separate_overlapping_protein_chains(
        modeller,
        exclude_chain_ids=ligand_chain_ids,
    )
    if moved_chains:
        logger.warning(
            "Translated superimposed protein chain(s) %s apart for Amber build "
            "(Boltz homomer overlap).",
            ", ".join(moved_chains),
        )
    clear_exact_overlaps(modeller)
    _add_hydrogens_with_geometry_guard(modeller, ff)
    disulfide_residues = _assign_disulfide_cyx_variants_in_modeller(modeller)
    _strip_hydrogens_from_cyx_residues(modeller)
    return _amber_gb_bundle_from_modeller(
        modeller,
        ff=ff,
        topo=topo,
        n_struct=n_struct,
        ligand_smiles=ligand_smiles,
        config=config,
        disulfide_residues=disulfide_residues,
    )


def build_amber_gb_system_from_boltz(
    topo_npz: Path | str,
    mol_dir: Path | str | Sequence[Path | str] | None,
    config: AmberGBConfig,
    reference_coords_angstrom: np.ndarray | None = None,
    *,
    ligand_h_names_by_parent: dict[tuple[str, int, str], list[str]] | None = None,
) -> AmberGBSystemBundle:
    """Build an OpenMM CUDA context for AMBER+GB from a Boltz topology."""

    import openmm as mm  # noqa: PLC0415
    import openmm.app as app  # noqa: PLC0415
    import openmm.unit as unit  # noqa: PLC0415

    load_openmm_plugins_from_env(mm)
    prepare_openmm_cuda_bridge_context(
        enabled=config.use_cuda_bridge,
        platform=config.platform,
    )

    topo, n_struct = load_boltz_topo(topo_npz)
    if reference_coords_angstrom is None:
        atoms = getattr(topo, "atoms")
        reference_coords_angstrom = np.asarray(atoms["coords"], dtype=np.float32)
    reference_coords_angstrom = _validate_boltz_reference_coords(
        reference_coords_angstrom,
        context="build_amber_gb_system_from_boltz reference_coords_angstrom",
    )

    ligand_smiles = ligand_smiles_dict_for_boltz_structure(
        topo, _normalized_molecule_search_dirs(mol_dir)
    )
    from tps_cofolding.physics.openmm.cv import ligand_ccd_dict_for_boltz_structure

    ligand_ccd = ligand_ccd_dict_for_boltz_structure(
        topo, _normalized_molecule_search_dirs(mol_dir)
    )
    pdb_string = _assign_cysteine_variants_in_pdb(
        _add_missing_c_terminal_oxt_to_pdb(
            boltz_coords_to_pdb_string(topo, n_struct, reference_coords_angstrom)
        )
    )
    pdb = app.PDBFile(io.StringIO(pdb_string))
    ff = app.ForceField(*_amber_forcefield_paths(config))
    _register_ligand_templates(
        ff,
        ligand_smiles,
        config.ligand_ff,
        ligand_ff_cache=config.ligand_ff_cache,
    )

    modeller, disulfide_residues = _add_hydrogens_for_amber(
        app.Modeller(pdb.topology, pdb.positions),
        ff,
        ligand_smiles,
        ligand_h_names_by_parent=ligand_h_names_by_parent,
        mol_dirs=mol_dir,
        ligand_ccd_by_chain=ligand_ccd,
    )

    return _amber_gb_bundle_from_modeller(
        modeller,
        ff=ff,
        topo=topo,
        n_struct=n_struct,
        ligand_smiles=ligand_smiles,
        config=config,
        disulfide_residues=disulfide_residues,
    )
