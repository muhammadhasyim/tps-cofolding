"""Protein–ligand pose collective variables and :class:`PoseCVIndexer`.

Kabsch alignment (GPU-native via ``torch.linalg.svd``), pocket definition,
and ligand-centric CVs used by TPS+OPES.  No OpenPathSampling dependency.
The ``make_*_cv`` factories return plain ``Callable[[torch.Tensor], torch.Tensor]``
objects.
"""

from __future__ import annotations

import logging
import math
import os
from typing import Any, Callable, Mapping

import numpy as np
import torch

from tps_cofolding.backends.boltz.constants import NONPOLYMER_MOL_TYPE, PROTEIN_MOL_TYPE
from tps_cofolding.backends.boltz.cv_geometric import _coords_torch

_PROTEIN_MOL_TYPE: int = PROTEIN_MOL_TYPE
_NONPOLYMER_MOL_TYPE: int = NONPOLYMER_MOL_TYPE
_POCKET_PLDDT_CHUNK_ENV = "TPS_POCKET_PLDDT_CONFIDENCE_CHUNK"
_DEFAULT_POCKET_PLDDT_CHUNK = 8

logger = logging.getLogger(__name__)

__all__ = [
    "PoseCVIndexer",
    "build_pose_cv_indexer",
    "is_heavy_atom_name",
    "validate_pose_coords_width",
    "_binding_site_touching_protein_atoms",
    "_kabsch_rotation_torch",
    "funnel_proj_from_coords",
    "funnel_radial_from_coords",
    "funnel_wall_from_coords",
    "funnel_wall_radius_boundary",
    "funnel_wall_value",
    "ligand_phi_from_coords",
    "ligand_pose_rmsd",
    "ligand_pocket_distance",
    "ligand_rho_from_coords",
    "ligand_theta_from_coords",
    "make_funnel_proj_cv",
    "make_funnel_radial_cv",
    "make_funnel_wall_cv",
    "make_ligand_phi_cv",
    "make_ligand_pose_rmsd_cv",
    "make_ligand_pocket_distance_cv",
    "make_ligand_rho_cv",
    "make_ligand_theta_cv",
    "make_pocket_plddt_cv",
    "make_protein_ligand_contacts_cv",
    "make_protein_ligand_hbond_count_cv",
    "protein_ligand_contacts",
    "protein_ligand_hbond_count",
]


def _as_coords_n3(inp: torch.Tensor) -> torch.Tensor:
    """Keep ``(M, 3)`` or ``(B, M, 3)``; reject other ranks."""
    if inp.dim() in (2, 3):
        return inp
    raise ValueError(f"Expected coords (M, 3) or (B, M, 3), got shape {tuple(inp.shape)}")


def _squeeze_pose_cv(values: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
    """Scalar for one structure; ``(B,)`` when ``coords`` is a replica batch."""
    if coords.dim() == 2 or (coords.dim() == 3 and int(coords.shape[0]) == 1):
        return values.reshape(())
    return values


def _index_atoms(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """Gather atoms from ``(M, 3)`` or ``(B, M, 3)``."""
    if x.dim() == 2:
        return x[idx]
    return x[:, idx]


def _nonfinite_cv_penalty(x: torch.Tensor, *, scale: float = 1e3) -> torch.Tensor:
    if x.dim() == 3 and int(x.shape[0]) > 1:
        return torch.full((int(x.shape[0]),), scale, device=x.device, dtype=x.dtype)
    return torch.full((), scale, device=x.device, dtype=x.dtype)


def _zero_cv(x: torch.Tensor) -> torch.Tensor:
    if x.dim() == 3 and int(x.shape[0]) > 1:
        return torch.zeros(int(x.shape[0]), device=x.device, dtype=x.dtype)
    return torch.zeros((), device=x.device, dtype=x.dtype)


def _pose_cv_from_tensor(
    inp: torch.Tensor,
    compute: Callable[[torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    """Evaluate a pose CV on ``(M, 3)`` or ``(B, M, 3)``, with a nonfinite penalty."""
    x = _as_coords_n3(inp)
    if x.dim() == 2 or int(x.shape[0]) == 1:
        x2 = x if x.dim() == 2 else x[0]
        if not torch.isfinite(x2).all():
            return _nonfinite_cv_penalty(x2)
        return compute(x2)
    out = compute(x)
    finite = torch.isfinite(x).all(dim=(-1, -2))
    return torch.where(finite, out, out.new_full(out.shape, 1e3))


def is_heavy_atom_name(atom_name: str) -> bool:
    """Return True for non-hydrogen atoms (PDB name convention)."""
    return not str(atom_name).strip().upper().startswith("H")


#: A reference atom the builder could not place sits at the origin.
UNRESOLVED_REFERENCE_RADIUS_ANGSTROM = 1.0


def _resolved_in_reference(ref: np.ndarray, atom_indices: np.ndarray) -> np.ndarray:
    """``atom_indices`` whose reference coordinates are not the origin placeholder."""
    idx = np.asarray(atom_indices, dtype=np.int64).reshape(-1)
    if idx.size == 0:
        return idx
    dist = np.linalg.norm(np.asarray(ref, dtype=np.float64)[idx], axis=1)
    return idx[dist >= UNRESOLVED_REFERENCE_RADIUS_ANGSTROM]


def _heavy_atom_indices_from_structure(
    structure: Any,
    atom_indices: np.ndarray,
) -> np.ndarray:
    """Filter global atom indices to non-hydrogen atoms using Boltz metadata."""
    atoms = structure.atoms
    heavy: list[int] = []
    for idx in np.asarray(atom_indices, dtype=np.int64).reshape(-1):
        name = str(atoms[int(idx)]["name"]).strip()
        if is_heavy_atom_name(name):
            heavy.append(int(idx))
    return np.asarray(heavy, dtype=np.int64)


def validate_pose_coords_width(
    coords: torch.Tensor,
    indexer: "PoseCVIndexer",
    *,
    label: str = "coords",
) -> None:
    """Raise when coordinate width disagrees with the pose indexer layout."""
    if coords.dim() == 3:
        n_coords = int(coords.shape[1])
    elif coords.dim() == 2:
        n_coords = int(coords.shape[0])
    else:
        raise ValueError(
            f"{label} must be (N,3) or (B,N,3); got shape {tuple(coords.shape)}"
        )
    if n_coords != int(indexer.n_atoms):
        raise ValueError(
            f"{label} atom count {n_coords} != pose indexer {indexer.n_atoms}. "
            "Check all-atom native reference and topo_npz alignment."
        )


def build_pose_cv_indexer(
    ref_coords: np.ndarray,
    *,
    structure: Any | None = None,
    all_atom_topology: Any | None = None,
    pocket_radius: float = 6.0,
    funnel_anchor: np.ndarray | None = None,
    funnel_axis: np.ndarray | None = None,
) -> "PoseCVIndexer":
    """Build a :class:`PoseCVIndexer` for heavy-atom or all-atom coordinate layouts."""
    if all_atom_topology is not None:
        return PoseCVIndexer.from_all_atom_topology(
            all_atom_topology,
            ref_coords,
            pocket_radius=pocket_radius,
            funnel_anchor=funnel_anchor,
            funnel_axis=funnel_axis,
        )
    if structure is None:
        raise ValueError("build_pose_cv_indexer requires structure or all_atom_topology")
    return PoseCVIndexer(
        structure,
        ref_coords,
        pocket_radius=pocket_radius,
        funnel_anchor=funnel_anchor,
        funnel_axis=funnel_axis,
    )


def _kabsch_rotation_torch(
    mobile: torch.Tensor,
    reference: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """GPU-native Kabsch rotation for optimal superposition.

    Uses ``torch.linalg.svd`` for a proper rotation (det R = +1).
    Inputs are ``(N, 3)`` or ``(B, N, 3)`` tensors on any device/dtype.

    Returns
    -------
    tuple[Tensor, Tensor, Tensor]
        ``(R, c_mob, c_ref)`` — rotation ``(3, 3)`` / ``(B, 3, 3)`` and centres
        ``(3,)`` / ``(B, 3)`` on the same device as *mobile*.
    """
    batched = mobile.dim() == 3
    if not batched:
        mobile_b = mobile.unsqueeze(0)
    else:
        mobile_b = mobile
    if int(mobile_b.shape[1]) < 3:
        raise ValueError("Kabsch alignment needs at least three points.")
    ref = reference.to(device=mobile.device, dtype=mobile.dtype)
    if ref.dim() == 2:
        ref_b = ref.unsqueeze(0).expand(mobile_b.shape[0], -1, -1)
    else:
        ref_b = ref
    c_mob = mobile_b.mean(dim=1)
    c_ref = ref_b.mean(dim=1)
    p = mobile_b - c_mob.unsqueeze(1)
    q = ref_b - c_ref.unsqueeze(1)
    h = p.transpose(-1, -2) @ q
    eye = torch.eye(3, device=h.device, dtype=h.dtype)
    try:
        u, _, vh = torch.linalg.svd(h)
    except torch.linalg.LinAlgError:
        u, _, vh = torch.linalg.svd(h + 1e-12 * eye)
    d = torch.linalg.det(vh.transpose(-1, -2) @ u.transpose(-1, -2)).sign()
    correction = eye.unsqueeze(0).expand(mobile_b.shape[0], -1, -1).clone()
    correction[:, 2, 2] = d
    rot = vh.transpose(-1, -2) @ correction @ u.transpose(-1, -2)
    if batched:
        return rot, c_mob, c_ref
    return rot[0], c_mob[0], c_ref[0]


def _kabsch_rotation(
    mobile: np.ndarray,
    reference: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """NumPy Kabsch rotation (used only during :class:`PoseCVIndexer` construction).

    Hot paths use :func:`_kabsch_rotation_torch` instead.
    """
    mobile = np.asarray(mobile, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    if mobile.shape[0] < 3 or reference.shape[0] < 3:
        raise ValueError("Kabsch alignment needs at least three points.")
    c_mob = mobile.mean(axis=0)
    c_ref = reference.mean(axis=0)
    P = mobile - c_mob
    Q = reference - c_ref
    H = P.T @ Q
    if not np.isfinite(H).all():
        raise ValueError("Kabsch: non-finite covariance (check MD coordinates).")
    try:
        U, _, Vt = np.linalg.svd(H)
    except np.linalg.LinAlgError:
        U, _, Vt = np.linalg.svd(H + 1e-12 * np.eye(3, dtype=np.float64))
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    correction = np.diag([1.0, 1.0, d])
    R = Vt.T @ correction @ U.T
    return R, c_mob, c_ref


def _binding_site_touching_protein_atoms(
    ref: np.ndarray,
    ligand_idx: np.ndarray,
    protein_idx: np.ndarray,
    *,
    cutoff_angstrom: float,
) -> np.ndarray:
    """Return sorted global indices of protein atoms within *cutoff* of any ligand atom.

    The binding envelope is residue-centric in downstream use: residues that touch
    the ligand (minimum protein–ligand atom distance ``≤ cutoff``) define the lining
    of the pocket. This matches docking-school definitions where “active/passive”
    residues satisfy **heavy-atom proximity** between receptor and ligand (see e.g.
    HADDOCK / Bonvin‑lab docking tutorials citing **~3.5 Å** cutoffs); *cutoff* here
    is left as an explicit Å parameter so MD workflows may use coordination-shell
    choices such as ~6 Å (Colvars coordination-style cutoffs).

    Raises
    ------
    ValueError
        When *cutoff_angstrom* is not finite or not positive.

    References
    ----------
    Bonvin *et al.* biomolecular docking tutorials defining binding-site residues via
    **any atom–atom distance** thresholds; PDB‑LIG / pocket centroid literature using
    **5–8 Å** merges for clustered ligand geometries (Nature Communications‑style pocket
    sets cited in PocketVec / PDB‑LIG analyses).
    """
    r = float(cutoff_angstrom)
    if not math.isfinite(r) or r <= 0:
        raise ValueError("Binding-site cutoff must be a finite positive Å length.")

    lg = np.asarray(ligand_idx, dtype=np.int64)
    pr = np.asarray(protein_idx, dtype=np.int64)
    if lg.size == 0 or pr.size == 0:
        return np.array([], dtype=np.int64)

    lig = np.asarray(ref[lg], dtype=np.float64)
    pcs = np.asarray(ref[pr], dtype=np.float64)
    cutoff2 = r * r

    diff = pcs[:, np.newaxis, :] - lig[np.newaxis, :, :]
    d2_ij = np.einsum("ijk,ijk->ij", diff, diff, optimize=True)
    d2_closest = np.min(d2_ij, axis=1)
    hit = d2_closest <= cutoff2
    return np.sort(pr[np.nonzero(hit)[0]]).astype(np.int64)


class PoseCVIndexer:
    """Pre-computes atom index arrays from a Boltz StructureV2 topology.

    Used by the four protein-ligand pose quality CVs to look up which atoms
    are protein, ligand, pocket, and potential H-bond donors/acceptors without
    re-parsing the topology at every snapshot.

    Scientific conventions
    ----------------------
    - *Ligand*: all atoms in chains with ``mol_type == NONPOLYMER (3)``.
    - *Pocket*: protein residues that **touch** the ligand at the reference
      coordinates: any protein atom lies within ``pocket_radius`` Å of **any**
      ligand atom (minimum distance test).  This follows receptor–ligand **active
      residue** shells from docking tutorials (see class doc ref: Bonvin lab /
      HADDOCK distance-to-ligand rules) and coordination-style cutoffs used in
      Colvars / pocket-centroid literature.  All protein atoms in each touching
      residue are recorded as ``pocket_heavy_idx``; ``pocket_ca_idx`` lists the
      corresponding Cα atoms for Kabsch alignment in pose RMSD CVs.
    - *H-bond proxies*: atoms whose PDB name (stripped) starts with "N" or "O",
      following the standard that nitrogen and oxygen are the biologically
      relevant donors/acceptors (MDAnalysis / GROMACS convention).

    Parameters
    ----------
    structure:
        Boltz ``StructureV2`` topology object (``load_topo`` return value).
    ref_coords:
        (N_atoms, 3) Ångström coordinates of the first TPS snapshot — used as
        the RMSD reference pose and to define the binding pocket.
    pocket_radius:
        Maximum protein–ligand atom–atom distance (Å) for a residue to count as
        binding-site lining at the reference pose (default 6.0 Å).
    """

    def __init__(
        self,
        structure: "Any",
        ref_coords: np.ndarray,
        pocket_radius: float = 6.0,
        *,
        funnel_anchor: np.ndarray | None = None,
        funnel_axis: np.ndarray | None = None,
    ) -> None:
        ref = np.asarray(ref_coords, dtype=np.float64)
        chains = structure.chains
        atoms = structure.atoms

        protein_idx_list: list[int] = []
        ligand_idx_list: list[int] = []

        for chain in chains:
            start = int(chain["atom_idx"])
            end = start + int(chain["atom_num"])
            mol_type = int(chain["mol_type"])
            if mol_type == _PROTEIN_MOL_TYPE:
                protein_idx_list.extend(range(start, end))
            elif mol_type == _NONPOLYMER_MOL_TYPE:
                ligand_idx_list.extend(range(start, end))

        self.protein_idx: np.ndarray = np.array(protein_idx_list, dtype=np.int64)
        self.ligand_idx: np.ndarray = np.array(ligand_idx_list, dtype=np.int64)

        # Identify protein Cα atoms (name == "CA" after stripping whitespace)
        if len(self.protein_idx) > 0:
            prot_names = np.array(
                [str(atoms[i]["name"]).strip() for i in self.protein_idx]
            )
            ca_mask = prot_names == "CA"
            # Superposition uses the Cα the reference resolves; an origin
            # placeholder would drag the fit away from the pocket.
            self.protein_ca_idx: np.ndarray = _resolved_in_reference(
                ref, self.protein_idx[ca_mask],
            )
        else:
            self.protein_ca_idx = np.array([], dtype=np.int64)

        # Ligand COM (diagnostics / legacy consumers)
        if len(self.ligand_idx) > 0:
            ligand_com = ref[self.ligand_idx].mean(axis=0)
        else:
            ligand_com = np.zeros(3)
        self._ligand_com_ref: np.ndarray = ligand_com

        # Map each global atom index → protein residue id (-1 if not protein)
        atom_residue = np.full(ref.shape[0], -1, dtype=np.int32)
        residues = structure.residues
        for chain in chains:
            if int(chain["mol_type"]) != _PROTEIN_MOL_TYPE:
                continue
            r0 = int(chain["res_idx"])
            rn = int(chain["res_num"])
            for rid in range(r0, r0 + rn):
                res = residues[rid]
                a0 = int(res["atom_idx"])
                ana = int(res["atom_num"])
                atom_residue[a0 : a0 + ana] = rid

        touching = _binding_site_touching_protein_atoms(
            ref,
            self.ligand_idx,
            self.protein_idx,
            cutoff_angstrom=float(pocket_radius),
        )
        pocket_res_ids = sorted(
            {int(atom_residue[i]) for i in touching.tolist() if atom_residue[i] >= 0}
        )

        pocket_ca_list: list[int] = []
        pocket_heavy_list: list[int] = []
        for rid in pocket_res_ids:
            res = residues[rid]
            a0 = int(res["atom_idx"])
            ana = int(res["atom_num"])
            for kk in range(ana):
                ai = a0 + kk
                atom_name = str(atoms[ai]["name"]).strip()
                if not is_heavy_atom_name(atom_name):
                    continue
                pocket_heavy_list.append(ai)
                if atom_name == "CA":
                    pocket_ca_list.append(ai)

        self.pocket_ca_idx = np.asarray(pocket_ca_list, dtype=np.int64)
        self.pocket_heavy_idx = np.asarray(pocket_heavy_list, dtype=np.int64)
        self.ligand_heavy_idx = _heavy_atom_indices_from_structure(
            structure,
            self.ligand_idx,
        )
        self.n_atoms = int(ref.shape[0])

        # H-bond proxy: N/O atoms on ligand and pocket protein
        def _no_mask(idx_arr: np.ndarray) -> np.ndarray:
            names = [str(atoms[i]["name"]).strip() for i in idx_arr]
            return np.array(
                [n.startswith("N") or n.startswith("O") for n in names], dtype=bool
            )

        if len(self.ligand_idx) > 0:
            self.ligand_no_idx: np.ndarray = self.ligand_idx[_no_mask(self.ligand_idx)]
        else:
            self.ligand_no_idx = np.array([], dtype=np.int64)

        if len(self.pocket_heavy_idx) > 0:
            self.pocket_no_idx: np.ndarray = self.pocket_heavy_idx[
                _no_mask(self.pocket_heavy_idx)
            ]
        else:
            self.pocket_no_idx = np.array([], dtype=np.int64)

        # Reference coordinates stored for RMSD calculation
        if len(self.protein_ca_idx) > 0:
            self.ref_protein_ca: np.ndarray = ref[self.protein_ca_idx].copy()
        else:
            self.ref_protein_ca = np.empty((0, 3), dtype=np.float64)

        if len(self.pocket_ca_idx) > 0:
            self.ref_pocket_ca: np.ndarray = ref[self.pocket_ca_idx].copy()
        else:
            self.ref_pocket_ca = np.empty((0, 3), dtype=np.float64)

        if len(self.ligand_idx) > 0:
            self.ref_ligand: np.ndarray = ref[self.ligand_heavy_idx].copy()
        else:
            self.ref_ligand = np.empty((0, 3), dtype=np.float64)

        self.funnel_anchor, self.funnel_axis = _resolve_funnel_frame(
            ref,
            pocket_heavy_idx=self.pocket_heavy_idx,
            ligand_com=self._ligand_com_ref,
            funnel_anchor=funnel_anchor,
            funnel_axis=funnel_axis,
        )

    @classmethod
    def from_all_atom_topology(
        cls,
        all_atom_topology: Any,
        ref_coords: np.ndarray,
        pocket_radius: float = 6.0,
        *,
        funnel_anchor: np.ndarray | None = None,
        funnel_axis: np.ndarray | None = None,
    ) -> "PoseCVIndexer":
        """Build pose CV indices aligned with extended all-atom Boltz ordering."""
        from tps_cofolding.io.all_atom_topology import _is_ligand_residue_name

        ref = np.asarray(ref_coords, dtype=np.float64)
        n_all = int(all_atom_topology.n_all)
        if ref.shape[0] < n_all:
            raise ValueError(
                f"reference coords rows {ref.shape[0]} < all_atom_topology.n_all {n_all}"
            )
        ref = ref[:n_all]

        protein_idx_list: list[int] = []
        ligand_idx_list: list[int] = []
        protein_ca_list: list[int] = []
        ligand_heavy_list: list[int] = []
        heavy_mask = np.asarray(all_atom_topology.heavy_atom_mask, dtype=bool)
        residue_names = dict(getattr(all_atom_topology, "residue_names", {}) or {})

        for i, key in enumerate(all_atom_topology.atom_keys):
            chain, resseq, atom_name = key
            res_name = str(residue_names.get((chain, resseq), "")).strip().upper()
            is_lig = _is_ligand_residue_name(res_name)
            is_heavy = bool(heavy_mask[i])
            if is_lig:
                ligand_idx_list.append(i)
                if is_heavy:
                    ligand_heavy_list.append(i)
            else:
                protein_idx_list.append(i)
                if is_heavy and atom_name == "CA":
                    protein_ca_list.append(i)

        indexer = cls.__new__(cls)
        indexer.protein_idx = np.asarray(protein_idx_list, dtype=np.int64)
        indexer.ligand_idx = np.asarray(ligand_idx_list, dtype=np.int64)
        indexer.ligand_heavy_idx = np.asarray(ligand_heavy_list, dtype=np.int64)
        indexer.protein_ca_idx = _resolved_in_reference(
            ref, np.asarray(protein_ca_list, dtype=np.int64),
        )
        indexer.n_atoms = n_all

        if len(indexer.ligand_heavy_idx) > 0:
            indexer._ligand_com_ref = ref[indexer.ligand_heavy_idx].mean(axis=0)
        elif len(indexer.ligand_idx) > 0:
            indexer._ligand_com_ref = ref[indexer.ligand_idx].mean(axis=0)
        else:
            indexer._ligand_com_ref = np.zeros(3, dtype=np.float64)

        protein_heavy = np.asarray(
            [i for i in protein_idx_list if heavy_mask[i]],
            dtype=np.int64,
        )
        ligand_heavy = indexer.ligand_heavy_idx
        touching = _binding_site_touching_protein_atoms(
            ref,
            ligand_heavy,
            protein_heavy,
            cutoff_angstrom=float(pocket_radius),
        )
        pocket_res_keys: set[tuple[str, int]] = set()
        for ai in touching.tolist():
            key = all_atom_topology.atom_keys[int(ai)]
            pocket_res_keys.add((key[0], key[1]))

        pocket_ca_list: list[int] = []
        pocket_heavy_list: list[int] = []
        for i, key in enumerate(all_atom_topology.atom_keys):
            if (key[0], key[1]) not in pocket_res_keys:
                continue
            if not heavy_mask[i]:
                continue
            pocket_heavy_list.append(i)
            if key[2] == "CA":
                pocket_ca_list.append(i)

        indexer.pocket_ca_idx = np.asarray(pocket_ca_list, dtype=np.int64)
        indexer.pocket_heavy_idx = np.asarray(pocket_heavy_list, dtype=np.int64)

        def _no_mask(idx_arr: np.ndarray) -> np.ndarray:
            names = [str(all_atom_topology.atom_keys[i][2]) for i in idx_arr]
            return np.array(
                [n.startswith("N") or n.startswith("O") for n in names],
                dtype=bool,
            )

        if len(indexer.ligand_idx) > 0:
            indexer.ligand_no_idx = indexer.ligand_idx[_no_mask(indexer.ligand_idx)]
        else:
            indexer.ligand_no_idx = np.array([], dtype=np.int64)

        if len(indexer.pocket_heavy_idx) > 0:
            indexer.pocket_no_idx = indexer.pocket_heavy_idx[
                _no_mask(indexer.pocket_heavy_idx)
            ]
        else:
            indexer.pocket_no_idx = np.array([], dtype=np.int64)

        if len(indexer.protein_ca_idx) > 0:
            indexer.ref_protein_ca = ref[indexer.protein_ca_idx].copy()
        else:
            indexer.ref_protein_ca = np.empty((0, 3), dtype=np.float64)

        if len(indexer.pocket_ca_idx) > 0:
            indexer.ref_pocket_ca = ref[indexer.pocket_ca_idx].copy()
        else:
            indexer.ref_pocket_ca = np.empty((0, 3), dtype=np.float64)

        if len(indexer.ligand_heavy_idx) > 0:
            indexer.ref_ligand = ref[indexer.ligand_heavy_idx].copy()
        else:
            indexer.ref_ligand = np.empty((0, 3), dtype=np.float64)

        indexer.funnel_anchor, indexer.funnel_axis = _resolve_funnel_frame(
            ref,
            pocket_heavy_idx=indexer.pocket_heavy_idx,
            ligand_com=indexer._ligand_com_ref,
            funnel_anchor=funnel_anchor,
            funnel_axis=funnel_axis,
        )

        return indexer


def _resolve_funnel_frame(
    ref: np.ndarray,
    *,
    pocket_heavy_idx: np.ndarray,
    ligand_com: np.ndarray,
    funnel_anchor: np.ndarray | None,
    funnel_axis: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Funnel origin + exit axis for vacuum Boltz (no FIT_TO_TEMPLATE).

    Defaults match OneOPES funnel intent without explicit solvent: anchor at the
    pocket heavy-atom COM and axis from pocket toward the ligand COM so
    ``funnel_proj`` increases on unbinding. Falls back to ligand COM + +z.
    """
    lig = np.asarray(ligand_com, dtype=np.float64).reshape(3)
    pocket = np.asarray(pocket_heavy_idx, dtype=np.int64)
    if funnel_anchor is not None:
        anchor = np.asarray(funnel_anchor, dtype=np.float64).reshape(3)
    elif pocket.size > 0:
        anchor = np.asarray(ref[pocket], dtype=np.float64).mean(axis=0)
    else:
        anchor = lig.copy()

    if funnel_axis is not None:
        axis = np.asarray(funnel_axis, dtype=np.float64).reshape(3)
    elif pocket.size > 0:
        axis = lig - anchor
    else:
        axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    norm = float(np.linalg.norm(axis))
    if norm <= 1e-8:
        axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    else:
        axis = axis / norm
    return anchor, axis


# --- Funnel CVs (OneOPES plumed.dat: d1.z / radius) -------------------------

def _ligand_displacement_from_funnel_anchor(
    x: torch.Tensor,
    indexer: PoseCVIndexer,
) -> torch.Tensor:
    """Ligand COM minus funnel anchor (Å), shape ``(3,)`` or ``(B, 3)``."""
    if len(indexer.ligand_idx) == 0:
        if x.dim() == 3:
            return torch.zeros(x.shape[0], 3, device=x.device, dtype=x.dtype)
        return torch.zeros(3, device=x.device, dtype=x.dtype)
    lig_t = torch.as_tensor(indexer.ligand_idx, dtype=torch.long, device=x.device)
    lig_com = _index_atoms(x, lig_t).mean(dim=-2)
    anchor = torch.as_tensor(indexer.funnel_anchor, dtype=x.dtype, device=x.device)
    return lig_com - anchor


def funnel_proj_from_coords(x: torch.Tensor, indexer: PoseCVIndexer) -> torch.Tensor:
    """Axial ligand-COM progress along ``indexer.funnel_axis`` (PLUMED ``d1.z``)."""
    d = _ligand_displacement_from_funnel_anchor(x, indexer)
    axis = torch.as_tensor(indexer.funnel_axis, dtype=x.dtype, device=x.device)
    return _squeeze_pose_cv((d * axis).sum(dim=-1), x)


def funnel_radial_from_coords(x: torch.Tensor, indexer: PoseCVIndexer) -> torch.Tensor:
    """Perpendicular ligand-COM distance from ``indexer.funnel_axis`` (PLUMED ``radius``)."""
    d = _ligand_displacement_from_funnel_anchor(x, indexer)
    axis = torch.as_tensor(indexer.funnel_axis, dtype=x.dtype, device=x.device)
    axial = (d * axis).sum(dim=-1)
    perp_sq = (d * d).sum(dim=-1) - axial * axial
    return _squeeze_pose_cv(torch.sqrt(perp_sq.clamp(min=0.0) + 1e-24), x)


def funnel_wall_value(
    r: torch.Tensor,
    z: torch.Tensor,
    *,
    alpha: float = 0.5,
    zcc: float = 1.2,
    rcyl: float = 0.2,
    cone_offset: float = 1.6,
) -> torch.Tensor:
    """OneOPES funnel wall scalar: cone below ``zcc``, cylinder beyond."""
    cone = r + alpha * (-cone_offset + z)
    cyl = r - rcyl
    return torch.where(z < zcc, cone, cyl)


def funnel_wall_radius_boundary(
    z: torch.Tensor,
    *,
    alpha: float = 0.5,
    zcc: float = 1.2,
    rcyl: float = 0.2,
    cone_offset: float = 1.6,
    at: float = 0.0,
) -> torch.Tensor:
    """Radial coordinate where ``funnel_wall_value(r, z) == at``.

    This is the soft-constraint contour plotted in funnel_proj × funnel_radial
    space (cone for ``z < zcc``, cylinder beyond). Units of ``z`` / returned
    ``r`` must match ``zcc``, ``rcyl``, and ``cone_offset`` (nm in OneOPES
    trypsin plots; Å inside raw pose CVs before ``scale_distance_to_nm``).
    """
    z_t = torch.as_tensor(z)
    r_cone = float(at) - float(alpha) * (-float(cone_offset) + z_t)
    r_cyl = float(at) + float(rcyl)
    return torch.where(z_t < float(zcc), r_cone, torch.full_like(z_t, r_cyl, dtype=z_t.dtype))


def make_funnel_proj_cv(name: str, indexer: PoseCVIndexer) -> Callable:
    def _cv(inp, _idx: PoseCVIndexer = indexer) -> torch.Tensor:
        if isinstance(inp, torch.Tensor):
            return _pose_cv_from_tensor(inp, lambda x: funnel_proj_from_coords(x, _idx))
        x = _coords_torch(inp)[0]
        return funnel_proj_from_coords(x, _idx)

    _cv.__name__ = name
    return _cv


def make_funnel_radial_cv(name: str, indexer: PoseCVIndexer) -> Callable:
    def _cv(inp, _idx: PoseCVIndexer = indexer) -> torch.Tensor:
        if isinstance(inp, torch.Tensor):
            return _pose_cv_from_tensor(inp, lambda x: funnel_radial_from_coords(x, _idx))
        x = _coords_torch(inp)[0]
        return funnel_radial_from_coords(x, _idx)

    _cv.__name__ = name
    return _cv


def funnel_wall_from_coords(
    x: torch.Tensor,
    indexer: PoseCVIndexer,
    *,
    alpha: float = 0.5,
    # OneOPES reference nm-scale defaults: zcc=1.2, rcyl=0.2, cone_offset=1.6 (Å below).
    zcc: float = 12.0,
    rcyl: float = 2.0,
    cone_offset: float = 16.0,
) -> torch.Tensor:
    """OneOPES funnel-wall scalar from ligand pose (Å along proj/radial)."""
    z = funnel_proj_from_coords(x, indexer)
    r = funnel_radial_from_coords(x, indexer)
    return funnel_wall_value(
        r,
        z,
        alpha=alpha,
        zcc=zcc,
        rcyl=rcyl,
        cone_offset=cone_offset,
    )


def make_funnel_wall_cv(
    name: str,
    indexer: PoseCVIndexer,
    *,
    alpha: float = 0.5,
    # OneOPES reference nm-scale defaults: zcc=1.2, rcyl=0.2, cone_offset=1.6.
    zcc: float = 12.0,
    rcyl: float = 2.0,
    cone_offset: float = 16.0,
) -> Callable:
    def _cv(inp, _idx: PoseCVIndexer = indexer) -> torch.Tensor:
        if isinstance(inp, torch.Tensor):
            return _pose_cv_from_tensor(
                inp,
                lambda x: funnel_wall_from_coords(
                    x,
                    _idx,
                    alpha=alpha,
                    zcc=zcc,
                    rcyl=rcyl,
                    cone_offset=cone_offset,
                ),
            )
        x = _coords_torch(inp)[0]
        return funnel_wall_from_coords(
            x,
            _idx,
            alpha=alpha,
            zcc=zcc,
            rcyl=rcyl,
            cone_offset=cone_offset,
        )

    _cv.__name__ = name
    return _cv


# --- Spherical ligand CVs (vmetad-tutorial) ---------------------------------

def _ligand_displacement_from_host_com(
    x: torch.Tensor,
    indexer: PoseCVIndexer,
) -> torch.Tensor:
    """Ligand COM minus protein Cα COM (Å), shape ``(3,)`` or ``(B, 3)``."""
    if len(indexer.ligand_idx) == 0 or len(indexer.protein_ca_idx) == 0:
        if x.dim() == 3:
            return torch.zeros(x.shape[0], 3, device=x.device, dtype=x.dtype)
        return torch.zeros(3, device=x.device, dtype=x.dtype)
    ca_t = torch.as_tensor(indexer.protein_ca_idx, dtype=torch.long, device=x.device)
    lig_t = torch.as_tensor(indexer.ligand_idx, dtype=torch.long, device=x.device)
    host_com = _index_atoms(x, ca_t).mean(dim=-2)
    lig_com = _index_atoms(x, lig_t).mean(dim=-2)
    return lig_com - host_com


def ligand_rho_from_coords(x: torch.Tensor, indexer: PoseCVIndexer) -> torch.Tensor:
    """Spherical radius ``|ligand_COM - host_CA_COM|`` (Å)."""
    return _squeeze_pose_cv(
        torch.linalg.norm(_ligand_displacement_from_host_com(x, indexer), dim=-1),
        x,
    )


def ligand_theta_from_coords(x: torch.Tensor, indexer: PoseCVIndexer) -> torch.Tensor:
    """Polar angle ``acos(dz/rho)`` in ``[0, pi]`` (radians)."""
    d = _ligand_displacement_from_host_com(x, indexer)
    rho = torch.linalg.norm(d, dim=-1)
    theta = torch.acos((d[..., 2] / rho.clamp(min=1e-12)).clamp(-1.0, 1.0))
    theta = torch.where(rho < 1e-12, torch.zeros_like(theta), theta)
    return _squeeze_pose_cv(theta, x)


def ligand_phi_from_coords(x: torch.Tensor, indexer: PoseCVIndexer) -> torch.Tensor:
    """Azimuth ``atan2(dy, dx)`` in ``(-pi, pi]`` (radians)."""
    d = _ligand_displacement_from_host_com(x, indexer)
    return _squeeze_pose_cv(torch.atan2(d[..., 1], d[..., 0]), x)


def _make_ligand_spherical_cv(
    name: str,
    indexer: PoseCVIndexer,
    fn: Callable[[torch.Tensor, PoseCVIndexer], torch.Tensor],
) -> Callable:
    def _cv(inp, _idx: PoseCVIndexer = indexer) -> torch.Tensor:
        if isinstance(inp, torch.Tensor):
            return _pose_cv_from_tensor(inp, lambda x: fn(x, _idx))
        x = _coords_torch(inp)[0]
        return fn(x, _idx)

    _cv.__name__ = name
    return _cv


def make_ligand_rho_cv(name: str, indexer: PoseCVIndexer) -> Callable:
    return _make_ligand_spherical_cv(name, indexer, ligand_rho_from_coords)


def make_ligand_theta_cv(name: str, indexer: PoseCVIndexer) -> Callable:
    return _make_ligand_spherical_cv(name, indexer, ligand_theta_from_coords)


def make_ligand_phi_cv(name: str, indexer: PoseCVIndexer) -> Callable:
    return _make_ligand_spherical_cv(name, indexer, ligand_phi_from_coords)


# --- Ligand pose RMSD (BPMD/PLUMED TYPE=OPTIMAL convention) ----------------

def _ligand_pose_rmsd_from_coords(
    x: torch.Tensor,
    indexer: PoseCVIndexer,
) -> torch.Tensor:
    """GPU-native ligand pose RMSD from ``(M, 3)`` or ``(B, M, 3)`` coords.

    Returns a scalar for one structure and ``(B,)`` for a replica batch.
    """
    if len(getattr(indexer, "ligand_heavy_idx", np.array([], dtype=np.int64))) == 0 and len(
        indexer.ligand_idx,
    ) == 0:
        return _zero_cv(x)

    dev = x.device
    dtype = x.dtype

    lig_idx = (
        indexer.ligand_heavy_idx
        if len(getattr(indexer, "ligand_heavy_idx", np.array([], dtype=np.int64))) > 0
        else indexer.ligand_idx
    )
    lig_idx_t = torch.as_tensor(lig_idx, dtype=torch.long, device=dev)
    lig_cur = _index_atoms(x, lig_idx_t)
    ref_lig_t = torch.as_tensor(indexer.ref_ligand, dtype=dtype, device=dev)

    # Kabsch-align on all protein Cα (MDD / reference-FES convention).
    if len(indexer.protein_ca_idx) >= 3:
        ca_idx_t = torch.as_tensor(indexer.protein_ca_idx, dtype=torch.long, device=dev)
        ca_cur = _index_atoms(x, ca_idx_t)
        ref_ca_t = torch.as_tensor(indexer.ref_protein_ca, dtype=dtype, device=dev)
        rot, c_mob, c_ref = _kabsch_rotation_torch(ca_cur, ref_ca_t)
        if lig_cur.dim() == 2:
            if torch.isfinite(ca_cur).all():
                lig_aligned = (lig_cur - c_mob) @ rot.T + c_ref
            else:
                lig_aligned = lig_cur
        else:
            finite = torch.isfinite(ca_cur).all(dim=(-1, -2))
            aligned = torch.matmul(lig_cur - c_mob.unsqueeze(1), rot.transpose(-1, -2))
            aligned = aligned + c_ref.unsqueeze(1)
            lig_aligned = torch.where(finite.view(-1, 1, 1), aligned, lig_cur)
    else:
        lig_aligned = lig_cur

    atom_msd = ((lig_aligned - ref_lig_t) ** 2).sum(dim=-1).mean(dim=-1)
    return _squeeze_pose_cv(torch.sqrt(atom_msd + 1e-24), x)


def ligand_pose_rmsd(snapshot, indexer: PoseCVIndexer) -> torch.Tensor:
    """RMSD of ligand heavy atoms from initial pose, after GPU Kabsch-aligning Cα.

    Returns a scalar tensor on the snapshot's device.
    """
    if len(indexer.ligand_idx) == 0:
        x = _coords_torch(snapshot)[0]
        return _zero_cv(x)
    x = _coords_torch(snapshot)[0]
    if not torch.isfinite(x).all():
        return torch.tensor(1e3, device=x.device, dtype=x.dtype)
    return _ligand_pose_rmsd_from_coords(x, indexer)


def make_ligand_pose_rmsd_cv(name: str, indexer: PoseCVIndexer) -> Callable:
    """Return a CV callable ``(coords_or_frame) -> Tensor`` for ligand pose RMSD."""
    def _cv(inp, _idx: PoseCVIndexer = indexer) -> torch.Tensor:
        if isinstance(inp, torch.Tensor):
            return _pose_cv_from_tensor(inp, lambda x: _ligand_pose_rmsd_from_coords(x, _idx))
        return ligand_pose_rmsd(inp, _idx)

    _cv.__name__ = name
    return _cv


# --- Ligand-pocket distance (PLUMED COM + DISTANCE) ------------------------

def _ligand_pocket_distance_from_coords(
    x: torch.Tensor,
    indexer: PoseCVIndexer,
) -> torch.Tensor:
    """Distance between ligand heavy-atom COM and binding-pocket Cα COM (Å)."""
    lig_idx = getattr(indexer, "ligand_heavy_idx", np.array([], dtype=np.int64))
    if len(lig_idx) == 0:
        lig_idx = indexer.ligand_idx
    pocket_ca = getattr(indexer, "pocket_ca_idx", np.array([], dtype=np.int64))
    if len(lig_idx) == 0 or len(pocket_ca) == 0:
        return _zero_cv(x)
    lig_t = torch.as_tensor(lig_idx, dtype=torch.long, device=x.device)
    site_t = torch.as_tensor(pocket_ca, dtype=torch.long, device=x.device)
    lig_com = _index_atoms(x, lig_t).mean(dim=-2)
    site_com = _index_atoms(x, site_t).mean(dim=-2)
    return _squeeze_pose_cv(torch.linalg.norm(lig_com - site_com, dim=-1), x)


def ligand_pocket_distance(snapshot, indexer: PoseCVIndexer) -> torch.Tensor:
    """Euclidean distance between ligand COM and binding-pocket Cα COM.

    Blog s2: ligand center-of-mass to pocket Cα distance. Pocket residues
    are the native 6 Å ligand shell; the COM uses those residues' Cα atoms.
    """
    pocket_ca = getattr(indexer, "pocket_ca_idx", np.array([], dtype=np.int64))
    if len(indexer.ligand_idx) == 0 or len(pocket_ca) == 0:
        x = _coords_torch(snapshot)[0]
        return _zero_cv(x)
    x = _coords_torch(snapshot)[0]
    if not torch.isfinite(x).all():
        return torch.tensor(1e3, device=x.device, dtype=x.dtype)
    return _ligand_pocket_distance_from_coords(x, indexer)


def make_ligand_pocket_distance_cv(name: str, indexer: PoseCVIndexer) -> Callable:
    """Return a CV callable ``(coords_or_frame) -> Tensor`` for ligand-pocket distance."""
    def _cv(inp, _idx: PoseCVIndexer = indexer) -> torch.Tensor:
        if isinstance(inp, torch.Tensor):
            return _pose_cv_from_tensor(inp, lambda x: _ligand_pocket_distance_from_coords(x, _idx))
        return ligand_pocket_distance(inp, _idx)

    _cv.__name__ = name
    return _cv


# --- Protein-ligand contact count (PLUMED COORDINATION style) ---------------

def _prot_lig_contacts_from_coords(
    x: torch.Tensor,
    indexer: PoseCVIndexer,
    r0: float = 3.5,
) -> torch.Tensor:
    """GPU-native protein-ligand contacts from ``(M, 3)`` or ``(B, M, 3)``."""
    lig_idx = getattr(indexer, "ligand_heavy_idx", np.array([], dtype=np.int64))
    if len(lig_idx) == 0:
        lig_idx = indexer.ligand_idx
    if len(lig_idx) == 0 or len(indexer.pocket_heavy_idx) == 0:
        return _zero_cv(x)
    prot_coords = _index_atoms(
        x, torch.as_tensor(indexer.pocket_heavy_idx, dtype=torch.long, device=x.device)
    )
    lig_coords = _index_atoms(
        x, torch.as_tensor(lig_idx, dtype=torch.long, device=x.device)
    )
    if prot_coords.dim() == 2:
        prot_coords = prot_coords.unsqueeze(0)
        lig_coords = lig_coords.unsqueeze(0)
    dists = torch.cdist(prot_coords, lig_coords)
    ratio = dists / r0
    r6 = ratio.pow(6)
    r12 = ratio.pow(12)
    num = 1.0 - r6
    den = 1.0 - r12
    degenerate = den.abs() < 1e-9
    s = torch.where(degenerate, torch.full_like(num, 0.5), num / (den + 1e-30))
    contacts = s.clamp(0.0, 1.0).sum(dim=(-2, -1))
    return _squeeze_pose_cv(contacts, x)


def protein_ligand_contacts(
    snapshot,
    indexer: PoseCVIndexer,
    r0: float = 3.5,
) -> torch.Tensor:
    """PLUMED COORDINATION-style contact count as a scalar tensor on the snapshot's device."""
    if len(indexer.ligand_idx) == 0 or len(indexer.pocket_heavy_idx) == 0:
        x = _coords_torch(snapshot)[0]
        return _zero_cv(x)
    x = _coords_torch(snapshot)[0]
    return _prot_lig_contacts_from_coords(x, indexer, r0)


def make_protein_ligand_contacts_cv(
    name: str,
    indexer: PoseCVIndexer,
    r0: float = 3.5,
) -> Callable:
    """Return a CV callable ``(coords_or_frame) -> Tensor`` for protein-ligand contacts."""
    def _cv(inp, _idx=indexer, _r0=r0) -> torch.Tensor:
        if isinstance(inp, torch.Tensor):
            return _pose_cv_from_tensor(
                inp, lambda x: _prot_lig_contacts_from_coords(x, _idx, _r0)
            )
        return protein_ligand_contacts(inp, _idx, _r0)

    _cv.__name__ = name
    return _cv


def _atom_plddt_from_confidence_output(
    out: Mapping[str, Any],
    feats: Mapping[str, Any],
    *,
    n_atoms: int,
    token_level_confidence: bool,
) -> torch.Tensor:
    """Return per-atom pLDDT on the 0–100 scale, shape ``(B, n_atoms)``.

    Prefers ``plddt_logits`` + :func:`compute_aggregated_metric` (0–1, then
    ×100). Trunk ``(s, z)`` are frozen at session init — the same
    approximation as post-hoc confidence rescoring.
    """
    logits = out.get("plddt_logits")
    if logits is not None:
        # Imported here, not at module scope: this module is reached from the
        # backend-agnostic ``evaluation.tps`` package, which also has to import
        # in the ``of3p`` environment where ``boltz`` is deliberately absent
        # (``bootstrap_pixi_stack.sh`` asserts it is not installed there).
        from boltz.model.layers.confidence_utils import compute_aggregated_metric

        raw = compute_aggregated_metric(logits)
        if raw.dim() == 1:
            raw = raw.unsqueeze(0)
        raw = raw * 100.0
    else:
        raw = out.get("plddt")
        if raw is None:
            raise RuntimeError(
                "confidence module returned neither plddt_logits nor plddt",
            )
        if raw.dim() == 1:
            raw = raw.unsqueeze(0)
        if float(raw.max()) <= 1.5:
            raw = raw * 100.0

    n_tokens = int(raw.shape[-1])
    atom_to_token = feats.get("atom_to_token") if token_level_confidence else None
    if (
        token_level_confidence
        and atom_to_token is not None
        and n_tokens != n_atoms
    ):
        token_idx = atom_to_token[0].argmax(dim=-1).to(device=raw.device)
        return raw[:, token_idx]
    if n_tokens != n_atoms:
        raise RuntimeError(
            f"pLDDT width {n_tokens} does not match atom count {n_atoms}",
        )
    return raw


def _resolve_pocket_plddt_chunk_size(explicit: int | None) -> int:
    """Env ``TPS_POCKET_PLDDT_CONFIDENCE_CHUNK`` wins over the factory arg."""
    raw = os.environ.get(_POCKET_PLDDT_CHUNK_ENV)
    if raw is not None and str(raw).strip():
        return max(1, int(raw))
    if explicit is not None:
        return max(1, int(explicit))
    return _DEFAULT_POCKET_PLDDT_CHUNK


def _empty_cuda_cache() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def make_pocket_plddt_cv(
    name: str,
    indexer: PoseCVIndexer,
    *,
    confidence_module: Any,
    network_kwargs: Mapping[str, Any],
    confidence_chunk_size: int | None = None,
) -> Callable:
    """Mean Boltz pLDDT over ``indexer.pocket_heavy_idx``.

    The pocket environment is the same 6 Å residue-complete heavy-atom
    shell used by :func:`make_protein_ligand_contacts_cv`. Confidence is
    evaluated on denoised coordinates with trunk representations frozen
    at session init (Boltz-2 Algorithm 31).

    Parameters
    ----------
    name
        Callable ``__name__`` (logging / dump column).
    indexer
        Pose indexer whose ``pocket_heavy_idx`` defines the average.
    confidence_module
        ``model.confidence_module``.
    network_kwargs
        Trunk + distogram kwargs from
        :func:`tps_cofolding.evaluation.confidence_rescore.build_confidence_network_kwargs`.
    confidence_chunk_size
        Max structures per confidence forward. ``None`` uses 8, or
        ``TPS_POCKET_PLDDT_CONFIDENCE_CHUNK`` when that env var is set.
        A chunk that OOMs is retried at half width (floor 1).

    Returns
    -------
    Callable
        ``(N, 3) -> scalar`` or ``(B, N, 3) -> (B,)``. Batches larger
        than the chunk size issue one confidence forward per chunk.
    """
    pocket_idx = np.asarray(indexer.pocket_heavy_idx, dtype=np.int64)
    s_inputs = network_kwargs["s_inputs"]
    s_repr = network_kwargs.get("s", network_kwargs.get("s_trunk"))
    z_repr = network_kwargs.get("z", network_kwargs.get("z_trunk"))
    feats = network_kwargs["feats"]
    pred_distogram_logits = network_kwargs["pred_distogram_logits"]
    token_level = bool(getattr(confidence_module, "token_level_confidence", True))
    if s_repr is None or z_repr is None or pred_distogram_logits is None:
        raise KeyError(
            "make_pocket_plddt_cv: network_kwargs missing s/z/pred_distogram_logits",
        )
    chunk_limit = _resolve_pocket_plddt_chunk_size(confidence_chunk_size)
    from tps_cofolding.backends.boltz.confidence_accel import (
        CachedConfidenceRunner,
        is_boltz_confidence_module,
    )

    cached_runner = (
        CachedConfidenceRunner(
            confidence_module,
            s_inputs=s_inputs,
            s=s_repr,
            z=z_repr,
            feats=feats,
            pred_distogram_logits=pred_distogram_logits,
        )
        if is_boltz_confidence_module(confidence_module)
        else None
    )

    def _score_chunk(x_chunk: torch.Tensor, *, n_atoms: int, dtype: torch.dtype) -> torch.Tensor:
        batch = int(x_chunk.shape[0])
        if cached_runner is not None:
            out = cached_runner(x_chunk, heads="plddt")
        else:
            with torch.inference_mode():
                out = confidence_module(
                    s_inputs=s_inputs.detach(),
                    s=s_repr.detach(),
                    z=z_repr.detach(),
                    x_pred=x_chunk.detach(),
                    feats=feats,
                    pred_distogram_logits=pred_distogram_logits.detach(),
                    multiplicity=batch,
                )
        atom_plddt = _atom_plddt_from_confidence_output(
            out,
            feats,
            n_atoms=n_atoms,
            token_level_confidence=token_level,
        )
        pocket_t = torch.as_tensor(pocket_idx, dtype=torch.long, device=atom_plddt.device)
        return atom_plddt[:, pocket_t].mean(dim=-1).to(dtype=dtype, device=x_chunk.device)

    def _score_chunked(batched: torch.Tensor) -> torch.Tensor:
        n_batch = int(batched.shape[0])
        n_atoms = int(batched.shape[1])
        parts: list[torch.Tensor] = []
        start = 0
        current = min(chunk_limit, n_batch)
        logged_halve = False
        while start < n_batch:
            size = min(current, n_batch - start)
            try:
                parts.append(
                    _score_chunk(
                        batched[start : start + size],
                        n_atoms=n_atoms,
                        dtype=batched.dtype,
                    )
                )
                start += size
            except RuntimeError:
                if size <= 1:
                    raise
                current = max(1, size // 2)
                if not logged_halve:
                    logger.warning(
                        "pocket_plddt: confidence chunk of %s OOM; retrying with chunk_size=%s",
                        size,
                        current,
                    )
                    logged_halve = True
                _empty_cuda_cache()
        return torch.cat(parts, dim=0)

    def _cv(inp: torch.Tensor) -> torch.Tensor:
        if not isinstance(inp, torch.Tensor):
            x = _coords_torch(inp)[0]
        else:
            x = _as_coords_n3(inp)
        batched = x.unsqueeze(0) if x.dim() == 2 else x
        if pocket_idx.size == 0:
            return _zero_cv(x)
        values = _score_chunked(batched)
        return _squeeze_pose_cv(values.to(dtype=x.dtype, device=x.device), x)

    _cv.__name__ = name
    _cv.pocket_heavy_idx = pocket_idx
    _cv.confidence_chunk_size = chunk_limit
    return _cv


# --- H-bond count (distance-only proxy, no explicit H) ---------------------

def protein_ligand_hbond_count(
    snapshot,
    indexer: PoseCVIndexer,
    cutoff: float = 3.5,
) -> torch.Tensor:
    """H-bond proxy count as a scalar tensor on the snapshot's device."""
    if len(indexer.ligand_no_idx) == 0 or len(indexer.pocket_no_idx) == 0:
        x = _coords_torch(snapshot)[0]
        return _zero_cv(x)

    x = _coords_torch(snapshot)[0]
    dev = x.device
    prot_no = x[torch.as_tensor(indexer.pocket_no_idx, dtype=torch.long, device=dev)]
    lig_no = x[torch.as_tensor(indexer.ligand_no_idx, dtype=torch.long, device=dev)]

    with torch.no_grad():
        dists = torch.cdist(prot_no.unsqueeze(0), lig_no.unsqueeze(0))[0]
        return (dists < cutoff).sum().to(x.dtype)


def _prot_lig_hbond_count_from_coords(
    x: torch.Tensor,
    indexer: PoseCVIndexer,
    cutoff: float = 3.5,
) -> torch.Tensor:
    if len(indexer.ligand_no_idx) == 0 or len(indexer.pocket_no_idx) == 0:
        return _zero_cv(x)
    prot_no = _index_atoms(
        x, torch.as_tensor(indexer.pocket_no_idx, dtype=torch.long, device=x.device)
    )
    lig_no = _index_atoms(
        x, torch.as_tensor(indexer.ligand_no_idx, dtype=torch.long, device=x.device)
    )
    if prot_no.dim() == 2:
        prot_no = prot_no.unsqueeze(0)
        lig_no = lig_no.unsqueeze(0)
    dists = torch.cdist(prot_no, lig_no)
    counts = (dists < cutoff).sum(dim=(-2, -1)).to(x.dtype)
    return _squeeze_pose_cv(counts, x)


def make_protein_ligand_hbond_count_cv(
    name: str,
    indexer: PoseCVIndexer,
    cutoff: float = 3.5,
) -> Callable:
    """Return a CV callable ``(coords_or_frame) -> Tensor`` for H-bond count."""
    def _cv(inp, _idx=indexer, _cutoff=cutoff) -> torch.Tensor:
        if isinstance(inp, torch.Tensor):
            return _pose_cv_from_tensor(
                inp, lambda x: _prot_lig_hbond_count_from_coords(x, _idx, _cutoff)
            )
        return protein_ligand_hbond_count(inp, _idx, _cutoff)

    _cv.__name__ = name
    return _cv
