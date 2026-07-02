"""GPU-accelerated hydrogen placement for the AMOEBA OpenMM teacher.

After the first ``addHydrogens`` call in ``_build_context``, the protein
sequence — and therefore the H topology — never changes across diffusion
steps.  Only the heavy-atom coordinates change.  This module extracts
"placement rules" from the initial OpenMM topology once, then uses a
fully-vectorised PyTorch kernel to reconstruct all-atom positions on GPU
in <1 ms per call, replacing the 25 s+ per-call ``addHydrogens``.

Algorithm
---------
For each H atom bonded to parent heavy atom P with reference heavy atoms R1
and R2:

    e1 = normalize(P - R1)
    e3 = normalize(cross(e1, R2 - R1))
    e2 = cross(e3, e1)

    # Stored once from the initial (addHydrogens) placement:
    h_local = [(H - P)·e1, (H - P)·e2, (H - P)·e3]

    # For new positions P', R1', R2':
    e1' = normalize(P' - R1')
    e3' = normalize(cross(e1', R2' - R1'))
    e2' = cross(e3', e1')
    H'  = P' + h_local[0]*e1' + h_local[1]*e2' + h_local[2]*e3'

For terminal atoms where only one reference is available (e.g. N-terminal
NH3+), e2/e3 are completed from a fixed global vector, preserving the
in-plane geometry and fixing only the out-of-plane dihedral at its
initial value — acceptable for freely-rotating methyl / amino groups.

Units
-----
All positions are in **nanometres** (OpenMM native units).  Callers are
responsible for Å ↔ nm conversion.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)


# A small fixed global vector used as fallback when only one reference
# exists for a terminal H.  Chosen not to be parallel to any common bond.
_FALLBACK_REF = torch.tensor([0.1, 0.7, 0.7], dtype=torch.float64)


@dataclass
class HPlacementRules:
    """Precomputed geometry for GPU-accelerated H placement.

    All tensor fields are on the same device and can be moved with
    ``.to(device)``.

    Attributes
    ----------
    h_atom_omm_indices
        Shape ``(N_H,)``.  OpenMM atom index for each H atom.
    heavy_atom_omm_indices
        Shape ``(N_heavy,)``.  OpenMM atom index for each heavy atom
        (in the same order as received from the caller — i.e. protein-only
        OpenMM topology, with only heavy atoms listed).
    parent_heavy_idx
        Shape ``(N_H,)``.  Index into ``[0, N_heavy)`` identifying each H's
        bonded heavy-atom parent.
    ref1_heavy_idx
        Shape ``(N_H,)``.  Index into ``[0, N_heavy)`` for the first reference
        heavy atom.  ``-1`` means no reference is available.
    ref2_heavy_idx
        Shape ``(N_H,)``.  Index into ``[0, N_heavy)`` for the second reference
        heavy atom.  ``-1`` means only one reference was available.
    has_ref1
        Shape ``(N_H,)`` bool.  True where ``ref1_heavy_idx >= 0``.
    has_ref2
        Shape ``(N_H,)`` bool.  True where ``ref2_heavy_idx >= 0``.
    h_local
        Shape ``(N_H, 3)``.  H displacement from its parent expressed in the
        local coordinate frame ``(e1, e2, e3)`` defined above, in nm.
    n_total_omm
        Total atom count in the OpenMM protein-only topology (heavy + H).
    """

    h_atom_omm_indices: torch.Tensor       # (N_H,) long
    heavy_atom_omm_indices: torch.Tensor   # (N_heavy,) long
    parent_heavy_idx: torch.Tensor         # (N_H,) long
    ref1_heavy_idx: torch.Tensor           # (N_H,) long
    ref2_heavy_idx: torch.Tensor           # (N_H,) long
    has_ref1: torch.Tensor                 # (N_H,) bool
    has_ref2: torch.Tensor                 # (N_H,) bool
    h_local: torch.Tensor                  # (N_H, 3) float64
    n_total_omm: int

    def to(self, device: str | torch.device) -> "HPlacementRules":
        """Return a copy with all tensors on *device*."""
        return HPlacementRules(
            h_atom_omm_indices=self.h_atom_omm_indices.to(device),
            heavy_atom_omm_indices=self.heavy_atom_omm_indices.to(device),
            parent_heavy_idx=self.parent_heavy_idx.to(device),
            ref1_heavy_idx=self.ref1_heavy_idx.to(device),
            ref2_heavy_idx=self.ref2_heavy_idx.to(device),
            has_ref1=self.has_ref1.to(device),
            has_ref2=self.has_ref2.to(device),
            h_local=self.h_local.to(device),
            n_total_omm=self.n_total_omm,
        )

    @property
    def device(self) -> torch.device:
        return self.h_local.device


def extract_h_placement_rules(
    topology: object,
    positions_nm: np.ndarray,
) -> "HPlacementRules":
    """Extract H-placement rules from a fully protonated OpenMM topology.

    This function is CPU-only and runs **once** after the first successful
    ``addHydrogens`` call in ``_build_context``.  It returns an
    :class:`HPlacementRules` on CPU; call ``.to(device)`` to move to GPU.

    Parameters
    ----------
    topology
        An ``openmm.app.Topology`` object after hydrogen addition.
    positions_nm
        Shape ``(n_atoms, 3)``, nm — positions from the OpenMM context
        after ``addHydrogens`` (but before any minimisation, to guarantee
        the topology and positions agree exactly).

    Returns
    -------
    HPlacementRules
        On CPU.
    """
    pos = np.asarray(positions_nm, dtype=np.float64)  # (n_total, 3) nm

    n_total = topology.getNumAtoms()
    if pos.shape[0] != n_total:
        raise ValueError(
            f"positions_nm has {pos.shape[0]} rows but topology has {n_total} atoms"
        )

    # ------------------------------------------------------------------ #
    # Step 1: Classify atoms as heavy or H; build index maps              #
    # ------------------------------------------------------------------ #
    is_h = np.zeros(n_total, dtype=bool)
    for atom in topology.atoms():
        if atom.element is None or atom.element.symbol == "H":
            is_h[atom.index] = True

    heavy_omm_indices = np.where(~is_h)[0]          # (N_heavy,)
    h_omm_indices = np.where(is_h)[0]               # (N_H,)

    # Map: OpenMM atom index → index in heavy_omm_indices array
    omm_to_heavy_idx = np.full(n_total, -1, dtype=np.int64)
    for j, omm_i in enumerate(heavy_omm_indices):
        omm_to_heavy_idx[omm_i] = j

    # ------------------------------------------------------------------ #
    # Step 2: For each H atom find its parent and reference heavy atoms   #
    # ------------------------------------------------------------------ #
    # Build adjacency: OpenMM atom index → list of neighbour OpenMM indices
    neighbours: list[list[int]] = [[] for _ in range(n_total)]
    for bond in topology.bonds():
        a, b = bond.atom1.index, bond.atom2.index
        neighbours[a].append(b)
        neighbours[b].append(a)

    parent_heavy = np.full(len(h_omm_indices), -1, dtype=np.int64)
    ref1_heavy = np.full(len(h_omm_indices), -1, dtype=np.int64)
    ref2_heavy = np.full(len(h_omm_indices), -1, dtype=np.int64)

    n_fallback = 0
    for hi, h_omm in enumerate(h_omm_indices):
        # Parent: the one heavy-atom neighbour of H
        heavy_nbrs_of_h = [n for n in neighbours[h_omm] if not is_h[n]]
        if not heavy_nbrs_of_h:
            # Isolated H (should never happen in a valid topology)
            logger.warning("H atom %d has no heavy-atom neighbour; will use zero offset.", h_omm)
            continue
        p_omm = heavy_nbrs_of_h[0]
        parent_heavy[hi] = omm_to_heavy_idx[p_omm]

        # References: heavy-atom neighbours of the parent (excluding the H itself)
        heavy_nbrs_of_parent = [
            n for n in neighbours[p_omm] if not is_h[n]
        ]
        if len(heavy_nbrs_of_parent) >= 1:
            ref1_heavy[hi] = omm_to_heavy_idx[heavy_nbrs_of_parent[0]]
        if len(heavy_nbrs_of_parent) >= 2:
            ref2_heavy[hi] = omm_to_heavy_idx[heavy_nbrs_of_parent[1]]

        if len(heavy_nbrs_of_parent) == 0:
            n_fallback += 1

    if n_fallback:
        logger.warning(
            "extract_h_placement_rules: %d H atoms have a parent with no heavy-atom "
            "neighbours; their positions will be fixed at the initial geometry offset.",
            n_fallback,
        )

    # ------------------------------------------------------------------ #
    # Step 3: Compute h_local — H displacement in the local frame        #
    # ------------------------------------------------------------------ #
    # Convert to tensors for the frame computation (reuse place_hydrogens logic)
    pos_t = torch.from_numpy(pos)                                  # (n_total, 3)
    heavy_pos_t = pos_t[heavy_omm_indices]                         # (N_heavy, 3)
    h_pos_t = pos_t[h_omm_indices]                                 # (N_H, 3)

    parent_t = torch.from_numpy(parent_heavy)                      # (N_H,) long
    ref1_t = torch.from_numpy(ref1_heavy)
    ref2_t = torch.from_numpy(ref2_heavy)

    has_ref1 = ref1_t >= 0                                         # (N_H,) bool
    has_ref2 = ref2_t >= 0

    # Safe-clamp so we can index even when index is -1
    ref1_safe = ref1_t.clamp(min=0)
    ref2_safe = ref2_t.clamp(min=0)

    parent_pos = heavy_pos_t[parent_t]                             # (N_H, 3)
    ref1_pos = torch.where(
        has_ref1.unsqueeze(-1), heavy_pos_t[ref1_safe], parent_pos
    )
    ref2_pos = torch.where(
        has_ref2.unsqueeze(-1), heavy_pos_t[ref2_safe], parent_pos
    )

    e1, e2, e3 = _build_frame(parent_pos, ref1_pos, ref2_pos, has_ref1, has_ref2)

    # H displacement from parent in global coords
    delta = h_pos_t - parent_pos                                   # (N_H, 3)

    # Project onto local frame
    h_local = torch.stack([
        (delta * e1).sum(-1),
        (delta * e2).sum(-1),
        (delta * e3).sum(-1),
    ], dim=-1)                                                     # (N_H, 3)

    logger.info(
        "H placement rules extracted: %d heavy atoms, %d H atoms, "
        "%d with two refs, %d with one ref, %d with no ref.",
        len(heavy_omm_indices),
        len(h_omm_indices),
        int((has_ref1 & has_ref2).sum()),
        int((has_ref1 & ~has_ref2).sum()),
        int((~has_ref1).sum()),
    )

    return HPlacementRules(
        h_atom_omm_indices=torch.from_numpy(h_omm_indices).long(),
        heavy_atom_omm_indices=torch.from_numpy(heavy_omm_indices).long(),
        parent_heavy_idx=parent_t,
        ref1_heavy_idx=ref1_t,
        ref2_heavy_idx=ref2_t,
        has_ref1=has_ref1,
        has_ref2=has_ref2,
        h_local=h_local,
        n_total_omm=n_total,
    )


def place_hydrogens(
    heavy_pos_nm: torch.Tensor,
    rules: HPlacementRules,
) -> torch.Tensor:
    """Reconstruct all-atom positions from protein heavy-atom positions.

    Deprecated when ``BOLTZ_ALL_ATOM=1``: the neural network diffuses H coords
    from the fixed OpenMM inventory instead of per-step GPU H placement.
    """
    import os

    if os.environ.get("BOLTZ_ALL_ATOM", "").strip().lower() in ("1", "true", "yes"):
        raise RuntimeError(
            "place_hydrogens() is disabled in boltz_all_atom mode; "
            "H coordinates are predicted by the diffusion model, not rebuilt per step."
        )

    device = heavy_pos_nm.device
    if rules.device != device:
        raise ValueError(
            f"heavy_pos_nm is on {device} but HPlacementRules is on {rules.device}; "
            "call rules.to(device) first."
        )

    heavy_pos = heavy_pos_nm.double()  # ensure float64 for geometric precision

    parent_pos = heavy_pos[rules.parent_heavy_idx]       # (N_H, 3)
    ref1_pos = torch.where(
        rules.has_ref1.unsqueeze(-1),
        heavy_pos[rules.ref1_heavy_idx.clamp(min=0)],
        parent_pos,
    )
    ref2_pos = torch.where(
        rules.has_ref2.unsqueeze(-1),
        heavy_pos[rules.ref2_heavy_idx.clamp(min=0)],
        parent_pos,
    )

    e1, e2, e3 = _build_frame(parent_pos, ref1_pos, ref2_pos, rules.has_ref1, rules.has_ref2)

    # Reconstruct H positions from stored local-frame displacements
    h_pos = (
        parent_pos
        + rules.h_local[:, 0:1] * e1
        + rules.h_local[:, 1:2] * e2
        + rules.h_local[:, 2:3] * e3
    )                                                    # (N_H, 3)

    # Assemble full all-atom position array in OpenMM topology order
    all_pos = torch.zeros(rules.n_total_omm, 3, dtype=torch.float64, device=device)
    all_pos[rules.heavy_atom_omm_indices] = heavy_pos
    all_pos[rules.h_atom_omm_indices] = h_pos

    return all_pos


# ------------------------------------------------------------------ #
# Private helpers                                                     #
# ------------------------------------------------------------------ #

def _build_frame(
    parent_pos: torch.Tensor,
    ref1_pos: torch.Tensor,
    ref2_pos: torch.Tensor,
    has_ref1: torch.Tensor,
    has_ref2: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build a right-handed orthonormal frame (e1, e2, e3) per H atom.

    Parameters
    ----------
    parent_pos, ref1_pos, ref2_pos
        Each ``(N_H, 3)``.  When ``has_ref1[i]`` is False, ``ref1_pos[i]``
        should equal ``parent_pos[i]`` (so v1 is zero and the fallback fires).
    has_ref1, has_ref2
        ``(N_H,)`` bool masks.

    Returns
    -------
    e1, e2, e3
        Each ``(N_H, 3)``, orthonormal.
    """
    device = parent_pos.device
    dtype = parent_pos.dtype
    N_H = parent_pos.shape[0]

    # Primary axis: parent → ref1 direction (reversed: parent - ref1)
    v1 = parent_pos - ref1_pos                         # (N_H, 3)

    # Fallback for atoms without ref1: use a fixed global vector
    fallback_v1 = _FALLBACK_REF.to(device=device, dtype=dtype).expand(N_H, 3)
    v1 = torch.where(has_ref1.unsqueeze(-1), v1, fallback_v1)
    e1 = F.normalize(v1, dim=-1)                       # (N_H, 3)

    # Secondary axis: ref2 - ref1 (or parent - ref1 when ref2 absent)
    v2 = ref2_pos - ref1_pos                           # (N_H, 3)
    fallback_v2_raw = _FALLBACK_REF.roll(1, 0).to(device=device, dtype=dtype).expand(N_H, 3)
    v2 = torch.where(has_ref2.unsqueeze(-1), v2, fallback_v2_raw)

    # e3 = normalize(e1 × v2); handle near-parallel case
    e3_raw = torch.linalg.cross(e1, v2, dim=-1)       # (N_H, 3)
    e3_norm = e3_raw.norm(dim=-1, keepdim=True)        # (N_H, 1)

    # Where e1 and v2 are (near-)parallel, pick an arbitrary perpendicular
    too_small = (e3_norm < 1e-8).expand_as(e3_raw)
    perp_fallback = torch.linalg.cross(
        e1,
        _FALLBACK_REF.roll(2, 0).to(device=device, dtype=dtype).expand(N_H, 3),
        dim=-1,
    )
    e3 = F.normalize(
        torch.where(too_small, perp_fallback, e3_raw), dim=-1
    )                                                  # (N_H, 3)

    e2 = torch.linalg.cross(e3, e1, dim=-1)           # (N_H, 3) — already unit

    return e1, e2, e3
