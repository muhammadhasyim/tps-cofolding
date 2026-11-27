"""RMSD to a reference, on coordinate tensors and snapshots.

Scalar functions on coordinate tensors / snapshots used for diagnostics and
TPS+OPES collective variables.  The ``make_*_cv`` factories return plain
``Callable[[torch.Tensor], torch.Tensor]`` objects — no OpenPathSampling
dependency.
"""

from __future__ import annotations

from typing import Callable
import numpy as np
import torch

from tps_cofolding.cvs.snapshot_coords import _coords_torch

__all__ = [
    "kabsch_rmsd_aligned",
    "make_rmsd_cv",
    "rmsd_to_reference",
    "rmsd_to_reference_from_coords",
]


def rmsd_to_reference(
    snapshot,
    reference: torch.Tensor,
    atom_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """RMSD (no alignment) between snapshot coords and ``reference`` (M, 3).

    Returns a scalar tensor on the snapshot's device.
    """
    x = _coords_torch(snapshot)[0]
    ref = reference.to(device=x.device, dtype=x.dtype)
    if atom_mask is not None:
        m = atom_mask[0] if atom_mask.dim() > 1 else atom_mask
        sel = m.bool()
        d = (x[sel] - ref[sel]).pow(2).sum(dim=-1).mean()
    else:
        d = (x - ref).pow(2).sum(dim=-1).mean()
    return torch.sqrt(d + 1e-12)


def rmsd_to_reference_from_coords(
    coords: torch.Tensor,
    reference: torch.Tensor,
    atom_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """RMSD (no alignment) from a ``(B, M, 3)`` or ``(M, 3)`` coordinate tensor.

    Returns a scalar tensor on the same device as *coords*.
    """
    x = coords[0] if coords.dim() == 3 else coords
    ref = reference.to(device=x.device, dtype=x.dtype)
    if atom_mask is not None:
        m = atom_mask[0] if atom_mask.dim() > 1 else atom_mask
        sel = m.bool()
        d = (x[sel] - ref[sel]).pow(2).sum(dim=-1).mean()
    else:
        d = (x - ref).pow(2).sum(dim=-1).mean()
    return torch.sqrt(d + 1e-12)


def kabsch_rmsd_aligned(
    coords_a: np.ndarray,
    coords_b: np.ndarray,
) -> float:
    """Kabsch-superposed RMSD between two coordinate sets (N, 3) in any consistent unit.

    Optimally superimposes ``coords_a`` onto ``coords_b`` via a proper rotation
    (det R = +1) and then computes the root-mean-square deviation.

    Algorithm (Kabsch 1976):
      1. Centre both sets at the origin.
      2. Compute the cross-covariance matrix H = P^T Q.
      3. SVD: H = U S V^T.
      4. Correct for reflections: d = sign(det(V U^T)).
      5. Optimal rotation: R = V diag(1, 1, d) U^T.
      6. RMSD = sqrt(mean ||R P_i - Q_i||^2).

    Args:
        coords_a: (N, 3) array — coordinates to rotate (e.g. pre-minimization Cα).
        coords_b: (N, 3) array — reference coordinates (e.g. post-minimization Cα).

    Returns:
        RMSD in the same units as the input coordinates.
    """
    coords_a = np.asarray(coords_a, dtype=np.float64)
    coords_b = np.asarray(coords_b, dtype=np.float64)
    if coords_a.shape != coords_b.shape or coords_a.ndim != 2 or coords_a.shape[1] != 3:
        raise ValueError(
            f"Both arrays must have shape (N, 3); got {coords_a.shape} and {coords_b.shape}"
        )
    P = coords_a - coords_a.mean(axis=0)
    Q = coords_b - coords_b.mean(axis=0)
    H = P.T @ Q
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    correction = np.diag([1.0, 1.0, d])
    R = Vt.T @ correction @ U.T
    P_rot = P @ R.T
    return float(np.sqrt(((P_rot - Q) ** 2).sum(axis=-1).mean()))


def make_rmsd_cv(
    name: str,
    reference: np.ndarray | torch.Tensor,
    atom_mask: torch.Tensor | None = None,
) -> Callable:
    """Return a CV callable ``(coords: Tensor) -> Tensor`` for RMSD to reference."""
    ref = torch.as_tensor(reference, dtype=torch.float32)

    def _cv(inp, _ref: torch.Tensor = ref, _atom_mask: torch.Tensor | None = atom_mask) -> torch.Tensor:
        if isinstance(inp, torch.Tensor):
            return rmsd_to_reference_from_coords(inp, _ref, _atom_mask)
        return rmsd_to_reference(inp, _ref, _atom_mask)

    _cv.__name__ = name
    return _cv
