"""Distances, torsions, Ramachandran outliers."""

from __future__ import annotations

import torch

from tps_cofolding.cvs.snapshot_coords import _coords_torch

__all__ = [
    "distance_from_coords",
    "ramachandran_outlier_fraction",
    "torsion_from_coords",
]


def _dihedral_deg_batch(x: torch.Tensor, quads: torch.Tensor) -> torch.Tensor:
    """Dihedral angles (degrees) for atom quadruples. ``quads`` is (K, 4) long indices into ``x``."""
    p = x[quads.long()]  # (K, 4, 3)
    b1 = p[:, 1] - p[:, 0]
    b2 = p[:, 2] - p[:, 1]
    b3 = p[:, 3] - p[:, 2]
    n1 = torch.linalg.cross(b1, b2, dim=-1)
    n2 = torch.linalg.cross(b2, b3, dim=-1)
    b2n = b2 / (b2.norm(dim=-1, keepdim=True) + 1e-10)
    m1 = torch.linalg.cross(n1, b2n, dim=-1)
    x_ = (n1 * n2).sum(dim=-1)
    y_ = (m1 * n2).sum(dim=-1)
    return torch.atan2(y_, x_) * (180.0 / torch.pi)


def ramachandran_outlier_fraction(
    snapshot,
    backbone_indices: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fraction of residues with (phi, psi) outside simplified allowed regions; scalar tensor."""
    if backbone_indices is None:
        x0 = _coords_torch(snapshot)[0]
        return torch.zeros((), device=x0.device, dtype=torch.float32)
    x = _coords_torch(snapshot)[0]  # (N_atoms, 3)
    n_res = backbone_indices.shape[0]
    if n_res < 2:
        return torch.zeros((), device=x.device, dtype=torch.float32)
    idx = backbone_indices.long()
    k = n_res - 2  # residues with both phi and psi: i = 1 .. n_res-2
    if k <= 0:
        return torch.zeros((), device=x.device, dtype=torch.float32)
    device = x.device
    rows = torch.arange(1, n_res - 1, device=device)
    phi_quads = torch.stack(
        [
            idx[rows - 1, 2],
            idx[rows, 0],
            idx[rows, 1],
            idx[rows, 2],
        ],
        dim=1,
    )
    psi_quads = torch.stack(
        [
            idx[rows, 0],
            idx[rows, 1],
            idx[rows, 2],
            idx[rows + 1, 0],
        ],
        dim=1,
    )
    phi = _dihedral_deg_batch(x, phi_quads)
    psi = _dihedral_deg_batch(x, psi_quads)
    finite = torch.isfinite(phi) & torch.isfinite(psi)
    alpha = (phi >= -160.0) & (phi <= -20.0) & (psi >= -120.0) & (psi <= 50.0)
    beta = (phi >= -160.0) & (phi <= -40.0) & (
        ((psi >= 90.0) & (psi <= 180.0)) | ((psi >= -180.0) & (psi <= -150.0))
    )
    lhelix = (phi >= 40.0) & (phi <= 100.0) & (psi >= 20.0) & (psi <= 100.0)
    allowed = alpha | beta | lhelix
    classified = finite
    n_classified = classified.sum().to(dtype=torch.float32)
    outliers = classified & ~allowed
    n_out = outliers.sum().to(dtype=torch.float32)
    return torch.where(
        n_classified > 0,
        n_out / n_classified.clamp(min=1.0),
        torch.zeros((), device=device, dtype=torch.float32),
    )


def distance_from_coords(coords: torch.Tensor, atom_i: int, atom_j: int) -> torch.Tensor:
    """Euclidean distance between two atoms (PLUMED ``DISTANCE ATOMS=i,j``).

    ``coords`` is ``(M, 3)`` or ``(B, M, 3)``; returns a 0-dim tensor (uses
    the first batch element for batched input, matching the other CVs here).
    """
    x = coords[0] if coords.dim() == 3 else coords
    return torch.linalg.norm(x[int(atom_i)] - x[int(atom_j)])


def torsion_from_coords(coords: torch.Tensor, atoms: "torch.Tensor | list[int]") -> torch.Tensor:
    """Dihedral angle in radians for 4 atom indices (PLUMED ``TORSION ATOMS=i,j,k,l``).

    ``atoms`` is a length-4 sequence of indices into ``coords``. Returns a
    0-dim tensor in ``(-pi, pi]``, matching PLUMED's TORSION convention
    (this module's :func:`_dihedral_deg_batch` returns degrees instead).
    """
    x = coords[0] if coords.dim() == 3 else coords
    quad = torch.as_tensor(atoms, device=x.device, dtype=torch.long).reshape(1, 4)
    deg = _dihedral_deg_batch(x, quad)[0]
    return deg * (torch.pi / 180.0)
