"""OpenMM-compatible harmonic angles and dihedral angles (vectorized torch).

Geometry matches OpenMM Reference kernels:
- ``ReferenceAngleBondIxn`` (harmonic angles)
- ``ReferenceProperDihedralBond`` / ``ReferenceCustomTorsionIxn`` (dihedrals)
- ``ReferenceCMAPTorsionIxn`` (CMAP grid indexing uses ``cmap_theta_for_grid``)
"""

from __future__ import annotations

import math

import torch

_TWO_PI = 2.0 * math.pi


def openmm_harmonic_angle(
    xi: torch.Tensor,
    xj: torch.Tensor,
    xk: torch.Tensor,
) -> torch.Tensor:
    """Signed interior angle at apex ``j`` for atoms ``(i, j, k)``.

    Parameters
    ----------
    xi, xj, xk : (..., 3)
        Coordinates in Å.

    Returns
    -------
    theta : (...)
        Angle in radians, same convention as OpenMM ``HarmonicAngleForce``.
    """
    a = xi - xj
    b = xk - xj
    cross = torch.linalg.cross(a, b, dim=-1).norm(dim=-1)
    dot = (a * b).sum(dim=-1)
    return torch.atan2(cross.clamp(min=1e-12), dot)


def openmm_dihedral_theta(
    p0: torch.Tensor,
    p1: torch.Tensor,
    p2: torch.Tensor,
    p3: torch.Tensor,
) -> torch.Tensor:
    """Dihedral angle θ for atoms ``(i, j, k, l)`` = ``(p0, p1, p2, p3)``.

    Matches OpenMM ``PeriodicTorsionForce`` / ``CustomTorsionForce`` θ ∈ [-π, π]
    (cis-zero convention per OpenMM docs).
    """
    b1 = p1 - p0
    b2 = p2 - p1
    b3 = p3 - p2
    n1 = torch.linalg.cross(b1, b2, dim=-1)
    n2 = torch.linalg.cross(b2, b3, dim=-1)
    b2_norm = b2.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    m1 = torch.linalg.cross(n1, b2 / b2_norm, dim=-1)
    x = (n1 * n2).sum(dim=-1)
    y = (m1 * n2).sum(dim=-1)
    return torch.atan2(-y, x)


def cmap_theta_for_grid(theta: torch.Tensor) -> torch.Tensor:
    """Map dihedral θ to ``[0, 2π)`` for CMAP spline grid lookup (OpenMM CMAP)."""
    return torch.remainder(theta + _TWO_PI, _TWO_PI)


__all__ = [
    "cmap_theta_for_grid",
    "openmm_dihedral_theta",
    "openmm_harmonic_angle",
]
