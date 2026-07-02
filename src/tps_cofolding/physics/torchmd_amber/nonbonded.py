"""NoCutoff all-pairs LJ + Coulomb with exact OpenMM exception handling."""

from __future__ import annotations

import torch

from tps_cofolding.physics.amber.bonded_energy import (
    NonbondedExceptionCache,
    _KJ_PER_MOL_TO_EV,
    _ONE_4PI_EPS0,
    nonbonded_exception_energy_torch,
)
from tps_cofolding.physics.torchmd_amber.pair_tiles import (
    PairTileWorkspace,
    iter_pair_tiles,
    pair_distance_tile,
    upper_triangle_mask,
)
from tps_cofolding.physics.torchmd_amber.params import NonbondedExclusionCache, NonbondedParticleCache

_ANGSTROM_TO_NM = 0.1


def _lj_coulomb_pair_energy(
    r_nm: torch.Tensor,
    chargeprod: torch.Tensor,
    sigma_nm: torch.Tensor,
    epsilon_kj: torch.Tensor,
    *,
    dtype: torch.dtype,
) -> torch.Tensor:
    """OpenMM NonbondedForce pair energy (kJ/mol) → convert to eV."""
    inv_r = 1.0 / r_nm.clamp(min=1e-12)
    coul_kj = _ONE_4PI_EPS0 * chargeprod.to(dtype) * inv_r
    sr6 = (sigma_nm.to(dtype) * inv_r) ** 6
    lj_kj = 4.0 * epsilon_kj.to(dtype) * (sr6 * sr6 - sr6)
    return (coul_kj + lj_kj) * _KJ_PER_MOL_TO_EV


def _lj_coulomb_pair_force_on_i(
    diff_ang: torch.Tensor,
    r_ang: torch.Tensor,
    chargeprod: torch.Tensor,
    sigma_nm: torch.Tensor,
    epsilon_kj: torch.Tensor,
    *,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Force on atom *i* from pair ``(i, j)`` in eV/Å (ASE sign, ``F = -∇E``).

    Parameters
    ----------
    diff_ang : (..., 3)
        ``r_i - r_j`` in Å.
    r_ang : (...)
        Interatomic distance in Å.
    """
    r_nm = (r_ang * _ANGSTROM_TO_NM).clamp(min=1e-12)
    inv_r_nm = 1.0 / r_nm
    inv_r_nm2 = inv_r_nm * inv_r_nm
    cp = chargeprod.to(dtype)
    sig = sigma_nm.to(dtype)
    eps = epsilon_kj.to(dtype)

    # ∂E/∂r_nm (kJ/mol/nm) for Coulomb and LJ, then chain rule ∂r_nm/∂x = 0.1 * diff/r_ang.
    coul_dedr = -_ONE_4PI_EPS0 * cp * inv_r_nm2
    sr6 = (sig * inv_r_nm) ** 6
    lj_dedr = -24.0 * eps * sr6 * (2.0 * sr6 - 1.0) * inv_r_nm
    dedr_nm = (coul_dedr + lj_dedr) * _KJ_PER_MOL_TO_EV
    r_safe_ang = r_ang.clamp(min=1e-12)
    unit = diff_ang.to(dtype) / r_safe_ang.unsqueeze(-1)
    return -dedr_nm.unsqueeze(-1) * _ANGSTROM_TO_NM * unit


def _accumulate_pair_forces_tile(
    forces: torch.Tensor,
    diff_nm: torch.Tensor,
    valid: torch.Tensor,
    fi: torch.Tensor,
    i0: int,
    i1: int,
    j0: int,
    j1: int,
) -> None:
    """Scatter upper-triangle pair forces onto ``forces`` ``(B, N, 3)``."""
    if not valid.any():
        return
    B = forces.shape[0]
    ti = i1 - i0
    tj = j1 - j0
    mask = valid.unsqueeze(0).expand(B, -1, -1)
    fi_m = fi * mask.unsqueeze(-1)
    fj_m = -fi_m

    ii_local = torch.arange(ti, device=forces.device)
    jj_local = torch.arange(tj, device=forces.device)
    pair_valid = valid[ii_local[:, None], jj_local[None, :]]
    if not pair_valid.any():
        return
    pi, pj = pair_valid.nonzero(as_tuple=True)
    gi = i0 + pi
    gj = j0 + pj
    fi_sel = fi_m[:, pi, pj, :]
    fj_sel = fj_m[:, pi, pj, :]
    forces.index_add_(1, gi, fi_sel)
    forces.index_add_(1, gj, fj_sel)


def nonbonded_pair_energy_tiled(
    particles: NonbondedParticleCache,
    exceptions: NonbondedExceptionCache,
    exclusions: NonbondedExclusionCache,
    x_boltz: torch.Tensor,
    *,
    tile_size: int = 256,
    workspace: PairTileWorkspace | None = None,
) -> torch.Tensor:
    """Total nonbonded scalar energy per batch element ``(B,)`` in eV.

    Uses Lorentz-Berthelot combining for regular pairs and explicit exception
    parameters for 1-4 scaled interactions.  Pure exclusions (zero chargeProd
    and epsilon) are omitted.
    """
    if x_boltz.ndim != 3 or x_boltz.shape[-1] != 3:
        raise ValueError(f"x_boltz must be (B, N, 3), got {tuple(x_boltz.shape)}")
    B, N, _ = x_boltz.shape
    n = particles.n_boltz
    if n > N:
        raise ValueError(f"n_boltz={n} exceeds padded N={N}")
    dtype = x_boltz.dtype
    device = x_boltz.device

    q = particles.charge_e[:n].to(device=device, dtype=dtype)
    sig = particles.sigma_nm[:n].to(device=device, dtype=dtype)
    eps = particles.epsilon_kj[:n].to(device=device, dtype=dtype)
    excl_mask = exclusions.excl_mask[:n, :n].to(device=device)

    total = x_boltz.new_zeros(B)
    coords = x_boltz[:, :n, :]
    coords_nm = coords * _ANGSTROM_TO_NM
    if workspace is None:
        workspace = PairTileWorkspace(coords_nm=coords_nm, tile_size=tile_size)

    for i0, i1, j0, j1 in iter_pair_tiles(n, tile_size):
        diff, r_nm, _r2 = workspace.distance_tile(i0, i1, j0, j1)
        r_ang = r_nm / _ANGSTROM_TO_NM
        diff_ang = diff / _ANGSTROM_TO_NM
        upper = upper_triangle_mask(i0, i1, j0, j1, device)
        valid = upper & ~excl_mask[i0:i1, j0:j1]
        if not valid.any():
            continue

        qi = q[i0:i1, None]
        qj = q[None, j0:j1]
        cp = qi * qj
        sigma_ij = 0.5 * (sig[i0:i1, None] + sig[None, j0:j1])
        eps_ij = (eps[i0:i1, None] * eps[None, j0:j1]).sqrt()
        pair_e = _lj_coulomb_pair_energy(r_nm, cp, sigma_ij, eps_ij, dtype=dtype)
        total = total + (pair_e * valid).sum(dim=(-2, -1))

    if exceptions.exc_i.numel() > 0:
        exc_e = nonbonded_exception_energy_torch(exceptions, x_boltz)
        total = total + exc_e.sum(dim=-1)

    return total


def nonbonded_pair_forces_tiled(
    particles: NonbondedParticleCache,
    exceptions: NonbondedExceptionCache,
    exclusions: NonbondedExclusionCache,
    x_boltz: torch.Tensor,
    *,
    tile_size: int = 256,
    workspace: PairTileWorkspace | None = None,
) -> torch.Tensor:
    """Nonbonded forces ``(B, N, 3)`` eV/Å via analytic pair gradients."""
    if x_boltz.ndim != 3 or x_boltz.shape[-1] != 3:
        raise ValueError(f"x_boltz must be (B, N, 3), got {tuple(x_boltz.shape)}")
    B, N, _ = x_boltz.shape
    n = particles.n_boltz
    dtype = x_boltz.dtype
    device = x_boltz.device

    q = particles.charge_e[:n].to(device=device, dtype=dtype)
    sig = particles.sigma_nm[:n].to(device=device, dtype=dtype)
    eps = particles.epsilon_kj[:n].to(device=device, dtype=dtype)
    excl_mask = exclusions.excl_mask[:n, :n].to(device=device)

    forces = x_boltz.new_zeros(B, N, 3)
    coords = x_boltz[:, :n, :]
    coords_nm = coords * _ANGSTROM_TO_NM
    if workspace is None:
        workspace = PairTileWorkspace(coords_nm=coords_nm, tile_size=tile_size)

    for i0, i1, j0, j1 in iter_pair_tiles(n, tile_size):
        diff, r_nm, _r2 = workspace.distance_tile(i0, i1, j0, j1)
        r_ang = r_nm / _ANGSTROM_TO_NM
        diff_ang = diff / _ANGSTROM_TO_NM
        upper = upper_triangle_mask(i0, i1, j0, j1, device)
        valid = upper & ~excl_mask[i0:i1, j0:j1]
        if not valid.any():
            continue

        qi = q[i0:i1, None]
        qj = q[None, j0:j1]
        cp = qi * qj
        sigma_ij = 0.5 * (sig[i0:i1, None] + sig[None, j0:j1])
        eps_ij = (eps[i0:i1, None] * eps[None, j0:j1]).sqrt()
        fi = _lj_coulomb_pair_force_on_i(diff_ang, r_ang, cp, sigma_ij, eps_ij, dtype=dtype)
        _accumulate_pair_forces_tile(forces, diff_ang, valid, fi, i0, i1, j0, j1)

    if exceptions.exc_i.numel() > 0:
        need_grad = x_boltz.requires_grad
        x_exc = x_boltz if need_grad else x_boltz.detach().requires_grad_(True)
        exc_e = nonbonded_exception_energy_torch(exceptions, x_exc)
        grad = torch.autograd.grad(
            exc_e.sum(), x_exc, create_graph=need_grad, retain_graph=False
        )[0]
        forces = forces - grad

    return forces


def nonbonded_energy_torch(
    particles: NonbondedParticleCache,
    exceptions: NonbondedExceptionCache,
    exclusions: NonbondedExclusionCache,
    x_boltz: torch.Tensor,
    *,
    tile_size: int = 256,
    workspace: PairTileWorkspace | None = None,
) -> torch.Tensor:
    """Alias for scalar nonbonded energy ``(B,)`` eV."""
    return nonbonded_pair_energy_tiled(
        particles,
        exceptions,
        exclusions,
        x_boltz,
        tile_size=tile_size,
        workspace=workspace,
    )


def nonbonded_forces_torch(
    particles: NonbondedParticleCache,
    exceptions: NonbondedExceptionCache,
    exclusions: NonbondedExclusionCache,
    x_boltz: torch.Tensor,
    *,
    tile_size: int = 256,
    workspace: PairTileWorkspace | None = None,
    use_autograd: bool = False,
) -> torch.Tensor:
    """Nonbonded forces ``(B, N, 3)`` eV/Å (analytic by default)."""
    if use_autograd or x_boltz.requires_grad:
        need_grad = x_boltz.requires_grad
        x = x_boltz if need_grad else x_boltz.detach().requires_grad_(True)
        e = nonbonded_pair_energy_tiled(
            particles, exceptions, exclusions, x, tile_size=tile_size
        )
        grad = torch.autograd.grad(
            e.sum(), x, create_graph=need_grad, retain_graph=False
        )[0]
        return -grad
    return nonbonded_pair_forces_tiled(
        particles,
        exceptions,
        exclusions,
        x_boltz,
        tile_size=tile_size,
        workspace=workspace,
    )


__all__ = [
    "nonbonded_energy_torch",
    "nonbonded_forces_torch",
    "nonbonded_pair_energy_tiled",
    "nonbonded_pair_forces_tiled",
]
