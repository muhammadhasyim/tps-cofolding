"""OBC2 generalized Born + ACE surface area (pure torch, autograd forces)."""

from __future__ import annotations

import torch

from tps_cofolding.physics.amber.bonded_energy import _KJ_PER_MOL_TO_EV, _ONE_4PI_EPS0
from tps_cofolding.physics.torchmd_amber.pair_tiles import (
    PairTileWorkspace,
    iter_all_pair_tiles,
    iter_pair_tiles,
    not_self_pair_mask,
    pair_distance_tile,
    upper_triangle_mask,
)
from tps_cofolding.physics.torchmd_amber.params import GBGlobalCache, GBParticleCache

_ANGSTROM_TO_NM = 0.1
_MIN_INTRINSIC_BORN_NM = 0.05


def _obc2_effective_born(
    born: torch.Tensor,
    or_nm: torch.Tensor,
    offset_nm: float,
) -> torch.Tensor:
    """Return OBC2 Born radii with a physical floor and zero-or_nm masking.

    The effective Born radius must not fall below the intrinsic offset radius
    ``or_nm + offset``.  Atoms with ``or_nm <= 0`` (unmapped GB parameters)
    contribute zero to self/SA GB terms.
    """
    intrinsic = or_nm + float(offset_nm)
    intrinsic_b = intrinsic.unsqueeze(0).expand_as(born)
    floor = torch.maximum(intrinsic_b, born.new_tensor(_MIN_INTRINSIC_BORN_NM))
    born_phys = torch.maximum(born, floor)
    valid = (or_nm > 0).to(dtype=born.dtype).unsqueeze(0)
    return born_phys * valid


def _gb_screening_factor(
    kappa_per_nm: float,
    screening_arg: torch.Tensor,
    eps_in: float,
    eps_out: float,
) -> torch.Tensor:
    """Dielectric screening factor for GB polar terms (OpenMM OBC2, kJ/mol scale).

    ``screening_arg`` is Born radius ``B`` (self) or effective distance ``f`` (pair).
    """
    if kappa_per_nm < 0.0:
        raise ValueError("kappa/ionic strength must be >= 0")
    if kappa_per_nm <= 0.0:
        return screening_arg.new_tensor(1.0 / eps_in - 1.0 / eps_out)
    return 1.0 / eps_in - torch.exp(-kappa_per_nm * screening_arg) / eps_out


def _descreening_contribution(
    r_nm: torch.Tensor,
    or1: torch.Tensor,
    sr2: torch.Tensor,
) -> torch.Tensor:
    """Single-pair descreening integral term (OpenMM OBC2 ``I`` kernel)."""
    U = r_nm + sr2
    D = (r_nm - sr2).abs()
    L = torch.maximum(or1, D)
    active = (r_nm + sr2 - or1) > 0
    inv_r = 1.0 / r_nm.clamp(min=1e-12)
    term = 0.5 * (
        1.0 / L
        - 1.0 / U
        + 0.25 * (r_nm - sr2 * sr2 * inv_r) * (1.0 / (U * U) - 1.0 / (L * L))
        + 0.5 * torch.log(L / U) * inv_r
    )
    return torch.where(active, term, torch.zeros_like(term))


def compute_born_radii_obc2(
    coords_nm: torch.Tensor,
    or_nm: torch.Tensor,
    sr_nm: torch.Tensor,
    offset_nm: float,
    *,
    tile_size: int = 256,
    workspace: PairTileWorkspace | None = None,
) -> torch.Tensor:
    """Born radii ``B`` (nm) for each atom, shape ``(..., N)``."""
    *batch_shape, n, _ = coords_nm.shape
    flat_b = int(torch.tensor(batch_shape).prod().item()) if batch_shape else 1
    coords = coords_nm.reshape(flat_b, n, 3)
    or_r = or_nm.reshape(flat_b, n)
    sr_r = sr_nm.reshape(flat_b, n)

    if workspace is None:
        workspace = PairTileWorkspace(coords_nm=coords, tile_size=tile_size)

    I = coords.new_zeros(flat_b, n)
    for i0, i1, j0, j1 in iter_all_pair_tiles(n, tile_size):
        diff, r, _r2 = workspace.distance_tile(i0, i1, j0, j1)
        or_i = or_r[:, i0:i1].unsqueeze(2)
        sr_j = sr_r[:, j0:j1].unsqueeze(1)
        contrib = _descreening_contribution(r, or_i, sr_j)
        mask = not_self_pair_mask(i0, i1, j0, j1, coords.device)
        I[:, i0:i1] = I[:, i0:i1] + (contrib * mask).sum(dim=2)
    psi = I * or_r
    radius = or_r + offset_nm
    tanh_term = torch.tanh(psi - 0.8 * psi * psi + 4.85 * psi * psi * psi)
    B = 1.0 / (1.0 / or_r - tanh_term / radius.clamp(min=1e-12))
    return B.reshape(*batch_shape, n)


def gb_obc2_pair_energy_tiled(
    coords_nm: torch.Tensor,
    born: torch.Tensor,
    q: torch.Tensor,
    globals_: GBGlobalCache,
    *,
    tile_size: int = 256,
    workspace: PairTileWorkspace | None = None,
) -> torch.Tensor:
    """GB pair polar scalar energy ``(B,)`` in kJ/mol (caller converts to eV)."""
    B, n, _ = coords_nm.shape
    device = coords_nm.device
    dtype = coords_nm.dtype
    kappa = globals_.kappa_per_nm
    eps_in = globals_.solute_dielectric
    eps_out = globals_.solvent_dielectric

    if workspace is None:
        workspace = PairTileWorkspace(coords_nm=coords_nm, tile_size=tile_size)

    pair_kj = coords_nm.new_zeros(B)
    for i0, i1, j0, j1 in iter_pair_tiles(n, tile_size):
        diff, r, r2 = workspace.distance_tile(i0, i1, j0, j1)
        del diff
        Bi = born[:, i0:i1].unsqueeze(2)
        Bj = born[:, j0:j1].unsqueeze(1)
        qi = q[i0:i1].unsqueeze(0).unsqueeze(2)
        qj = q[j0:j1].unsqueeze(0).unsqueeze(1)
        exp_term = torch.exp(-r2 / (4.0 * Bi * Bj).clamp(min=1e-12))
        f_gb = torch.sqrt(r2 + Bi * Bj * exp_term).clamp(min=1e-12)
        pair_screen = _gb_screening_factor(kappa, f_gb, eps_in, eps_out)
        pair = -_ONE_4PI_EPS0 * pair_screen * qi * qj / f_gb
        upper = upper_triangle_mask(i0, i1, j0, j1, device)
        pair_kj = pair_kj + (pair * upper).sum(dim=(-2, -1))
    return pair_kj


def gb_obc2_energy_torch(
    particles: GBParticleCache,
    globals_: GBGlobalCache,
    x_boltz: torch.Tensor,
    *,
    tile_size: int = 256,
    workspace: PairTileWorkspace | None = None,
) -> torch.Tensor:
    """Total GB polar + ACE SA scalar energy ``(B,)`` in eV."""
    if x_boltz.ndim != 3:
        raise ValueError(f"x_boltz must be (B, N, 3), got {tuple(x_boltz.shape)}")
    B, N, _ = x_boltz.shape
    n = particles.n_boltz
    dtype = x_boltz.dtype
    device = x_boltz.device

    q = particles.charge_e[:n].to(device=device, dtype=dtype)
    or_nm = particles.or_nm[:n].to(device=device, dtype=dtype)
    sr_nm = particles.sr_nm[:n].to(device=device, dtype=dtype)
    coords_nm = x_boltz[:, :n, :] * _ANGSTROM_TO_NM
    if workspace is None:
        workspace = PairTileWorkspace(coords_nm=coords_nm, tile_size=tile_size)

    born = compute_born_radii_obc2(
        coords_nm,
        or_nm.unsqueeze(0).expand(B, -1),
        sr_nm.unsqueeze(0).expand(B, -1),
        globals_.offset_nm,
        tile_size=tile_size,
        workspace=workspace,
    )

    offset = globals_.offset_nm
    radius = or_nm + offset
    kappa = globals_.kappa_per_nm
    eps_in = globals_.solute_dielectric
    eps_out = globals_.solvent_dielectric
    born_eff = _obc2_effective_born(born, or_nm, offset)
    gb_valid = (or_nm > 0).to(dtype=dtype)

    self_screen = _gb_screening_factor(kappa, born_eff, eps_in, eps_out)
    self_kj = (
        -0.5 * _ONE_4PI_EPS0 * self_screen * q * q / born_eff.clamp(min=_MIN_INTRINSIC_BORN_NM)
    )
    self_kj = self_kj * gb_valid
    sa_ratio = (radius / born_eff.clamp(min=_MIN_INTRINSIC_BORN_NM)).clamp(max=10.0)
    sa_kj = (
        globals_.ace_surface_tension
        * (radius + 0.14) ** 2
        * sa_ratio**6
        * gb_valid
    )
    energy_kj = self_kj.sum(dim=-1) + sa_kj.sum(dim=-1)
    pair_kj = gb_obc2_pair_energy_tiled(
        coords_nm, born_eff, q, globals_, tile_size=tile_size, workspace=workspace
    )
    return (energy_kj + pair_kj) * _KJ_PER_MOL_TO_EV


def gb_obc2_forces_torch(
    particles: GBParticleCache,
    globals_: GBGlobalCache,
    x_boltz: torch.Tensor,
    *,
    tile_size: int = 256,
) -> torch.Tensor:
    """GB forces ``(B, N, 3)`` eV/Å via autograd through Born radii."""
    need_grad = x_boltz.requires_grad
    x = x_boltz if need_grad else x_boltz.detach().requires_grad_(True)
    e = gb_obc2_energy_torch(particles, globals_, x, tile_size=tile_size)
    grad = torch.autograd.grad(
        e.sum(), x, create_graph=need_grad, retain_graph=False
    )[0]
    return -grad


__all__ = [
    "_descreening_contribution",
    "_gb_screening_factor",
    "_obc2_effective_born",
    "compute_born_radii_obc2",
    "gb_obc2_energy_torch",
    "gb_obc2_forces_torch",
    "gb_obc2_pair_energy_tiled",
]
