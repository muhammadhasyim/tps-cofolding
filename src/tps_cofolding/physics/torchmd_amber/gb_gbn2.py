"""GBNeck2 generalized Born + ACE surface area (pure torch, autograd forces)."""

from __future__ import annotations

import torch

from tps_cofolding.physics.amber.bonded_energy import _KJ_PER_MOL_TO_EV, _ONE_4PI_EPS0
from tps_cofolding.physics.torchmd_amber.gb_gbn2_params import (
    GBNeck2GlobalCache,
    GBNeck2ParticleCache,
)
from tps_cofolding.physics.torchmd_amber.gb_obc2 import (
    _descreening_contribution,
    _gb_screening_factor,
)
from tps_cofolding.physics.torchmd_amber.pair_tiles import (
    PairTileWorkspace,
    iter_all_pair_tiles,
    iter_pair_tiles,
    not_self_pair_mask,
    upper_triangle_mask,
)

_ANGSTROM_TO_NM = 0.1


def _neck_correction(
    r_nm: torch.Tensor,
    radius1: torch.Tensor,
    radius2: torch.Tensor,
    radindex1: torch.Tensor,
    radindex2: torch.Tensor,
    m0_table: torch.Tensor,
    d0_table: torch.Tensor,
    neck_cut_nm: float,
) -> torch.Tensor:
    """GBNeck2 neck integral contribution for one tile block."""
    ri = radindex1.long().clamp(0, m0_table.shape[0] - 1)
    rj = radindex2.long().clamp(0, m0_table.shape[1] - 1)
    m0 = m0_table[ri, rj]
    d0 = d0_table[ri, rj]
    active = (radius1 + radius2 + neck_cut_nm - r_nm) > 0
    delta = r_nm - d0
    denom = 1.0 + 100.0 * delta * delta + 0.3e6 * delta**6
    term = m0 / denom.clamp(min=1e-12)
    return torch.where(active, term, torch.zeros_like(term))


def compute_born_radii_gbn2(
    coords_nm: torch.Tensor,
    or_nm: torch.Tensor,
    sr_nm: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    gamma: torch.Tensor,
    radindex: torch.Tensor,
    globals_: GBNeck2GlobalCache,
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
    alpha_r = alpha.reshape(flat_b, n)
    beta_r = beta.reshape(flat_b, n)
    gamma_r = gamma.reshape(flat_b, n)
    rad_r = radindex.reshape(flat_b, n)

    offset = globals_.offset_nm
    neck_scale = globals_.neck_scale
    neck_cut = globals_.neck_cut_nm
    m0_table = globals_.m0_table.to(device=coords.device, dtype=coords.dtype)
    d0_table = globals_.d0_table.to(device=coords.device, dtype=coords.dtype)

    if workspace is None:
        workspace = PairTileWorkspace(coords_nm=coords, tile_size=tile_size)

    I = coords.new_zeros(flat_b, n)
    for i0, i1, j0, j1 in iter_all_pair_tiles(n, tile_size):
        diff, r, _r2 = workspace.distance_tile(i0, i1, j0, j1)
        or_i = or_r[:, i0:i1].unsqueeze(2)
        sr_j = sr_r[:, j0:j1].unsqueeze(1)
        vdw = _descreening_contribution(r, or_i, sr_j)
        radius_i = or_i + offset
        radius_j = or_r[:, j0:j1].unsqueeze(1) + offset
        ri = rad_r[:, i0:i1].unsqueeze(2).expand(-1, i1 - i0, j1 - j0)
        rj = rad_r[:, j0:j1].unsqueeze(1).expand(-1, i1 - i0, j1 - j0)
        neck = _neck_correction(
            r, radius_i, radius_j, ri, rj, m0_table, d0_table, neck_cut
        )
        contrib = vdw + neck_scale * neck
        mask = not_self_pair_mask(i0, i1, j0, j1, coords.device)
        I[:, i0:i1] = I[:, i0:i1] + (contrib * mask).sum(dim=2)

    psi = I * or_r
    radius = or_r + offset
    poly = alpha_r * psi - beta_r * psi * psi + gamma_r * psi * psi * psi
    tanh_term = torch.tanh(poly)
    B = 1.0 / (1.0 / or_r - tanh_term / radius.clamp(min=1e-12))
    return B.reshape(*batch_shape, n)


def gb_gbn2_pair_energy_tiled(
    coords_nm: torch.Tensor,
    born: torch.Tensor,
    q_eff: torch.Tensor,
    globals_: GBNeck2GlobalCache,
    *,
    tile_size: int = 256,
    workspace: PairTileWorkspace | None = None,
) -> torch.Tensor:
    """GBNeck2 pair polar scalar energy ``(B,)`` in kJ/mol."""
    batch_size, n, _ = coords_nm.shape
    device = coords_nm.device
    kappa = globals_.kappa_per_nm
    eps_in = globals_.solute_dielectric
    eps_out = globals_.solvent_dielectric

    if workspace is None:
        workspace = PairTileWorkspace(coords_nm=coords_nm, tile_size=tile_size)

    pair_kj = coords_nm.new_zeros(batch_size)
    for i0, i1, j0, j1 in iter_pair_tiles(n, tile_size):
        diff, r, r2 = workspace.distance_tile(i0, i1, j0, j1)
        del diff, r
        Bi = born[:, i0:i1].unsqueeze(2)
        Bj = born[:, j0:j1].unsqueeze(1)
        qi = q_eff[i0:i1].unsqueeze(0).unsqueeze(2)
        qj = q_eff[j0:j1].unsqueeze(0).unsqueeze(1)
        exp_term = torch.exp(-r2 / (4.0 * Bi * Bj).clamp(min=1e-12))
        f_gb = torch.sqrt(r2 + Bi * Bj * exp_term).clamp(min=1e-12)
        pair_screen = _gb_screening_factor(kappa, f_gb, eps_in, eps_out)
        pair = -_ONE_4PI_EPS0 * pair_screen * qi * qj / f_gb
        upper = upper_triangle_mask(i0, i1, j0, j1, device)
        pair_kj = pair_kj + (pair * upper).sum(dim=(-2, -1))
    return pair_kj


def gb_gbn2_energy_torch(
    particles: GBNeck2ParticleCache,
    globals_: GBNeck2GlobalCache,
    x_boltz: torch.Tensor,
    *,
    tile_size: int = 256,
    workspace: PairTileWorkspace | None = None,
) -> torch.Tensor:
    """Total GB polar + ACE SA scalar energy ``(B,)`` in eV."""
    if x_boltz.ndim != 3:
        raise ValueError(f"x_boltz must be (B, N, 3), got {tuple(x_boltz.shape)}")
    batch_size, n_padded, _ = x_boltz.shape
    n = particles.n_boltz
    dtype = x_boltz.dtype
    device = x_boltz.device

    q = particles.charge_e[:n].to(device=device, dtype=dtype)
    scale = particles.charge_scale[:n].to(device=device, dtype=dtype)
    q_eff = q * scale
    or_nm = particles.or_nm[:n].to(device=device, dtype=dtype)
    sr_nm = particles.sr_nm[:n].to(device=device, dtype=dtype)
    alpha = particles.alpha[:n].to(device=device, dtype=dtype)
    beta = particles.beta[:n].to(device=device, dtype=dtype)
    gamma = particles.gamma[:n].to(device=device, dtype=dtype)
    radindex = particles.radindex[:n].to(device=device)
    coords_nm = x_boltz[:, :n, :] * _ANGSTROM_TO_NM
    if workspace is None:
        workspace = PairTileWorkspace(coords_nm=coords_nm, tile_size=tile_size)

    born = compute_born_radii_gbn2(
        coords_nm,
        or_nm.unsqueeze(0).expand(batch_size, -1),
        sr_nm.unsqueeze(0).expand(batch_size, -1),
        alpha.unsqueeze(0).expand(batch_size, -1),
        beta.unsqueeze(0).expand(batch_size, -1),
        gamma.unsqueeze(0).expand(batch_size, -1),
        radindex.unsqueeze(0).expand(batch_size, -1),
        globals_,
        tile_size=tile_size,
        workspace=workspace,
    )

    offset = globals_.offset_nm
    radius = or_nm + offset
    kappa = globals_.kappa_per_nm
    eps_in = globals_.solute_dielectric
    eps_out = globals_.solvent_dielectric
    born_safe = born.clamp(min=1e-12)

    self_screen = _gb_screening_factor(kappa, born_safe, eps_in, eps_out)
    self_kj = -0.5 * _ONE_4PI_EPS0 * self_screen * q_eff * q_eff / born_safe
    sa_kj = (
        globals_.sa_factor
        * (radius + globals_.probe_radius_nm) ** 2
        * (radius / born_safe) ** 6
    )
    energy_kj = self_kj.sum(dim=-1) + sa_kj.sum(dim=-1)
    pair_kj = gb_gbn2_pair_energy_tiled(
        coords_nm, born, q_eff, globals_, tile_size=tile_size, workspace=workspace
    )
    return (energy_kj + pair_kj) * _KJ_PER_MOL_TO_EV


def gb_gbn2_forces_torch(
    particles: GBNeck2ParticleCache,
    globals_: GBNeck2GlobalCache,
    x_boltz: torch.Tensor,
    *,
    tile_size: int = 256,
) -> torch.Tensor:
    """GB forces ``(B, N, 3)`` eV/Å via autograd through Born radii."""
    need_grad = x_boltz.requires_grad
    x = x_boltz if need_grad else x_boltz.detach().requires_grad_(True)
    e = gb_gbn2_energy_torch(particles, globals_, x, tile_size=tile_size)
    grad = torch.autograd.grad(
        e.sum(), x, create_graph=need_grad, retain_graph=False
    )[0]
    return -grad


__all__ = [
    "compute_born_radii_gbn2",
    "gb_gbn2_energy_torch",
    "gb_gbn2_forces_torch",
    "gb_gbn2_pair_energy_tiled",
]
