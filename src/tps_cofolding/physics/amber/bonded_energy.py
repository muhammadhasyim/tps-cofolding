"""Per-atom bonded energy decomposition (Tier 2) for the physics_repr adapter.

OpenMM's CUDA bridge returns per-atom *forces* per force group, but only a
*scalar* energy per group.  The physics_repr scalar hierarchy wants per-atom
*energies* per term.  For the bonded terms (bond/angle/torsion) the energy is a
sum of local interactions, so we can recompute it in torch from the cached
force-field parameters and split each interaction's energy equally among its
participating atoms (½ for a 2-body bond, ⅓ for a 3-body angle, ¼ for a 4-body
torsion).  Summing the per-atom energies recovers the OpenMM group energy
exactly, which the validation test checks.

Nonbonded and GB per-atom energies are *not* recoverable this cheaply (they are
all-pairs); those require the OpenMM CUDA ``atomEnergyBuffer`` fork and are left
masked until then.

All cached parameters are stored in Boltz atom ordering and eV / Å units so the
energies line up with the eV/Å forces the bridge already returns.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import torch

from tps_cofolding.physics.amber.openmm_geometry import (
    openmm_dihedral_theta,
    openmm_harmonic_angle,
)

# kJ/mol -> eV (matches the bridge force scaling).
_KJ_PER_MOL_TO_EV = 1.0 / 96.4853321233100184
_NM_TO_ANGSTROM = 10.0
_ANGSTROM_TO_NM = 0.1
# Coulomb constant 1/(4*pi*eps0) in kJ/mol*nm/e^2, computed from the SAME
# fundamental constants OpenMM uses (SimTKOpenMMRealType.h) so that the torch
# 1-4 exception energy matches OpenMM's NonbondedForce exception kernel exactly.
_ONE_4PI_EPS0 = 138.93545764438198


@dataclasses.dataclass
class BondedInteractionCache:
    """Bond/angle/torsion parameters in Boltz indices + eV/Å units (on device)."""

    # Bonds: (M_b,) index_i, index_j, r0 [Å], k [eV/Å^2].
    bond_i: torch.Tensor
    bond_j: torch.Tensor
    bond_r0: torch.Tensor
    bond_k: torch.Tensor
    # Angles: (M_a,) i, j (apex), k, theta0 [rad], k [eV/rad^2].
    ang_i: torch.Tensor
    ang_j: torch.Tensor
    ang_k: torch.Tensor
    ang_theta0: torch.Tensor
    ang_k_force: torch.Tensor
    # Torsions: (M_t,) i, j, k, l, periodicity, phase [rad], k [eV].
    tor_i: torch.Tensor
    tor_j: torch.Tensor
    tor_k: torch.Tensor
    tor_l: torch.Tensor
    tor_per: torch.Tensor
    tor_phase: torch.Tensor
    tor_k_force: torch.Tensor
    n_boltz: int

    @property
    def device(self) -> torch.device:
        return self.bond_r0.device


@dataclasses.dataclass
class NonbondedExceptionCache:
    """NonbondedForce 1-4/exception params in Boltz indices + eV/Å units.

    The OpenMM CUDA direct-space kernel (``computeNonbonded``) — and therefore the
    bridge ``atomEnergyBuffer`` for the ``nonbond`` group — excludes 1-2/1-3/1-4
    pairs.  The 1-4 (scaled) interactions are computed in a separate exceptions
    kernel (``CudaBondedUtilities``) which is *not* instrumented for per-atom
    energy.  This cache lets us recompute the 1-4 energy in torch (Tier-2 style)
    and add it to the ``nonbond`` per-atom bucket so the per-atom sum matches the
    OpenMM ``nonbond`` group scalar.  Full exclusions (chargeProd==0 and
    epsilon==0) contribute nothing and are dropped at build time.
    """

    exc_i: torch.Tensor
    exc_j: torch.Tensor
    exc_chargeprod: torch.Tensor  # e^2
    exc_sigma_nm: torch.Tensor  # nm
    exc_epsilon: torch.Tensor  # kJ/mol
    n_boltz: int

    @property
    def device(self) -> torch.device:
        return self.exc_chargeprod.device


def _omm_to_boltz_map(boltz_to_omm: np.ndarray, n_boltz: int) -> dict[int, int]:
    """Invert the Boltz->OMM map for the first ``n_boltz`` slots."""
    out: dict[int, int] = {}
    b2o = boltz_to_omm[:n_boltz]
    for boltz_idx, omm_idx in enumerate(b2o):
        if omm_idx >= 0:
            out[int(omm_idx)] = boltz_idx
    return out


def build_bonded_interaction_cache(
    system: object,
    boltz_to_omm: np.ndarray,
    n_boltz: int,
    device: torch.device,
) -> BondedInteractionCache:
    """Extract bonded params from an OpenMM ``System`` into Boltz-ordered tensors.

    Interactions touching an OMM atom with no Boltz counterpart are dropped (they
    cannot contribute to a Boltz-ordered per-atom energy).
    """
    import openmm.unit as unit  # noqa: PLC0415

    o2b = _omm_to_boltz_map(boltz_to_omm, n_boltz)

    def remap(*omm_idx: int) -> tuple[int, ...] | None:
        out = []
        for a in omm_idx:
            b = o2b.get(int(a))
            if b is None:
                return None
            out.append(b)
        return tuple(out)

    bonds: list[tuple[int, int, float, float]] = []
    angles: list[tuple[int, int, int, float, float]] = []
    torsions: list[tuple[int, int, int, int, int, float, float]] = []

    for force in system.getForces():  # type: ignore[attr-defined]
        cls = type(force).__name__
        if cls == "HarmonicBondForce":
            for bi in range(force.getNumBonds()):
                p1, p2, length, k = force.getBondParameters(bi)
                rm = remap(p1, p2)
                if rm is None:
                    continue
                r0 = float(length.value_in_unit(unit.nanometer)) * _NM_TO_ANGSTROM
                k_ev = (
                    float(k.value_in_unit(unit.kilojoule_per_mole / unit.nanometer**2))
                    * _KJ_PER_MOL_TO_EV
                    / (_NM_TO_ANGSTROM**2)
                )
                bonds.append((rm[0], rm[1], r0, k_ev))
        elif cls == "HarmonicAngleForce":
            for ai in range(force.getNumAngles()):
                p1, p2, p3, angle, k = force.getAngleParameters(ai)
                rm = remap(p1, p2, p3)
                if rm is None:
                    continue
                theta0 = float(angle.value_in_unit(unit.radian))
                k_ev = (
                    float(k.value_in_unit(unit.kilojoule_per_mole / unit.radian**2))
                    * _KJ_PER_MOL_TO_EV
                )
                angles.append((rm[0], rm[1], rm[2], theta0, k_ev))
        elif cls == "PeriodicTorsionForce":
            for ti in range(force.getNumTorsions()):
                p1, p2, p3, p4, per, phase, k = force.getTorsionParameters(ti)
                rm = remap(p1, p2, p3, p4)
                if rm is None:
                    continue
                phase_r = float(phase.value_in_unit(unit.radian))
                k_ev = float(k.value_in_unit(unit.kilojoule_per_mole)) * _KJ_PER_MOL_TO_EV
                torsions.append((rm[0], rm[1], rm[2], rm[3], int(per), phase_r, k_ev))

    def _long(col: int, rows: list, n: int) -> torch.Tensor:
        if not rows:
            return torch.zeros(0, dtype=torch.long, device=device)
        return torch.tensor([r[col] for r in rows], dtype=torch.long, device=device)

    def _float(col: int, rows: list) -> torch.Tensor:
        if not rows:
            return torch.zeros(0, dtype=torch.float32, device=device)
        return torch.tensor([r[col] for r in rows], dtype=torch.float32, device=device)

    return BondedInteractionCache(
        bond_i=_long(0, bonds, n_boltz),
        bond_j=_long(1, bonds, n_boltz),
        bond_r0=_float(2, bonds),
        bond_k=_float(3, bonds),
        ang_i=_long(0, angles, n_boltz),
        ang_j=_long(1, angles, n_boltz),
        ang_k=_long(2, angles, n_boltz),
        ang_theta0=_float(3, angles),
        ang_k_force=_float(4, angles),
        tor_i=_long(0, torsions, n_boltz),
        tor_j=_long(1, torsions, n_boltz),
        tor_k=_long(2, torsions, n_boltz),
        tor_l=_long(3, torsions, n_boltz),
        tor_per=_long(4, torsions, n_boltz),
        tor_phase=_float(5, torsions),
        tor_k_force=_float(6, torsions),
        n_boltz=int(n_boltz),
    )


def _scatter_per_atom(
    energy: torch.Tensor,
    atom_idx: tuple[torch.Tensor, ...],
    *,
    B: int,
    N: int,
    weight: float,
) -> torch.Tensor:
    """Accumulate ``weight * energy`` (B, M) onto each participating atom (B, N)."""
    out = energy.new_zeros(B, N)
    contrib = weight * energy  # (B, M)
    for idx in atom_idx:
        out.index_add_(1, idx, contrib)
    return out


def bonded_energy_torch(
    cache: BondedInteractionCache,
    x_boltz: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Per-atom bond/angle/torsion energies (eV) for a Boltz coordinate batch.

    Parameters
    ----------
    x_boltz : (B, N, 3)
        Coordinates in Å (Boltz ordering, padded to N).

    Returns
    -------
    dict[str, (B, N)]
        ``{"bond", "angle", "torsion"}`` per-atom energies.  Each interaction's
        energy is split equally among its atoms (½ / ⅓ / ¼), so the per-atom sum
        equals the OpenMM group energy.
    """
    B, N, _ = x_boltz.shape
    dtype = x_boltz.dtype
    out: dict[str, torch.Tensor] = {}

    # --- Bonds: E = 1/2 k (r - r0)^2 ---
    if cache.bond_i.numel() > 0:
        xi = x_boltz[:, cache.bond_i, :]
        xj = x_boltz[:, cache.bond_j, :]
        r = (xi - xj).norm(dim=-1)
        e_bond = 0.5 * cache.bond_k.to(dtype) * (r - cache.bond_r0.to(dtype)) ** 2
        out["bond"] = _scatter_per_atom(
            e_bond, (cache.bond_i, cache.bond_j), B=B, N=N, weight=0.5
        )
    else:
        out["bond"] = x_boltz.new_zeros(B, N)

    # --- Angles: E = 1/2 k (theta - theta0)^2 ---
    if cache.ang_i.numel() > 0:
        xi = x_boltz[:, cache.ang_i, :]
        xj = x_boltz[:, cache.ang_j, :]  # apex
        xk = x_boltz[:, cache.ang_k, :]
        theta = openmm_harmonic_angle(xi, xj, xk)
        e_ang = 0.5 * cache.ang_k_force.to(dtype) * (theta - cache.ang_theta0.to(dtype)) ** 2
        out["angle"] = _scatter_per_atom(
            e_ang, (cache.ang_i, cache.ang_j, cache.ang_k), B=B, N=N, weight=1.0 / 3.0
        )
    else:
        out["angle"] = x_boltz.new_zeros(B, N)

    # --- Torsions: E = k (1 + cos(n*phi - phase)) ---
    if cache.tor_i.numel() > 0:
        p0 = x_boltz[:, cache.tor_i, :]
        p1 = x_boltz[:, cache.tor_j, :]
        p2 = x_boltz[:, cache.tor_k, :]
        p3 = x_boltz[:, cache.tor_l, :]
        phi = openmm_dihedral_theta(p0, p1, p2, p3)
        per = cache.tor_per.to(dtype)
        e_tor = cache.tor_k_force.to(dtype) * (
            1.0 + torch.cos(per * phi - cache.tor_phase.to(dtype))
        )
        out["torsion"] = _scatter_per_atom(
            e_tor,
            (cache.tor_i, cache.tor_j, cache.tor_k, cache.tor_l),
            B=B,
            N=N,
            weight=0.25,
        )
    else:
        out["torsion"] = x_boltz.new_zeros(B, N)

    return out


def _bonded_term_scalar_energies(
    cache: BondedInteractionCache,
    x_boltz: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Total bond/angle/torsion energies per batch element ``(B,)`` in eV."""
    B = x_boltz.shape[0]
    dtype = x_boltz.dtype
    out: dict[str, torch.Tensor] = {}

    if cache.bond_i.numel() > 0:
        xi = x_boltz[:, cache.bond_i, :]
        xj = x_boltz[:, cache.bond_j, :]
        r = (xi - xj).norm(dim=-1)
        e_bond = 0.5 * cache.bond_k.to(dtype) * (r - cache.bond_r0.to(dtype)) ** 2
        out["bond"] = e_bond.sum(dim=-1)
    else:
        out["bond"] = x_boltz.new_zeros(B)

    if cache.ang_i.numel() > 0:
        xi = x_boltz[:, cache.ang_i, :]
        xj = x_boltz[:, cache.ang_j, :]
        xk = x_boltz[:, cache.ang_k, :]
        theta = openmm_harmonic_angle(xi, xj, xk)
        e_ang = 0.5 * cache.ang_k_force.to(dtype) * (
            theta - cache.ang_theta0.to(dtype)
        ) ** 2
        out["angle"] = e_ang.sum(dim=-1)
    else:
        out["angle"] = x_boltz.new_zeros(B)

    if cache.tor_i.numel() > 0:
        p0 = x_boltz[:, cache.tor_i, :]
        p1 = x_boltz[:, cache.tor_j, :]
        p2 = x_boltz[:, cache.tor_k, :]
        p3 = x_boltz[:, cache.tor_l, :]
        phi = openmm_dihedral_theta(p0, p1, p2, p3)
        per = cache.tor_per.to(dtype)
        e_tor = cache.tor_k_force.to(dtype) * (
            1.0 + torch.cos(per * phi - cache.tor_phase.to(dtype))
        )
        out["torsion"] = e_tor.sum(dim=-1)
    else:
        out["torsion"] = x_boltz.new_zeros(B)

    return out


def bonded_forces_torch(
    cache: BondedInteractionCache,
    x_boltz: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Per-term bonded forces ``(B, N, 3)`` in eV/Å via ``F = -∇E``.

    Each term's force group matches OpenMM's bond/angle/torsion decomposition.
    Padded slots remain zero when coordinates are zero there.
    """
    need_grad = x_boltz.requires_grad
    x = x_boltz if need_grad else x_boltz.detach().requires_grad_(True)
    scalars = _bonded_term_scalar_energies(cache, x)
    n_terms = {
        "bond": cache.bond_i.numel(),
        "angle": cache.ang_i.numel(),
        "torsion": cache.tor_i.numel(),
    }
    forces: dict[str, torch.Tensor] = {}
    for name in ("bond", "angle", "torsion"):
        if n_terms[name] == 0:
            forces[name] = x.new_zeros(x.shape)
            continue
        e = scalars[name]
        grad = torch.autograd.grad(
            e.sum(), x, create_graph=need_grad, retain_graph=True
        )[0]
        forces[name] = -grad
    return forces


def build_nonbonded_exception_cache(
    system: object,
    boltz_to_omm: np.ndarray,
    n_boltz: int,
    device: torch.device,
) -> NonbondedExceptionCache:
    """Extract NonbondedForce 1-4/exception params into Boltz-ordered tensors.

    Exceptions touching an OMM atom with no Boltz counterpart are dropped, as are
    pure exclusions (chargeProd==0 and epsilon==0) which carry no energy.
    """
    import openmm.unit as unit  # noqa: PLC0415

    o2b = _omm_to_boltz_map(boltz_to_omm, n_boltz)

    rows: list[tuple[int, int, float, float, float]] = []
    for force in system.getForces():  # type: ignore[attr-defined]
        if type(force).__name__ != "NonbondedForce":
            continue
        for ei in range(force.getNumExceptions()):
            p1, p2, chargeprod, sigma, epsilon = force.getExceptionParameters(ei)
            b1 = o2b.get(int(p1))
            b2 = o2b.get(int(p2))
            if b1 is None or b2 is None:
                continue
            cp = float(chargeprod.value_in_unit(unit.elementary_charge**2))
            sig = float(sigma.value_in_unit(unit.nanometer))
            eps = float(epsilon.value_in_unit(unit.kilojoule_per_mole))
            if cp == 0.0 and eps == 0.0:
                continue  # pure exclusion: no energy
            rows.append((b1, b2, cp, sig, eps))

    def _long(col: int) -> torch.Tensor:
        if not rows:
            return torch.zeros(0, dtype=torch.long, device=device)
        return torch.tensor([r[col] for r in rows], dtype=torch.long, device=device)

    def _float(col: int) -> torch.Tensor:
        if not rows:
            return torch.zeros(0, dtype=torch.float32, device=device)
        return torch.tensor([r[col] for r in rows], dtype=torch.float32, device=device)

    return NonbondedExceptionCache(
        exc_i=_long(0),
        exc_j=_long(1),
        exc_chargeprod=_float(2),
        exc_sigma_nm=_float(3),
        exc_epsilon=_float(4),
        n_boltz=int(n_boltz),
    )


def nonbonded_exception_energy_torch(
    cache: NonbondedExceptionCache,
    x_boltz: torch.Tensor,
) -> torch.Tensor:
    """Per-atom 1-4/exception nonbonded energy (eV) for a Boltz coordinate batch.

    Parameters
    ----------
    x_boltz : (B, N, 3)
        Coordinates in Å (Boltz ordering, padded to N).

    Returns
    -------
    (B, N) per-atom energy in eV.  Each exception's Coulomb + LJ energy is split
    equally between its two atoms, so the per-atom sum equals the OpenMM
    NonbondedForce exception (1-4) contribution to the ``nonbond`` group energy.
    """
    B, N, _ = x_boltz.shape
    dtype = x_boltz.dtype
    if cache.exc_i.numel() == 0:
        return x_boltz.new_zeros(B, N)

    xi = x_boltz[:, cache.exc_i, :]
    xj = x_boltz[:, cache.exc_j, :]
    r_nm = (xi - xj).norm(dim=-1) * _ANGSTROM_TO_NM  # (B, M)
    inv_r = 1.0 / r_nm.clamp(min=1e-12)
    coul = _ONE_4PI_EPS0 * cache.exc_chargeprod.to(dtype) * inv_r
    sr6 = (cache.exc_sigma_nm.to(dtype) * inv_r) ** 6
    lj = 4.0 * cache.exc_epsilon.to(dtype) * (sr6 * sr6 - sr6)
    e_ev = (coul + lj) * _KJ_PER_MOL_TO_EV  # (B, M)
    return _scatter_per_atom(
        e_ev, (cache.exc_i, cache.exc_j), B=B, N=N, weight=0.5
    )


__all__ = [
    "BondedInteractionCache",
    "NonbondedExceptionCache",
    "bonded_energy_torch",
    "bonded_forces_torch",
    "build_bonded_interaction_cache",
    "build_nonbonded_exception_cache",
    "nonbonded_exception_energy_torch",
]
