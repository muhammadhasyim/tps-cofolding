"""Replicated super-system builder for batched OpenMM CUDA bridge evaluation.

Mechanism A (spatial separation): ``B`` copies of the same topology are placed
in one OpenMM ``Context`` with large per-replica translations along +X so
``NoCutoff`` nonbonded and GB Born-radii cross-talk vanish.  Bonded terms are
handled by the Tier-2 torch path (P1.1); this module is used for ``nonbond``
and ``gb`` bridge groups only.
"""

from __future__ import annotations

import dataclasses
import logging
from typing import Any

import torch

from tps_cofolding.physics.amber.amber_config import AmberGBConfig
from tps_cofolding.physics.amber.amber_system import (
    AmberGBSystemBundle,
    _amber_forcefield_paths,
    _assign_force_groups,
    _cyx_residue_templates_for_topology,
    _extract_nonbonded_params,
    _openmm_platform_properties,
    _register_ligand_templates,
)
from tps_cofolding.physics.openmm.cuda_bridge_runtime import (
    load_openmm_plugins_from_env,
    prepare_openmm_cuda_bridge_context,
)

logger = logging.getLogger(__name__)

# Default replica separation (Å) for GB cross-talk suppression.  Nonbonded
# cross-replica coupling is eliminated via CustomNonbondedForce interaction
# groups; a modest offset keeps GB Born radii from mixing without hurting FP
# stability at large absolute coordinates (see Phase 0 harness).
DEFAULT_SPATIAL_OFFSET_ANGSTROM: float = 200.0

# OpenMM Coulomb constant kJ·nm/(mol·e^2), matching Amber/OpenMM conventions.
_ONE_4PI_EPS0_KJ_NM_E2: float = 138.935456453645


def _replace_nonbonded_with_replica_groups(
    system: Any,
    _topology: Any,
    *,
    n_atoms_per_replica: int,
    batch_size: int,
    nonbond_group: int,
) -> None:
    """Swap ``NonbondedForce`` for replica-isolated ``CustomNonbondedForce``.

    Each replica block ``[b*N, (b+1)*N)`` interacts only with itself via
    ``addInteractionGroup(block, block)``, eliminating cross-replica Coulomb/LJ
    while preserving Amber per-particle parameters and 1-4 exceptions.
    """
    import openmm as mm  # noqa: PLC0415

    nb_idx: int | None = None
    nb = None
    for idx, force in enumerate(system.getForces()):
        if type(force).__name__ == "NonbondedForce":
            nb_idx = idx
            nb = force
            break
    if nb is None or nb_idx is None:
        return

    custom = mm.CustomNonbondedForce(
        "4*epsilon*(sigma/r)^12 - 4*epsilon*(sigma/r)^6 + "
        "ONE_4PI_EPS0*chargeprod/r; "
        "epsilon=sqrt(epsilon1*epsilon2); "
        "sigma=0.5*(sigma1+sigma2); "
        "chargeprod=charge1*charge2"
    )
    custom.addGlobalParameter("ONE_4PI_EPS0", _ONE_4PI_EPS0_KJ_NM_E2)
    custom.addPerParticleParameter("charge")
    custom.addPerParticleParameter("sigma")
    custom.addPerParticleParameter("epsilon")
    custom.setNonbondedMethod(mm.CustomNonbondedForce.NoCutoff)
    custom.setForceGroup(int(nonbond_group))

    for i in range(nb.getNumParticles()):
        q, sigma, eps = nb.getParticleParameters(i)
        custom.addParticle([q, sigma, eps])

    # Replicate scaled 1-4 / exception interactions via CustomBondForce (same group).
    exception_rows: list[tuple[int, int, float, float, float]] = []
    import openmm.unit as unit  # noqa: PLC0415

    for ei in range(nb.getNumExceptions()):
        p1, p2, cp, sigma, eps = nb.getExceptionParameters(ei)
        custom.addExclusion(int(p1), int(p2))
        cp_v = float(cp.value_in_unit(unit.elementary_charge**2))
        sig_v = float(sigma.value_in_unit(unit.nanometer))
        eps_v = float(eps.value_in_unit(unit.kilojoule_per_mole))
        if cp_v == 0.0 and eps_v == 0.0:
            continue
        exception_rows.append((int(p1), int(p2), cp_v, sig_v, eps_v))

    exc_force: Any | None = None
    if exception_rows:
        exc_force = mm.CustomBondForce(
            "ONE_4PI_EPS0*chargeprod/r + "
            "4*epsilon*(sigma/r)^12 - 4*epsilon*(sigma/r)^6"
        )
        exc_force.addGlobalParameter("ONE_4PI_EPS0", _ONE_4PI_EPS0_KJ_NM_E2)
        exc_force.addPerBondParameter("chargeprod")
        exc_force.addPerBondParameter("sigma")
        exc_force.addPerBondParameter("epsilon")
        exc_force.setForceGroup(int(nonbond_group))
        for p1, p2, cp_v, sig_v, eps_v in exception_rows:
            exc_force.addBond(p1, p2, [cp_v, sig_v, eps_v])

    for rep in range(batch_size):
        start = rep * n_atoms_per_replica
        block = set(range(start, start + n_atoms_per_replica))
        custom.addInteractionGroup(block, block)

    system.removeForce(nb_idx)
    system.addForce(custom)
    if exc_force is not None:
        system.addForce(exc_force)


@dataclasses.dataclass(frozen=True)
class ReplicatedAmberSystem:
    """One OpenMM Context holding ``batch_size`` spatially separated replicas."""

    bundle: AmberGBSystemBundle
    n_atoms_per_replica: int
    batch_size: int
    spatial_offset_angstrom: float


def pack_batch_to_super_system(
    positions: torch.Tensor,
    *,
    spatial_offset_angstrom: float,
) -> torch.Tensor:
    """Pack ``(B, N, 3)`` replica-local coords into ``(B*N, 3)`` super-system layout.

    Replica ``b`` is translated by ``b * spatial_offset_angstrom`` along X (Å).
    """
    if positions.ndim != 3 or positions.shape[-1] != 3:
        raise ValueError(f"positions must have shape (B, N, 3), got {tuple(positions.shape)}")
    batch_size = int(positions.shape[0])
    if batch_size == 0:
        raise ValueError("batch_size must be positive")
    dtype = positions.dtype
    device = positions.device
    pos = positions.to(dtype=torch.float64)
    offsets = (
        torch.arange(batch_size, device=device, dtype=torch.float64).view(-1, 1, 1)
        * float(spatial_offset_angstrom)
    )
    x = pos[..., 0:1] + offsets
    super_pos = torch.cat([x, pos[..., 1:3]], dim=-1).reshape(-1, 3)
    return super_pos.to(dtype)


def unpack_super_system_to_batch(
    super_tensor: torch.Tensor,
    *,
    batch_size: int,
    n_per_replica: int,
) -> torch.Tensor:
    """Reshape ``(B*N, ...)`` super-system output to ``(B, N, ...)``."""
    if super_tensor.ndim == 2:
        expected = batch_size * n_per_replica
        if super_tensor.shape[0] != expected:
            raise ValueError(
                f"super_tensor rows {super_tensor.shape[0]} != B*N={expected}"
            )
        return super_tensor.reshape(batch_size, n_per_replica, -1)
    if super_tensor.ndim == 1:
        expected = batch_size * n_per_replica
        if super_tensor.shape[0] != expected:
            raise ValueError(
                f"super_tensor length {super_tensor.shape[0]} != B*N={expected}"
            )
        return super_tensor.reshape(batch_size, n_per_replica)
    raise ValueError(f"super_tensor must be 1D or 2D, got ndim={super_tensor.ndim}")


def build_replicated_amber_system(
    base: AmberGBSystemBundle,
    config: AmberGBConfig,
    batch_size: int,
    *,
    spatial_offset_angstrom: float = DEFAULT_SPATIAL_OFFSET_ANGSTROM,
) -> ReplicatedAmberSystem:
    """Build a super-system Context with ``batch_size`` spatially offset replicas."""
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    import openmm as mm  # noqa: PLC0415
    import openmm.app as app  # noqa: PLC0415
    import openmm.unit as unit  # noqa: PLC0415

    load_openmm_plugins_from_env(mm)
    prepare_openmm_cuda_bridge_context(
        enabled=config.use_cuda_bridge,
        platform=config.platform,
    )

    base_topo = base.topology
    base_pos = base.context.getState(getPositions=True).getPositions()
    n_per = int(base.context.getSystem().getNumParticles())

    modeller = app.Modeller(base_topo, base_pos)
    offset_nm = float(spatial_offset_angstrom) / 10.0

    for rep in range(1, batch_size):
        shift = mm.Vec3(rep * offset_nm, 0.0, 0.0) * unit.nanometers
        shifted = [p + shift for p in base_pos]
        modeller.add(base_topo, shifted)

    ff = app.ForceField(*_amber_forcefield_paths(config))
    _register_ligand_templates(
        ff,
        base.ligand_smiles,
        config.ligand_ff,
        ligand_ff_cache=config.ligand_ff_cache,
    )

    constraints = app.HBonds if config.constraints_h_bonds else None
    residue_templates = _cyx_residue_templates_for_topology(modeller.topology, ff)
    system = ff.createSystem(
        modeller.topology,
        nonbondedMethod=app.NoCutoff,
        constraints=constraints,
        rigidWater=True,
        ignoreExternalBonds=True,
        soluteDielectric=float(config.interior_dielectric),
        solventDielectric=float(config.solvent_dielectric),
        residueTemplates=residue_templates,
    )
    force_group_map = _assign_force_groups(system)
    nonbond_group = int((force_group_map or {}).get("nonbond", 3))
    _replace_nonbonded_with_replica_groups(
        system,
        modeller.topology,
        n_atoms_per_replica=n_per,
        batch_size=batch_size,
        nonbond_group=nonbond_group,
    )
    atom_charges, atom_sigmas, atom_epsilons = _extract_nonbonded_params(system)

    integrator = mm.VerletIntegrator(1.0 * unit.femtoseconds)
    props = _openmm_platform_properties(config.platform, config.cuda_device_index)
    platform = mm.Platform.getPlatformByName(config.platform)
    context = (
        mm.Context(system, integrator, platform, props)
        if props
        else mm.Context(system, integrator, platform)
    )
    context.setPositions(modeller.positions)

    import numpy as np  # noqa: PLC0415

    positions_nm = np.asarray(
        modeller.positions.value_in_unit(unit.nanometers),
        dtype=np.float32,
    )
    all_z = np.tile(base.all_z, batch_size)
    heavy_mask = np.tile(base.heavy_mask, batch_size)

    bundle = AmberGBSystemBundle(
        context=context,
        topology=modeller.topology,
        positions_nm=positions_nm,
        heavy_mask=heavy_mask,
        all_z=all_z,
        heavy_z=all_z[heavy_mask],
        topo=base.topo,
        n_struct=base.n_struct,
        ligand_smiles=base.ligand_smiles,
        force_group_map=force_group_map,
        atom_charges=atom_charges,
        atom_sigmas=atom_sigmas,
        atom_epsilons=atom_epsilons,
    )
    logger.info(
        "Replicated Amber super-system: batch_size=%d n_per_replica=%d "
        "n_total=%d offset=%.1e Å",
        batch_size,
        n_per,
        n_per * batch_size,
        spatial_offset_angstrom,
    )
    return ReplicatedAmberSystem(
        bundle=bundle,
        n_atoms_per_replica=n_per,
        batch_size=batch_size,
        spatial_offset_angstrom=float(spatial_offset_angstrom),
    )


def evaluate_super_system_serial(
    bridge: Any,
    omm_coords_batch: torch.Tensor,
    *,
    n_atoms_per_replica: int,
    spatial_offset_angstrom: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate a batch via one super-system upload (Python pack/unpack path).

    Used by the Phase 0 harness before the dedicated C++ API is available, and
    as a fallback when ``evaluate_super_batch_with_atom_energy`` is missing.
    """
    batch_size = int(omm_coords_batch.shape[0])
    super_pos = pack_batch_to_super_system(
        omm_coords_batch,
        spatial_offset_angstrom=spatial_offset_angstrom,
    )
    eval_super = getattr(bridge, "evaluate_super_batch_with_atom_energy", None)
    if callable(eval_super):
        return eval_super(
            omm_coords_batch.contiguous(),
            int(n_atoms_per_replica),
            float(spatial_offset_angstrom),
        )
    eval_ae = getattr(bridge, "evaluate_with_atom_energy", None)
    if not callable(eval_ae):
        raise RuntimeError("bridge lacks evaluate_with_atom_energy")
    forces_super, energy_super = eval_ae(super_pos.contiguous())
    forces = unpack_super_system_to_batch(
        forces_super, batch_size=batch_size, n_per_replica=n_atoms_per_replica
    )
    energies = unpack_super_system_to_batch(
        energy_super, batch_size=batch_size, n_per_replica=n_atoms_per_replica
    )
    return forces, energies


__all__ = [
    "DEFAULT_SPATIAL_OFFSET_ANGSTROM",
    "ReplicatedAmberSystem",
    "build_replicated_amber_system",
    "evaluate_super_system_serial",
    "pack_batch_to_super_system",
    "unpack_super_system_to_batch",
]
