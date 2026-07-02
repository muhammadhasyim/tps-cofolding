"""One-time OpenMM → torch parameter bake for GB99dms (a99SB-disp + GBNeck2)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from tps_cofolding.physics.amber.bonded_energy import (
    build_bonded_interaction_cache,
    build_nonbonded_exception_cache,
)
from tps_cofolding.physics.gb99dms.gb99dms_config import GB99dmsGBConfig
from tps_cofolding.physics.torchmd_amber.gb_gbn2_params import (
    GBNeck2GlobalCache,
    GBNeck2ParticleCache,
)
from tps_cofolding.physics.torchmd_amber.gb99dms_params import TorchGB99dmsParams
from tps_cofolding.physics.torchmd_amber.param_baker import (
    _as_float,
    _omm_to_boltz_map,
    _parse_gb_scalar_from_expr,
    build_boltz_to_omm_from_topology,
    build_nonbonded_exclusion_cache,
    _extract_nonbonded_particles,
)

_DEFAULT_OFFSET_NM = 0.0195141
_DEFAULT_NECK_SCALE = 0.826836
_DEFAULT_NECK_CUT_NM = 0.68
_DEFAULT_SA_FACTOR = 28.3919551
_DEFAULT_PROBE_RADIUS_NM = 0.14


def _parse_sa_from_energy_expr(expr: str) -> tuple[float, float]:
    """Parse ``coeff*(radius+probe)^2*(radius/B)^6`` from a CustomGBForce SA term."""
    match = re.match(
        r"([\d.eE+-]+)\*\(radius\+([\d.eE+-]+)\)\^2\*",
        expr.strip(),
    )
    if match:
        return float(match.group(1)), float(match.group(2))
    return _DEFAULT_SA_FACTOR, _DEFAULT_PROBE_RADIUS_NM


def _gb_computed_expression(gb: Any, index: int) -> str:
    """Return the expression string for CustomGBForce computed value ``index``."""
    params = gb.getComputedValueParameters(index)
    if len(params) >= 2 and isinstance(params[1], str):
        return params[1]
    return str(params[0])


def _parse_scalar_from_expr(expr: str, name: str, default: float) -> float:
    """Parse ``name=value`` from a CustomGBForce computed-value string."""
    return _parse_gb_scalar_from_expr(expr, name, default)


def _load_gbn2_lookup_tables() -> tuple[torch.Tensor, torch.Tensor]:
    """Load GBNeck2 m0/d0 tables from OpenMM (bake-time only)."""
    from openmm.app.internal.customgbforces import d0, m0  # noqa: PLC0415

    m0_arr = np.asarray(m0, dtype=np.float64).reshape(21, 21)
    d0_arr = np.asarray(d0, dtype=np.float64).reshape(21, 21)
    return (
        torch.tensor(m0_arr, dtype=torch.float64),
        torch.tensor(d0_arr, dtype=torch.float64),
    )


def _extract_gbn2_lookup_from_force(gb: Any, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Read tabulated m0/d0 from CustomGBForce when available.

    OpenMM GBNeck2 builds a per-system ``n_unique x n_unique`` table (not the
    full 21x21 reference grid). Tabulated functions are added as ``getd0``
    (index 0) then ``getm0`` (index 1). ``Discrete2DFunction`` stores values
    column-major (``flat[x + y*nx]``), so a row-major ``reshape`` transposes the
    grid; we undo that so ``table[radindex1, radindex2]`` matches
    ``getm0(radindex1, radindex2)``.
    """
    try:
        if gb.getNumTabulatedFunctions() >= 2:
            d0_nx, d0_ny, d0_vals = gb.getTabulatedFunction(0).getFunctionParameters()
            m0_nx, m0_ny, m0_vals = gb.getTabulatedFunction(1).getFunctionParameters()
            m0_arr = np.asarray(m0_vals, dtype=np.float64).reshape(m0_ny, m0_nx).T
            d0_arr = np.asarray(d0_vals, dtype=np.float64).reshape(d0_ny, d0_nx).T
            return (
                torch.tensor(np.ascontiguousarray(m0_arr), dtype=torch.float64, device=device),
                torch.tensor(np.ascontiguousarray(d0_arr), dtype=torch.float64, device=device),
            )
    except Exception:
        pass
    return _load_gbn2_lookup_tables()


def _extract_gb99dms_particles_and_globals(
    system: Any,
    boltz_to_omm: np.ndarray,
    n_boltz: int,
    device: torch.device,
    *,
    nonbonded_charges: np.ndarray | None = None,
) -> tuple[GBNeck2ParticleCache, GBNeck2GlobalCache]:
    """Extract GBNeck2 CustomGBForce per-particle and global parameters."""
    import openmm.unit as unit  # noqa: PLC0415

    o2b = _omm_to_boltz_map(boltz_to_omm, n_boltz)
    gb = None
    for force in system.getForces():
        if type(force).__name__ in ("CustomGBForce", "GBSAOBC2Force"):
            gb = force
            break
    if gb is None:
        raise ValueError("System has no CustomGBForce for GB99dms")

    charge = np.zeros(n_boltz, dtype=np.float64)
    or_rad = np.zeros(n_boltz, dtype=np.float64)
    sr_rad = np.zeros(n_boltz, dtype=np.float64)
    alpha = np.zeros(n_boltz, dtype=np.float64)
    beta = np.zeros(n_boltz, dtype=np.float64)
    gamma = np.zeros(n_boltz, dtype=np.float64)
    radindex = np.zeros(n_boltz, dtype=np.int64)
    charge_scale = np.ones(n_boltz, dtype=np.float64)

    n_params = gb.getNumPerParticleParameters()
    for omm_idx in range(gb.getNumParticles()):
        boltz_idx = o2b.get(omm_idx)
        if boltz_idx is None:
            continue
        params = gb.getParticleParameters(omm_idx)
        charge[boltz_idx] = _as_float(params[0], unit.elementary_charge)
        or_rad[boltz_idx] = _as_float(params[1], unit.nanometer)
        sr_rad[boltz_idx] = _as_float(params[2], unit.nanometer)
        if n_params >= 7:
            alpha[boltz_idx] = float(params[3])
            beta[boltz_idx] = float(params[4])
            gamma[boltz_idx] = float(params[5])
            radindex[boltz_idx] = int(round(float(params[6])))
        if nonbonded_charges is not None:
            nb_q = float(nonbonded_charges[boltz_idx])
            if abs(nb_q) > 1e-12:
                charge_scale[boltz_idx] = charge[boltz_idx] / nb_q

    solute_eps, solvent_eps, kappa, offset = 1.0, 78.5, 0.0, _DEFAULT_OFFSET_NM
    if gb.getNumEnergyTerms() > 0:
        expr = gb.getEnergyTermParameters(0)[0]
        solute_eps = _parse_scalar_from_expr(expr, "soluteDielectric", solute_eps)
        solvent_eps = _parse_scalar_from_expr(expr, "solventDielectric", solvent_eps)
        kappa = _parse_scalar_from_expr(expr, "kappa", kappa)
        offset = _parse_scalar_from_expr(expr, "offset", offset)

    neck_scale = _DEFAULT_NECK_SCALE
    neck_cut = _DEFAULT_NECK_CUT_NM
    sa_factor = _DEFAULT_SA_FACTOR
    probe_radius = _DEFAULT_PROBE_RADIUS_NM
    try:
        i_expr = _gb_computed_expression(gb, 0)
        neck_scale = _parse_scalar_from_expr(i_expr, "neckScale", neck_scale)
        neck_cut = _parse_scalar_from_expr(i_expr, "neckCut", neck_cut)
        offset = _parse_scalar_from_expr(i_expr, "offset", offset)
    except Exception:
        pass

    if gb.getNumEnergyTerms() > 1:
        sa_expr = gb.getEnergyTermParameters(1)[0]
        sa_factor, probe_radius = _parse_sa_from_energy_expr(sa_expr)

    for name in ("soluteDielectric", "solventDielectric", "kappa", "offset"):
        try:
            val = float(gb.getGlobalParameterDefaultValue(name))
        except Exception:
            continue
        if name == "soluteDielectric":
            solute_eps = val
        elif name == "solventDielectric":
            solvent_eps = val
        elif name == "kappa":
            kappa = val
        elif name == "offset":
            offset = val

    m0_table, d0_table = _extract_gbn2_lookup_from_force(gb, device)

    particles = GBNeck2ParticleCache(
        charge_e=torch.tensor(charge, dtype=torch.float64, device=device),
        or_nm=torch.tensor(or_rad, dtype=torch.float64, device=device),
        sr_nm=torch.tensor(sr_rad, dtype=torch.float64, device=device),
        alpha=torch.tensor(alpha, dtype=torch.float64, device=device),
        beta=torch.tensor(beta, dtype=torch.float64, device=device),
        gamma=torch.tensor(gamma, dtype=torch.float64, device=device),
        radindex=torch.tensor(radindex, dtype=torch.long, device=device),
        charge_scale=torch.tensor(charge_scale, dtype=torch.float64, device=device),
        n_boltz=n_boltz,
    )
    globals_ = GBNeck2GlobalCache(
        solute_dielectric=solute_eps,
        solvent_dielectric=solvent_eps,
        kappa_per_nm=kappa,
        offset_nm=offset,
        neck_scale=neck_scale,
        neck_cut_nm=neck_cut,
        sa_factor=sa_factor,
        probe_radius_nm=probe_radius,
        m0_table=m0_table,
        d0_table=d0_table,
    )
    return particles, globals_


def bake_torch_gb99dms_params_from_system(
    system: Any,
    boltz_to_omm: np.ndarray,
    n_boltz: int,
    *,
    device: torch.device | str = "cpu",
    metadata: dict[str, Any] | None = None,
) -> TorchGB99dmsParams:
    """Extract all GB99dms force-field parameters from a built OpenMM ``System``."""
    dev = torch.device(device)
    bonded = build_bonded_interaction_cache(system, boltz_to_omm, n_boltz, dev)
    exceptions = build_nonbonded_exception_cache(system, boltz_to_omm, n_boltz, dev)
    exclusions = build_nonbonded_exclusion_cache(system, boltz_to_omm, n_boltz, dev)
    nonbonded = _extract_nonbonded_particles(system, boltz_to_omm, n_boltz, dev)
    nb_charges = nonbonded.charge_e.detach().cpu().numpy()
    gb_particles, gb_globals = _extract_gb99dms_particles_and_globals(
        system,
        boltz_to_omm,
        n_boltz,
        dev,
        nonbonded_charges=nb_charges,
    )
    return TorchGB99dmsParams(
        bonded=bonded,
        exceptions=exceptions,
        exclusions=exclusions,
        nonbonded=nonbonded,
        gb_particles=gb_particles,
        gb_globals=gb_globals,
        boltz_to_omm=np.asarray(boltz_to_omm, dtype=np.int64),
        metadata=dict(metadata or {}),
    ).freeze_force_field()


def bake_torch_gb99dms_params(
    topo_npz: Path | str,
    mol_dir: Path | str | Sequence[Path | str] | None,
    config: GB99dmsGBConfig,
    atom_keys: Sequence[tuple[str, int, str]],
    reference_coords_angstrom: np.ndarray | None = None,
    *,
    device: torch.device | str = "cpu",
    metadata: dict[str, Any] | None = None,
) -> TorchGB99dmsParams:
    """Build OpenMM GB99dms system once and bake a pure-torch parameter artifact."""
    from tps_cofolding.physics.gb99dms.gb99dms_system import (  # noqa: PLC0415
        build_gb99dms_system_from_boltz,
    )

    bundle = build_gb99dms_system_from_boltz(
        topo_npz,
        mol_dir,
        config,
        reference_coords_angstrom=reference_coords_angstrom,
    )
    system = bundle.context.getSystem()
    boltz_to_omm = build_boltz_to_omm_from_topology(bundle.topology, atom_keys)
    n_boltz = len(atom_keys)
    meta = dict(metadata or {})
    meta.setdefault("topo_npz", str(topo_npz))
    meta.setdefault("force_field", "gb99dms")
    return bake_torch_gb99dms_params_from_system(
        system,
        boltz_to_omm,
        n_boltz,
        device=device,
        metadata=meta,
    )


__all__ = [
    "bake_torch_gb99dms_params",
    "bake_torch_gb99dms_params_from_system",
]
