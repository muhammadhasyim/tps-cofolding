"""One-time OpenMM → torch parameter bake for AMBER + GB implicit solvent."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from tps_cofolding.physics.amber.amber_config import AmberGBConfig
from tps_cofolding.physics.amber.bonded_energy import (
    build_bonded_interaction_cache,
    build_nonbonded_exception_cache,
)
from tps_cofolding.physics.torchmd_amber.params import (
    GBGlobalCache,
    GBParticleCache,
    NonbondedExclusionCache,
    NonbondedParticleCache,
    TorchAmberGBParams,
    build_excl_mask,
)

# ACE nonpolar surface tension from OpenMM customgbforces._createEnergyTerms (kJ/mol/nm^2).
_DEFAULT_ACE_SURFACE_TENSION = 28.3919551
_DEFAULT_OFFSET_NM = 0.009

logger = logging.getLogger(__name__)


def _as_float(value: Any, unit_obj: Any) -> float:
    """Convert OpenMM quantity or bare float to Python float."""
    if hasattr(value, "value_in_unit"):
        return float(value.value_in_unit(unit_obj))
    return float(value)


def _omm_to_boltz_map(boltz_to_omm: np.ndarray, n_boltz: int) -> dict[int, int]:
    out: dict[int, int] = {}
    for boltz_idx, omm_idx in enumerate(boltz_to_omm[:n_boltz]):
        if omm_idx >= 0:
            out[int(omm_idx)] = boltz_idx
    return out


def _fill_unmapped_inventory_hydrogen_slots(
    atom_keys: Sequence[tuple[str, int, str]],
    boltz_to_omm: np.ndarray,
    *,
    charge: np.ndarray,
    or_rad: np.ndarray | None = None,
    sr_rad: np.ndarray | None = None,
    sigma: np.ndarray | None = None,
    epsilon: np.ndarray | None = None,
) -> int:
    """Assign neutral hydrogen defaults to inventory H slots absent from OpenMM at pH 7."""
    from tps_cofolding.io.atom_naming import is_hydrogen_atom_name

    ref_or = or_rad if or_rad is not None else np.array([], dtype=np.float64)
    mapped_h_or = ref_or[(boltz_to_omm >= 0) & (ref_or > 0)] if ref_or.size else np.array([])
    default_or = float(np.median(mapped_h_or)) if mapped_h_or.size else 0.11
    ref_sr = sr_rad if sr_rad is not None else np.array([], dtype=np.float64)
    mapped_h_sr = ref_sr[(boltz_to_omm >= 0) & (ref_sr > 0)] if ref_sr.size else np.array([])
    default_sr = float(np.median(mapped_h_sr)) if mapped_h_sr.size else default_or
    mapped_h_sigma = (
        sigma[(boltz_to_omm >= 0) & (sigma > 0)] if sigma is not None else np.array([])
    )
    default_sigma = float(np.median(mapped_h_sigma)) if mapped_h_sigma.size else 0.106

    filled = 0
    for i, key in enumerate(atom_keys):
        if int(boltz_to_omm[i]) >= 0:
            continue
        if not is_hydrogen_atom_name(str(key[2])):
            raise ValueError(
                f"OpenMM bake missing heavy atom mapping for inventory slot {key!r}."
            )
        charge[i] = 0.0
        if or_rad is not None:
            or_rad[i] = default_or
        if sr_rad is not None:
            sr_rad[i] = default_sr
        if sigma is not None and epsilon is not None:
            sigma[i] = default_sigma
            epsilon[i] = 0.0
        filled += 1
    return filled


def _extract_nonbonded_particles(
    system: Any,
    boltz_to_omm: np.ndarray,
    n_boltz: int,
    device: torch.device,
    atom_keys: Sequence[tuple[str, int, str]] | None = None,
) -> NonbondedParticleCache:
    """Per-particle charge/sigma/epsilon in Boltz order."""
    import openmm.unit as unit  # noqa: PLC0415

    o2b = _omm_to_boltz_map(boltz_to_omm, n_boltz)
    nb = None
    for force in system.getForces():
        if type(force).__name__ == "NonbondedForce":
            nb = force
            break
    if nb is None:
        raise ValueError("System has no NonbondedForce")

    charge = np.zeros(n_boltz, dtype=np.float64)
    sigma = np.zeros(n_boltz, dtype=np.float64)
    epsilon = np.zeros(n_boltz, dtype=np.float64)
    for omm_idx in range(nb.getNumParticles()):
        boltz_idx = o2b.get(omm_idx)
        if boltz_idx is None:
            continue
        q, sig, eps = nb.getParticleParameters(omm_idx)
        charge[boltz_idx] = float(q.value_in_unit(unit.elementary_charge))
        sigma[boltz_idx] = float(sig.value_in_unit(unit.nanometer))
        epsilon[boltz_idx] = float(eps.value_in_unit(unit.kilojoule_per_mole))

    if atom_keys is not None:
        _fill_unmapped_inventory_hydrogen_slots(
            atom_keys,
            boltz_to_omm,
            charge=charge,
            sigma=sigma,
            epsilon=epsilon,
        )

    return NonbondedParticleCache(
        charge_e=torch.tensor(charge, dtype=torch.float64, device=device),
        sigma_nm=torch.tensor(sigma, dtype=torch.float64, device=device),
        epsilon_kj=torch.tensor(epsilon, dtype=torch.float64, device=device),
        n_boltz=n_boltz,
    )


def _parse_gb_scalar_from_expr(expr: str, name: str, default: float) -> float:
    """Parse ``name=value`` from an OpenMM CustomGBForce energy-term string."""
    match = re.search(rf"{re.escape(name)}=([^;\s]+)", expr)
    return float(match.group(1)) if match else default


def _extract_gb_embedded_globals(gb: Any) -> tuple[float, float, float, float]:
    """Read dielectric/κ/offset baked into CustomGBForce energy expressions."""
    if gb.getNumEnergyTerms() == 0:
        return 1.0, 78.5, 0.0, _DEFAULT_OFFSET_NM
    expr = gb.getEnergyTermParameters(0)[0]
    return (
        _parse_gb_scalar_from_expr(expr, "soluteDielectric", 1.0),
        _parse_gb_scalar_from_expr(expr, "solventDielectric", 78.5),
        _parse_gb_scalar_from_expr(expr, "kappa", 0.0),
        _parse_gb_scalar_from_expr(expr, "offset", _DEFAULT_OFFSET_NM),
    )


def _detect_gb_model_from_force(gb: Any) -> str:
    """Infer OBC1 vs OBC2 from OpenMM CustomGBForce Born-radius expression."""
    cls = type(gb).__name__
    if cls == "GBSAOBC1Force":
        return "OBC1"
    if cls == "GBSAOBC2Force":
        return "OBC2"
    for ci in range(gb.getNumComputedValues()):
        name, definition, _ = gb.getComputedValueParameters(ci)
        if name == "B":
            if "2.909125" in definition:
                return "OBC1"
            if "4.85" in definition or "psi-0.8*psi^2" in definition:
                return "OBC2"
    return "OBC2"


def _extract_gb_particles_and_globals(
    system: Any,
    boltz_to_omm: np.ndarray,
    n_boltz: int,
    device: torch.device,
    atom_keys: Sequence[tuple[str, int, str]] | None = None,
) -> tuple[GBParticleCache, GBGlobalCache]:
    """Extract CustomGBForce / GBSAOBC per-particle and global parameters."""
    import openmm.unit as unit  # noqa: PLC0415

    o2b = _omm_to_boltz_map(boltz_to_omm, n_boltz)
    gb = None
    for force in system.getForces():
        cls = type(force).__name__
        if cls in ("GBSAOBC1Force", "GBSAOBC2Force", "CustomGBForce"):
            gb = force
            break
    if gb is None:
        raise ValueError("System has no GBSAOBC / CustomGBForce")

    gb_model = _detect_gb_model_from_force(gb)

    charge = np.zeros(n_boltz, dtype=np.float64)
    or_rad = np.zeros(n_boltz, dtype=np.float64)
    sr_rad = np.zeros(n_boltz, dtype=np.float64)
    for omm_idx in range(gb.getNumParticles()):
        boltz_idx = o2b.get(omm_idx)
        if boltz_idx is None:
            continue
        params = gb.getParticleParameters(omm_idx)
        charge[boltz_idx] = _as_float(params[0], unit.elementary_charge)
        or_rad[boltz_idx] = _as_float(params[1], unit.nanometer)
        sr_rad[boltz_idx] = _as_float(params[2], unit.nanometer)

    if atom_keys is not None:
        n_phantom = _fill_unmapped_inventory_hydrogen_slots(
            atom_keys,
            boltz_to_omm,
            charge=charge,
            or_rad=or_rad,
            sr_rad=sr_rad,
        )
        if n_phantom:
            logger.debug(
                "Filled %d inventory-only hydrogen GB slot(s) absent from OpenMM topology.",
                n_phantom,
            )

    solute_eps, solvent_eps, kappa, offset = _extract_gb_embedded_globals(gb)
    ace_st = _DEFAULT_ACE_SURFACE_TENSION
    if gb.getNumGlobalParameters() > 0:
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

    particles = GBParticleCache(
        charge_e=torch.tensor(charge, dtype=torch.float64, device=device),
        or_nm=torch.tensor(or_rad, dtype=torch.float64, device=device),
        sr_nm=torch.tensor(sr_rad, dtype=torch.float64, device=device),
        n_boltz=n_boltz,
    )
    zero_or = int((or_rad <= 0.0).sum())
    zero_sr = int((sr_rad <= 0.0).sum())
    if zero_or > 0 or zero_sr > 0:
        raise ValueError(
            f"GB parameter bake produced {zero_or} atom(s) with or_nm<=0 and "
            f"{zero_sr} with sr_nm<=0 (n_boltz={n_boltz}). "
            "Check Boltz->OpenMM atom mapping for hydrogens."
        )
    globals_ = GBGlobalCache(
        solute_dielectric=solute_eps,
        solvent_dielectric=solvent_eps,
        kappa_per_nm=kappa,
        offset_nm=offset,
        ace_surface_tension=ace_st,
        gb_model=gb_model,
    )
    return particles, globals_


def build_boltz_to_omm_from_topology(
    topology: Any,
    atom_keys: Sequence[tuple[str, int, str]],
) -> np.ndarray:
    """Build Boltz slot → OpenMM atom index map from topology atom keys."""
    from tps_cofolding.io.atom_naming import hydrogen_name_aliases, is_hydrogen_atom_name

    omm_key_to_idx: dict[tuple[str, int, str], int] = {}
    res_name_by_key: dict[tuple[str, int], str] = {}
    for atom in topology.atoms():
        chain_id = atom.residue.chain.id or "A"
        resseq = int(atom.residue.id)
        name = str(atom.name).strip().upper()
        omm_key_to_idx[(chain_id, resseq, name)] = atom.index
        res_name_by_key[(chain_id, resseq)] = str(atom.residue.name).strip().upper()

    def _lookup_omm_index(
        chain_id: str, resseq: int, name: str,
    ) -> int:
        name_u = str(name).strip().upper()
        direct = omm_key_to_idx.get((chain_id, int(resseq), name_u), -1)
        if direct >= 0:
            return direct
        if is_hydrogen_atom_name(name_u):
            res_name = res_name_by_key.get((chain_id, int(resseq)), "")
            for alias in hydrogen_name_aliases(name_u, residue_name=res_name):
                mapped = omm_key_to_idx.get((chain_id, int(resseq), alias), -1)
                if mapped >= 0:
                    return mapped
        return -1

    n_boltz = len(atom_keys)
    boltz_to_omm = np.full(n_boltz, -1, dtype=np.int64)
    for i, key in enumerate(atom_keys):
        chain_id, resseq, name = key
        chain_s = str(chain_id or "A").strip() or "A"
        boltz_to_omm[i] = _lookup_omm_index(chain_s, int(resseq), str(name))
    return boltz_to_omm


def build_nonbonded_exclusion_cache(
    system: Any,
    boltz_to_omm: np.ndarray,
    n_boltz: int,
    device: torch.device,
) -> NonbondedExclusionCache:
    """All NonbondedForce exception pairs (including pure 1-2/1-3 exclusions)."""
    o2b = _omm_to_boltz_map(boltz_to_omm, n_boltz)
    rows: list[tuple[int, int]] = []
    for force in system.getForces():
        if type(force).__name__ != "NonbondedForce":
            continue
        for ei in range(force.getNumExceptions()):
            p1, p2, _, _, _ = force.getExceptionParameters(ei)
            b1 = o2b.get(int(p1))
            b2 = o2b.get(int(p2))
            if b1 is None or b2 is None:
                continue
            rows.append((b1, b2))

    if not rows:
        z = torch.zeros(0, dtype=torch.long, device=device)
        excl_mask = build_excl_mask(z, z, n_boltz, device)
        return NonbondedExclusionCache(
            excl_i=z, excl_j=z, excl_mask=excl_mask, n_boltz=n_boltz
        )

    excl_i = torch.tensor([r[0] for r in rows], dtype=torch.long, device=device)
    excl_j = torch.tensor([r[1] for r in rows], dtype=torch.long, device=device)
    excl_mask = build_excl_mask(excl_i, excl_j, n_boltz, device)
    return NonbondedExclusionCache(
        excl_i=excl_i,
        excl_j=excl_j,
        excl_mask=excl_mask,
        n_boltz=n_boltz,
    )


def bake_torch_amber_gb_params_from_system(
    system: Any,
    boltz_to_omm: np.ndarray,
    n_boltz: int,
    *,
    device: torch.device | str = "cpu",
    metadata: dict[str, Any] | None = None,
    atom_keys: Sequence[tuple[str, int, str]] | None = None,
) -> TorchAmberGBParams:
    """Extract all force-field parameters from a built OpenMM ``System``."""
    dev = torch.device(device)
    bonded = build_bonded_interaction_cache(system, boltz_to_omm, n_boltz, dev)
    exceptions = build_nonbonded_exception_cache(system, boltz_to_omm, n_boltz, dev)
    exclusions = build_nonbonded_exclusion_cache(system, boltz_to_omm, n_boltz, dev)
    nonbonded = _extract_nonbonded_particles(
        system, boltz_to_omm, n_boltz, dev, atom_keys=atom_keys,
    )
    gb_particles, gb_globals = _extract_gb_particles_and_globals(
        system, boltz_to_omm, n_boltz, dev, atom_keys=atom_keys,
    )
    meta = dict(metadata or {})
    meta.setdefault("gb_model", gb_globals.gb_model)
    return TorchAmberGBParams(
        bonded=bonded,
        exceptions=exceptions,
        exclusions=exclusions,
        nonbonded=nonbonded,
        gb_particles=gb_particles,
        gb_globals=gb_globals,
        boltz_to_omm=np.asarray(boltz_to_omm, dtype=np.int64),
        metadata=meta,
    ).freeze_force_field()


def bake_torch_amber_gb_params(
    topo_npz: Path | str,
    mol_dir: Path | str | Sequence[Path | str] | None,
    config: AmberGBConfig,
    atom_keys: Sequence[tuple[str, int, str]],
    reference_coords_angstrom: np.ndarray | None = None,
    *,
    all_atom_topology: Any | None = None,
    device: torch.device | str = "cpu",
    metadata: dict[str, Any] | None = None,
) -> TorchAmberGBParams:
    """Build OpenMM AMBER+GB system once and bake a pure-torch parameter artifact."""
    if (
        config.all_atom_mode
        and all_atom_topology is not None
        and reference_coords_angstrom is not None
    ):
        from tps_cofolding.physics.amber.amber_system import (
            build_amber_gb_system_from_all_atom_inventory,
            build_amber_gb_system_from_boltz,
        )

        coords = np.asarray(reference_coords_angstrom, dtype=np.float64)
        n_all = int(all_atom_topology.n_all)
        try:
            bundle = build_amber_gb_system_from_all_atom_inventory(
                all_atom_topology,
                topo_npz,
                mol_dir,
                config,
                reference_coords_angstrom=coords[:n_all],
            )
        except Exception as exc:
            heavy_mask = all_atom_topology.heavy_atom_mask
            heavy_coords = coords[:n_all][heavy_mask]
            logger.warning(
                "All-atom inventory Amber build failed (%s); falling back to "
                "heavy-native addHydrogens topology.",
                exc,
            )
            bundle = build_amber_gb_system_from_boltz(
                topo_npz,
                mol_dir,
                config,
                reference_coords_angstrom=heavy_coords,
            )
    else:
        from tps_cofolding.physics.amber.amber_system import build_amber_gb_system_from_boltz  # noqa: PLC0415

        bundle = build_amber_gb_system_from_boltz(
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
    meta["atom_keys"] = [list(k) for k in atom_keys]
    meta.setdefault("gb_model", config.gb_model)
    meta.setdefault("ff_name", config.ff_name)
    return bake_torch_amber_gb_params_from_system(
        system,
        boltz_to_omm,
        n_boltz,
        device=device,
        metadata=meta,
        atom_keys=atom_keys,
    )


__all__ = [
    "bake_torch_amber_gb_params",
    "bake_torch_amber_gb_params_from_system",
    "build_boltz_to_omm_from_topology",
]
