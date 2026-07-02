"""FAB-aligned alanine dipeptide (ACE-ALA-NME) ff96 + OBC1 GBSA OpenMM system builder."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from tps_cofolding.physics.amber.amber_config import AmberGBConfig

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[5]
DEFAULT_ALANINE_DIPEPTIDE_PDB = (
    REPO_ROOT / "tests" / "fixtures" / "alanine_dipeptide.pdb"
)

FAB_ALANINE_DIPEPTIDE_CONFIG = AmberGBConfig(
    ff_name="ff96",
    gb_model="OBC1",
    constraints_h_bonds=False,
    platform="Reference",
    interior_dielectric=1.0,
    solvent_dielectric=78.5,
    implicit_solvent_kappa_per_nm=0.0,
)


@dataclass(frozen=True)
class AlanineDipeptideSystem:
    """Minimal OpenMM bundle for the 22-atom capped dipeptide benchmark."""

    system: Any
    topology: Any
    positions_nm: np.ndarray
    force_group_map: dict[str, int]
    source: str


def alanine_dipeptide_atom_keys(topology: Any) -> list[tuple[str, int, str]]:
    """Return ``(chain, resseq, atom_name)`` keys in OpenMM atom order."""
    keys: list[tuple[str, int, str]] = []
    for atom in topology.atoms():
        chain_id = atom.residue.chain.id or "A"
        keys.append((chain_id, int(atom.residue.id), str(atom.name).strip().upper()))
    return keys


def _build_from_xml(
    pdb_path: Path,
    config: AmberGBConfig,
) -> AlanineDipeptideSystem:
    import openmm.app as app  # noqa: PLC0415
    import openmm.unit as unit  # noqa: PLC0415

    from tps_cofolding.physics.amber.amber_system import (
        _amber_forcefield_paths,
        _assign_force_groups,
    )

    pdb = app.PDBFile(str(pdb_path))
    ff = app.ForceField(*_amber_forcefield_paths(config))
    constraints = app.HBonds if config.constraints_h_bonds else None
    system = ff.createSystem(
        pdb.topology,
        nonbondedMethod=app.NoCutoff,
        constraints=constraints,
        soluteDielectric=float(config.interior_dielectric),
        solventDielectric=float(config.solvent_dielectric),
        implicitSolventKappa=float(config.implicit_solvent_kappa_per_nm),
    )
    force_group_map = _assign_force_groups(system)
    positions_nm = np.asarray(
        pdb.positions.value_in_unit(unit.nanometers),
        dtype=np.float64,
    )
    return AlanineDipeptideSystem(
        system=system,
        topology=pdb.topology,
        positions_nm=positions_nm,
        force_group_map=force_group_map,
        source="xml",
    )


def _build_from_openmmtools_prmtop(
    config: AmberGBConfig,
) -> AlanineDipeptideSystem:
    import openmm.unit as unit  # noqa: PLC0415

    from tps_cofolding.physics.amber.amber_system import _assign_force_groups

    try:
        from openmmtools.testsystems import AlanineDipeptideImplicit  # noqa: PLC0415
    except ImportError as exc:
        raise ImportError(
            "openmmtools is required for prmtop-based alanine dipeptide builds"
        ) from exc

    constraints = None
    if config.constraints_h_bonds:
        import openmm.app as app  # noqa: PLC0415

        constraints = app.HBonds
    testsystem = AlanineDipeptideImplicit(constraints=constraints)
    system = testsystem.system
    topology = testsystem.topology
    force_group_map = _assign_force_groups(system)
    positions_nm = np.asarray(
        testsystem.positions.value_in_unit(unit.nanometers),
        dtype=np.float64,
    )
    return AlanineDipeptideSystem(
        system=system,
        topology=topology,
        positions_nm=positions_nm,
        force_group_map=force_group_map,
        source="prmtop",
    )


def build_alanine_dipeptide_ff96_obc1_system(
    *,
    pdb_path: Path | str | None = None,
    config: AmberGBConfig | None = None,
    source: Literal["auto", "xml", "prmtop"] = "auto",
) -> AlanineDipeptideSystem:
    """Build the FAB/Zenodo ff96 + OBC1 GBSA alanine dipeptide OpenMM system.

    Parameters
    ----------
    pdb_path
        Topology/coordinates for XML-based construction (default repo fixture).
    config
        Amber+GB options; defaults to :data:`FAB_ALANINE_DIPEPTIDE_CONFIG`.
    source
        ``"prmtop"`` uses openmmtools ``AlanineDipeptideImplicit`` when available;
        ``"xml"`` uses ``amber96.xml`` + ``implicit/obc1.xml``; ``"auto"`` tries
        prmtop first, then XML.
    """
    cfg = config or FAB_ALANINE_DIPEPTIDE_CONFIG
    if cfg.ff_name != "ff96" or cfg.gb_model != "OBC1":
        raise ValueError(
            f"build_alanine_dipeptide_ff96_obc1_system expects ff96+OBC1, "
            f"got {cfg.ff_name}+{cfg.gb_model}"
        )

    if source == "prmtop":
        return _build_from_openmmtools_prmtop(cfg)
    if source == "xml":
        path = Path(pdb_path) if pdb_path is not None else DEFAULT_ALANINE_DIPEPTIDE_PDB
        return _build_from_xml(path, cfg)

    try:
        return _build_from_openmmtools_prmtop(cfg)
    except ImportError:
        logger.debug("openmmtools unavailable; falling back to XML ff96+OBC1 build.")
        path = Path(pdb_path) if pdb_path is not None else DEFAULT_ALANINE_DIPEPTIDE_PDB
        return _build_from_xml(path, cfg)


def openmm_total_energy_ev(
    system: Any,
    positions_nm: np.ndarray,
    *,
    platform_name: str = "Reference",
) -> float:
    """Score *positions_nm* with OpenMM and return total potential energy in eV."""
    import openmm as mm  # noqa: PLC0415
    import openmm.unit as unit  # noqa: PLC0415

    integrator = mm.VerletIntegrator(1.0 * unit.femtoseconds)
    try:
        platform = mm.Platform.getPlatformByName(platform_name)
    except Exception:
        platform = mm.Platform.getPlatformByName("CPU")
    context = mm.Context(system, integrator, platform)
    context.setPositions(positions_nm * unit.nanometer)
    energy_kj = context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(
        unit.kilojoules_per_mole
    )
    del context, integrator
    return float(energy_kj / 96.4853321233100184)


def validate_prmtop_vs_xml_energies(
    *,
    pdb_path: Path | str | None = None,
    h5_path: Path | str | None = None,
    n_frames: int = 10,
    rtol: float = 1e-3,
) -> dict[str, float]:
    """Compare prmtop vs XML total energies on MD frames (requires openmmtools).

    Returns summary stats; raises if max relative difference exceeds *rtol*.
    """
    import mdtraj  # noqa: PLC0415
    from openmm.app import PDBFile  # noqa: PLC0415

    pdb = Path(pdb_path) if pdb_path is not None else DEFAULT_ALANINE_DIPEPTIDE_PDB
    h5 = Path(h5_path) if h5_path is not None else (
        REPO_ROOT / "data" / "external" / "alanine_dipeptide_zenodo" / "train.h5"
    )
    if not h5.is_file():
        raise FileNotFoundError(f"MD reference not found: {h5}")

    prmtop = build_alanine_dipeptide_ff96_obc1_system(source="prmtop")
    xml = build_alanine_dipeptide_ff96_obc1_system(pdb_path=pdb, source="xml")

    top = mdtraj.Topology.from_openmm(PDBFile(str(pdb)).topology)
    traj = mdtraj.load(str(h5))
    n = min(int(n_frames), traj.n_frames)
    indices = np.linspace(0, traj.n_frames - 1, n, dtype=int)

    rel_diffs: list[float] = []
    for idx in indices:
        xyz_nm = traj.xyz[int(idx)]
        e_prm = openmm_total_energy_ev(prmtop.system, xyz_nm)
        e_xml = openmm_total_energy_ev(xml.system, xyz_nm)
        denom = max(abs(e_prm), 1e-6)
        rel_diffs.append(abs(e_prm - e_xml) / denom)

    max_rel = float(max(rel_diffs))
    mean_rel = float(np.mean(rel_diffs))
    if max_rel > rtol:
        raise ValueError(
            f"prmtop vs XML energy mismatch: max relative diff {max_rel:.4e} > {rtol}"
        )
    return {"max_rel_diff": max_rel, "mean_rel_diff": mean_rel, "n_frames": float(n)}


__all__ = [
    "AlanineDipeptideSystem",
    "DEFAULT_ALANINE_DIPEPTIDE_PDB",
    "FAB_ALANINE_DIPEPTIDE_CONFIG",
    "alanine_dipeptide_atom_keys",
    "build_alanine_dipeptide_ff96_obc1_system",
    "openmm_total_energy_ev",
    "validate_prmtop_vs_xml_energies",
]
