#!/usr/bin/env python3
"""Minimal OpenMM PDB energy/minimization helper for Boltz CV evaluation.

Full-featured ligand-aware pipeline may live elsewhere; this module provides
``minimize_pdb`` for protein-only systems (e.g. alanine dipeptide OneOPES).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
_ALANINE_NATIVE_PDB = (
    _REPO_ROOT
    / "third_party/plumed_studies/oneopes/Alanine/OneOPES/0/input.ala2.pdb"
)


def _is_uncapped_ala_dipeptide(topology: Any) -> bool:
    residues: list[Any] = []
    for chain in topology.chains():
        residues.extend(list(chain.residues()))
    return len(residues) == 2 and all(str(res.name).strip().upper() == "ALA" for res in residues)


def _position_index(
    topology: Any,
    positions: Any,
    chain_id: str | None,
    resseq: int,
    atom_name: str,
) -> int:
    target = atom_name.strip().upper()
    for chain in topology.chains():
        if chain_id is not None and str(chain.id) != chain_id:
            continue
        for res in chain.residues():
            if int(res.id) != int(resseq):
                continue
            for atom in res.atoms():
                if atom.name.strip().upper() == target:
                    return int(atom.index)
    raise KeyError((chain_id, resseq, atom_name))


def _first_chain_id(topology: Any) -> str:
    for chain in topology.chains():
        return str(chain.id)
    raise ValueError("topology has no chains")


def _vec3_nm_tuple(vec_qty: Any) -> tuple[float, float, float]:
    import openmm.unit as unit  # noqa: PLC0415

    vec = vec_qty.value_in_unit(unit.nanometer)
    return float(vec.x), float(vec.y), float(vec.z)


def _translate_residue_atoms(
    topology: Any,
    positions: list[Any],
    resseq: int,
    displacement: Any,
) -> None:
    import openmm.unit as unit  # noqa: PLC0415
    from openmm import Vec3  # noqa: PLC0415

    if hasattr(displacement, "value_in_unit"):
        disp_vec = displacement.value_in_unit(unit.nanometer)
        disp = (float(disp_vec.x), float(disp_vec.y), float(disp_vec.z))
    else:
        disp = displacement
    for chain in topology.chains():
        for res in chain.residues():
            if int(res.id) != int(resseq):
                continue
            for atom in res.atoms():
                px, py, pz = _vec3_nm_tuple(positions[atom.index])
                positions[atom.index] = Vec3(px + disp[0], py + disp[1], pz + disp[2]) * unit.nanometer


def _cap_alanine_dipeptide_pdb(pdb_path: Path) -> tuple[Any, Any] | None:
    """Embed uncapped Boltz ALA-ALA coords in the paper ACE-ALA-NME template."""
    import openmm.app as app  # noqa: PLC0415

    if not _ALANINE_NATIVE_PDB.is_file():
        raise FileNotFoundError(_ALANINE_NATIVE_PDB)

    src = app.PDBFile(str(pdb_path))
    if not _is_uncapped_ala_dipeptide(src.topology):
        return None

    template = app.PDBFile(str(_ALANINE_NATIVE_PDB))
    modeller = app.Modeller(template.topology, template.positions)
    src_chain = _first_chain_id(src.topology)
    tpl_chain = _first_chain_id(modeller.topology)
    positions = list(modeller.positions)

    def src_pos(resseq: int, atom_name: str) -> Any:
        idx = _position_index(src.topology, src.positions, src_chain, resseq, atom_name)
        return src.positions[idx]

    def set_pos(resseq: int, atom_name: str, pos: Any) -> None:
        idx = _position_index(modeller.topology, positions, tpl_chain, resseq, atom_name)
        positions[idx] = pos

    for atom_name in ("N", "CA", "C", "O", "CB"):
        set_pos(2, atom_name, src_pos(1, atom_name))

    ace_c_idx = _position_index(modeller.topology, positions, tpl_chain, 1, "C")
    displacement = src_pos(1, "C") - positions[ace_c_idx]
    _translate_residue_atoms(modeller.topology, positions, 1, displacement)

    nme_n_idx = _position_index(modeller.topology, positions, tpl_chain, 3, "N")
    displacement = src_pos(2, "N") - positions[nme_n_idx]
    _translate_residue_atoms(modeller.topology, positions, 3, displacement)
    nme_c_idx = _position_index(modeller.topology, positions, tpl_chain, 3, "C")
    displacement = src_pos(2, "C") - positions[nme_c_idx]
    _translate_residue_atoms(modeller.topology, positions, 3, displacement)

    modeller.positions = positions
    return modeller.topology, modeller.positions


def minimize_pdb(
    pdb_path: str | Path,
    *,
    max_iter: int = 1,
    platform_name: str = "CPU",
    ligand_smiles: dict[str, str] | None = None,
    platform_properties: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Build an AMBER14 system from *pdb_path* and return minimized energy (kJ/mol)."""
    import openmm as mm
    import openmm.app as app
    import openmm.unit as unit

    path = Path(pdb_path)
    try:
        capped = _cap_alanine_dipeptide_pdb(path)
        if capped is not None:
            topology, positions = capped
            modeller = app.Modeller(topology, positions)
        else:
            pdb = app.PDBFile(str(path))
            modeller = app.Modeller(pdb.topology, pdb.positions)
            modeller.addHydrogens(pH=7.0)
        force_fields = ["amber14-all.xml"]
        if ligand_smiles:
            force_fields.append("amber14/tip3pfb.xml")
        ff = app.ForceField(*force_fields)
        system = ff.createSystem(
            modeller.topology,
            nonbondedMethod=app.NoCutoff,
            constraints=app.HBonds,
        )
        integrator = mm.LangevinMiddleIntegrator(
            300 * unit.kelvin,
            1.0 / unit.picosecond,
            0.002 * unit.picoseconds,
        )
        try:
            platform = mm.Platform.getPlatformByName(platform_name)
        except Exception:
            platform = mm.Platform.getPlatformByName("CPU")
        props = dict(platform_properties or {})
        simulation = app.Simulation(modeller.topology, system, integrator, platform, props)
        simulation.context.setPositions(modeller.positions)
        if max_iter > 0:
            simulation.minimizeEnergy(maxIterations=int(max_iter))
        state = simulation.context.getState(getEnergy=True)
        energy = float(
            state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole),
        )
        return {"converged": True, "energy_kj_mol": energy, "error": None}
    except Exception as exc:
        return {"converged": False, "energy_kj_mol": None, "error": str(exc)}
