"""AMOEBA2013 + OpenMM built-in implicit-solvent (Generalized Kirkwood) energy teacher.

Conforms to :class:`~tps_cofolding.physics.energy_teacher.EnergyTeacher` and
replaces :class:`~tps_cofolding.physics.implicit_solvent_energy.ImplicitSolventMACE`
when ``energy_teacher_backend = "amoeba_openmm_implicit"`` is set in
:class:`~tps_cofolding.physics.energy_teacher_factory.EnergyTeacherBuildConfig`.

Architecture
------------
1. **One-time OpenMM system build** (first call or after Context invalidation):
   Boltz coords → PDB string → ``Modeller.addHydrogens`` → AMOEBA2013+GK
   ``Context``.  PDB is used only here to satisfy OpenMM's topology API.

2. **Per-call scoring** (all later calls): inject coordinates directly via
   ``Context.setPositions``.  In heavy-only mode, H positions are placed from
   cached parent offsets.  In all-atom mode, full interleaved coords (heavy + H)
   are mapped to OpenMM ordering via ``_boltz_to_omm``.

3. **Single-point evaluation**: energy and forces from ``getState``.

Operating modes
---------------
- **Heavy-only mode** (default): input is ``(N_heavy, 3)`` heavy-atom coords.
  H are placed via cached offsets from the initial ``addHydrogens`` geometry.
- **All-atom mode** (``all_atom_mode=True``): input is ``(N_all, 3)`` interleaved
  heavy+H coords from the Boltz diffusion model.  Requires
  ``set_all_atom_topology(bundle.all_atom_topology)`` before first scoring.

Protein-only AMOEBA
-------------------
Only protein chains are included in the AMOEBA system.  Ligand chains (if
present) are stripped during context build; forces for ligand atoms are zero.
AMOEBA and GAFF atom types are incompatible in a single system — future ligand
support would require a separate force field path.

Unit conventions
----------------
Input:  ``positions_angstrom`` in **Å**, ``atomic_numbers`` as integer Z.
Output: energy in **eV**, forces in **eV/Å** (negative gradient, ASE sign).

Conversion factors::

    1 kJ/mol  = 1 / 96.4853321233100184 eV
    1 nm      = 10 Å
    1 kJ/mol/nm = 1 / 964.853321233100184 eV/Å
"""

from __future__ import annotations

import io
import logging
import sys
from dataclasses import replace
from pathlib import Path
from collections.abc import Sequence
from typing import Any

from tps_cofolding.physics.openmm.resilience import (
    AlarmTimeout,
    OpenMMFailureTracker,
    run_with_sigalarm,
)

import numpy as np
import torch

from tps_cofolding.physics.amber.amber_system import _smiles_strings_to_openff_molecules
from tps_cofolding.physics.amber.gpu_hydrogen import CachedHydrogenPlacer
from tps_cofolding.physics.openmm.amoeba_config import AmoebaOpenMMConfig
from tps_cofolding.physics.openmm.boltz_pdb import (
    boltz_coords_to_pdb_string,
    load_boltz_topo,
)
from tps_cofolding.physics.openmm.cv import _normalized_molecule_search_dirs
from tps_cofolding.physics.openmm.cuda_bridge_runtime import (
    build_cuda_bridge,
    load_openmm_plugins_from_env,
    prepare_openmm_cuda_bridge_context,
    resolve_cuda_device_index,
    scatter_heavy_forces,
    validate_heavy_atom_order,
)

logger = logging.getLogger(__name__)

# Unit conversion constants (CODATA)
_KJMOL_TO_EV: float = 1.0 / 96.4853321233100184
_NM_TO_ANG: float = 10.0
# Forces: kJ/mol/nm → eV/Å  (divide by 96.4853 * 10)
_KJMOL_PER_NM_TO_EV_PER_ANG: float = _KJMOL_TO_EV / _NM_TO_ANG


def _register_gaff_templates(ff: Any, ligand_smiles: dict[str, str]) -> None:
    """Register GAFF or SMIRNOFF ligand templates with an OpenMM ``ForceField``.

    Tries ``GAFFTemplateGenerator`` first; falls back to ``SMIRNOFFTemplateGenerator``.
    Both error messages are included in the raised ``ImportError`` if both fail.

    Parameters
    ----------
    ff:
        An ``openmm.app.ForceField`` instance to register templates with.
    ligand_smiles:
        Mapping of chain-id → SMILES string for each ligand.

    Notes
    -----
    PEP 3110 safety: Python deletes the ``except as name`` binding when the
    clause ends.  ``gaff_exc`` is saved to ``_gaff_err`` before the sequential
    SMIRNOFF block, where a bare reference to ``gaff_exc`` would otherwise
    raise ``UnboundLocalError``.
    """
    if not ligand_smiles:
        return
    off_mols = _smiles_strings_to_openff_molecules(list(ligand_smiles.values()))
    _gaff_err: Exception | None = None
    try:
        from openmmforcefields.generators import GAFFTemplateGenerator  # noqa: PLC0415

        generator = GAFFTemplateGenerator(molecules=off_mols)
        ff.registerTemplateGenerator(generator.generator)
        logger.info("Registered %d ligand(s) with GAFF.", len(off_mols))
        return
    except Exception as gaff_exc:  # noqa: BLE001
        _gaff_err = gaff_exc  # PEP 3110: variable deleted when this clause ends
    try:
        from openmmforcefields.generators import SMIRNOFFTemplateGenerator  # noqa: PLC0415

        generator = SMIRNOFFTemplateGenerator(
            molecules=off_mols,
            forcefield="openff-2.0.0.offxml",
        )
        ff.registerTemplateGenerator(generator.generator)
        logger.info("Registered %d ligand(s) with SMIRNOFF (GAFF unavailable).", len(off_mols))
    except Exception as smirnoff_exc:  # noqa: BLE001
        raise ImportError(
            "Failed to register ligand templates (AMOEBA teacher). "
            f"GAFF error: {_gaff_err}; SMIRNOFF error: {smirnoff_exc}"
        ) from smirnoff_exc


class AmoebaImplicitOpenMMTeacher:
    """AMOEBA2013 + GK implicit-solvent energy and force teacher.

    Parameters
    ----------
    topo_npz
        Path to the Boltz ``structures/*.npz`` file produced during
        :func:`~tps_cofolding.backends.boltz.inference.build_boltz_inference_session`
        preprocessing.  Used only when constructing the OpenMM system (once).
    mol_dir
        One directory or an ordered sequence of directories used to resolve
        ``{CCD}.pkl`` RDKit mols for ligand SMILES (search order: first match
        wins).  Typical order is processed ``mols`` then the Boltz cache
        ``mols`` directory.  Pass ``None`` for protein-only systems.
    config
        Hyperparameters for the OpenMM backend (platform, device index, etc.).
    """

    def __init__(
        self,
        topo_npz: Path | str,
        mol_dir: Path | str | Sequence[Path | str] | None = None,
        config: AmoebaOpenMMConfig | None = None,
    ) -> None:
        self._topo_npz = Path(topo_npz)
        self._mol_search_dirs = _normalized_molecule_search_dirs(mol_dir)
        self._config = config or AmoebaOpenMMConfig()

        self._topo: Any = None
        self._n_struct: int = 0
        self._ligand_smiles: dict[str, str] | None = None

        # Cached OpenMM objects (built lazily on first compute call)
        self._context: Any = None
        self._n_total_atoms: int = 0
        self._heavy_atom_mask: np.ndarray | None = None  # bool (n_total_atoms,)
        self._expected_heavy_z: np.ndarray | None = None  # int64 (n_heavy,)

        # Cached topology + H mapping for direct setPositions updates after setup.
        self._cached_topology: Any = None  # openmm.app.Topology
        self._cached_heavy_indices: np.ndarray | None = None  # int indices of heavy atoms in all-atom topology
        self._cached_h_parent_map: list[tuple[int, int]] | None = None  # (h_idx, parent_heavy_idx)
        self._cached_h_offsets: np.ndarray | None = None  # (n_H, 3) offset vectors from parent heavy atom
        self._cached_all_z: np.ndarray | None = None
        self._cached_positions_nm: np.ndarray | None = None

        # CUDA bridge state (optional; built lazily only for torch-native mode).
        self._bridge: Any = None
        self._h_placer: CachedHydrogenPlacer | None = None
        self._heavy_indices_tensor: torch.Tensor | None = None
        self._protein_heavy_indices_tensor: torch.Tensor | None = None
        self._expected_heavy_z_checked: bool = False
        # All-atom GPU remap (built lazily after context + _boltz_to_omm are ready).
        self._all_atom_remap: Any | None = None

        # Failure tracking (shared with AmberGBCudaTeacher via resilience.py).
        # setup_complete: True once context built successfully at least once —
        # compute() propagates any exception after that point.
        self._tracker = OpenMMFailureTracker()

        self._all_atom_mode = bool(self._config.all_atom_mode)
        self._aa_topo: Any = None
        self._boltz_to_omm: np.ndarray | None = None
        self._n_boltz_protein_all: int = 0

        logger.info(
            "AmoebaImplicitOpenMMTeacher initialised: topo_npz=%s, mol_dirs=%s, platform=%s",
            self._topo_npz.name,
            self._mol_search_dirs,
            self._config.platform,
        )

    # ------------------------------------------------------------------
    # Backward-compat properties delegating to the tracker
    # ------------------------------------------------------------------

    @property
    def _n_calls(self) -> int:
        return self._tracker.n_calls

    @_n_calls.setter
    def _n_calls(self, v: int) -> None:
        self._tracker.n_calls = v

    @property
    def _n_failures(self) -> int:
        return self._tracker.n_failures

    @_n_failures.setter
    def _n_failures(self, v: int) -> None:
        self._tracker.n_failures = v

    @property
    def _consecutive_failures(self) -> int:
        return self._tracker.consecutive_failures

    @_consecutive_failures.setter
    def _consecutive_failures(self, v: int) -> None:
        self._tracker.consecutive_failures = v

    @property
    def _setup_complete(self) -> bool:
        return self._tracker.setup_complete

    @_setup_complete.setter
    def _setup_complete(self, v: bool) -> None:
        self._tracker.setup_complete = v

    @property
    def _context_needs_position_reset(self) -> bool:
        return self._tracker.needs_position_reset

    @_context_needs_position_reset.setter
    def _context_needs_position_reset(self, v: bool) -> None:
        self._tracker.needs_position_reset = v

    # ------------------------------------------------------------------
    # Lazy-load helpers
    # ------------------------------------------------------------------

    def _ensure_topo(self) -> None:
        if self._topo is None:
            self._topo, self._n_struct = load_boltz_topo(self._topo_npz)

    def _ensure_ligand_smiles(self) -> dict[str, str]:
        if self._ligand_smiles is None:
            if not self._mol_search_dirs or self._topo is None:
                self._ligand_smiles = {}
            else:
                from tps_cofolding.physics.openmm.cv import ligand_smiles_dict_for_boltz_structure  # noqa: PLC0415
                self._ligand_smiles = ligand_smiles_dict_for_boltz_structure(
                    self._topo, self._mol_search_dirs
                )
        return self._ligand_smiles

    def set_all_atom_topology(self, aa_topo: Any) -> None:
        """Inject a pre-built :class:`~tps_cofolding.io.all_atom_topology.AllAtomTopology`.

        Populates the Boltz→OpenMM atom-index map required by ``all_atom_mode``
        scoring without calling ``build_all_atom_topology`` (which needs
        non-degenerate reference coordinates that are unavailable from processed
        ``topo_npz`` files at construction time).  Call this once per teacher
        instance before the first ``compute`` call, passing
        ``bundle.all_atom_topology`` built during ``apply_all_atom_extension``.
        """
        self._aa_topo = aa_topo
        if aa_topo is not None:
            self._boltz_to_omm = aa_topo.openmm_atom_order
            self._n_boltz_protein_all = int(aa_topo.n_all)

    # ------------------------------------------------------------------
    # OpenMM object construction (called once)
    # ------------------------------------------------------------------

    @staticmethod
    def _make_force_field(_ligand_smiles: dict[str, str]) -> Any:
        """Build a pure AMOEBA2013+GK ``openmm.app.ForceField`` (protein-only).

        AMOEBA and GAFF are incompatible in a single OpenMM system (AMOEBA's
        bond/angle generators require AMOEBA atom types for every atom, which
        GAFF-typed ligand atoms don't have).  We therefore compute AMOEBA energy
        for the protein chain(s) only and zero-fill forces for ligand atoms when
        returning results.  Ligand parameterization via GAFF is intentionally
        omitted here.
        """
        try:
            from openmm.app import ForceField  # noqa: PLC0415
        except ImportError as exc:
            raise ImportError(
                "AmoebaImplicitOpenMMTeacher requires openmm (conda: openmm>=8.4)."
            ) from exc

        # amoeba2013_gk.xml provides the Generalized Kirkwood (GK) implicit-
        # solvent terms required for solvation energy and forces.
        return ForceField("amoeba2013.xml", "amoeba2013_gk.xml")

    def _protein_only_pdb(self, pdb_string: str, lig_chain_ids: set[str]) -> str:
        """Return a PDB string with all ligand chains stripped out."""
        import openmm.app as app  # noqa: PLC0415

        pdb = app.PDBFile(io.StringIO(pdb_string))
        modeller = app.Modeller(pdb.topology, pdb.positions)
        lig_atoms = [
            atom for atom in modeller.topology.atoms()
            if atom.residue.chain.id in lig_chain_ids
        ]
        if lig_atoms:
            modeller.delete(lig_atoms)
        import io as _io  # noqa: PLC0415
        out = _io.StringIO()
        app.PDBFile.writeFile(modeller.topology, modeller.positions, out)
        return out.getvalue()

    def _build_context(self, pdb_string: str, ff: Any) -> tuple[Any, int, np.ndarray, np.ndarray]:
        """Create an OpenMM System + Context and return ``(context, n_atoms, heavy_mask, heavy_z)``.

        Only protein chains are included in the AMOEBA system; ligand chains are
        stripped before ``createSystem`` to avoid the AMOEBA/GAFF atom-type
        incompatibility.  Forces for ligand heavy atoms are zeroed by the caller.

        Also caches the topology and H-parent mapping for direct position updates
        on subsequent calls (see ``_update_positions_from_array``).
        """
        import openmm as mm  # noqa: PLC0415
        import openmm.app as app  # noqa: PLC0415
        import openmm.unit as unit  # noqa: PLC0415

        load_openmm_plugins_from_env(mm, platform=self._config.platform)
        prepare_openmm_cuda_bridge_context(
            enabled=self._config.use_cuda_bridge,
            platform=self._config.platform,
        )

        lig_chain_ids = set(self._ligand_smiles.keys()) if self._ligand_smiles else set()
        protein_pdb_str = self._protein_only_pdb(pdb_string, lig_chain_ids)

        pdb = app.PDBFile(io.StringIO(protein_pdb_str))
        modeller = app.Modeller(pdb.topology, pdb.positions)
        modeller.addHydrogens(pH=7.0)

        topology = modeller.topology
        positions = modeller.positions

        constraints = app.HBonds if self._config.constraints_h_bonds else None
        system = ff.createSystem(
            topology,
            nonbondedMethod=app.NoCutoff,  # GK implicit: no cutoff needed
            constraints=constraints,
            rigidWater=True,
            ignoreExternalBonds=True,
        )

        for force in system.getForces():
            if hasattr(force, "setMutualInducedTargetEpsilon"):
                force.setMutualInducedTargetEpsilon(self._config.polar_epsilon)

        integrator = mm.VerletIntegrator(1.0 * unit.femtoseconds)

        props: dict[str, str] = {}
        if self._config.openmm_device_index is not None:
            props["DeviceIndex"] = str(self._config.openmm_device_index)

        try:
            platform = mm.Platform.getPlatformByName(self._config.platform)
            context = mm.Context(system, integrator, platform, props) if props else mm.Context(
                system, integrator, platform
            )
        except Exception as exc:
            raise RuntimeError(
                f"AmoebaImplicitOpenMMTeacher: failed to create OpenMM Context on "
                f"platform={self._config.platform!r}: {exc}"
            ) from exc

        context.setPositions(positions)

        n_atoms = topology.getNumAtoms()
        heavy_mask_list: list[bool] = []
        heavy_z_list: list[int] = []
        all_z_list: list[int] = []
        heavy_indices: list[int] = []
        h_parent_map: list[tuple[int, int]] = []
        for idx, atom in enumerate(topology.atoms()):
            z = 0 if atom.element is None else int(atom.element.atomic_number)
            all_z_list.append(z)
            is_heavy = atom.element is not None and atom.element.symbol != "H"
            heavy_mask_list.append(is_heavy)
            if is_heavy:
                heavy_z_list.append(atom.element.atomic_number)
                heavy_indices.append(idx)
            else:
                for bond in topology.bonds():
                    a1, a2 = bond[0], bond[1]
                    if a1.index == idx and a2.element is not None and a2.element.symbol != "H":
                        h_parent_map.append((idx, a2.index))
                        break
                    elif a2.index == idx and a1.element is not None and a1.element.symbol != "H":
                        h_parent_map.append((idx, a1.index))
                        break
                else:
                    h_parent_map.append((idx, max(0, idx - 1)))
        heavy_mask = np.array(heavy_mask_list, dtype=bool)
        heavy_z = np.array(heavy_z_list, dtype=np.int64)

        # Cache topology + H mapping for fast position updates
        pos_nm = np.array(
            [[p.x, p.y, p.z] for p in positions.value_in_unit(unit.nanometers)],
            dtype=np.float64,
        ) if hasattr(positions, "value_in_unit") else np.array(
            [[p[0], p[1], p[2]] for p in positions], dtype=np.float64
        )
        heavy_idx_arr = np.array(heavy_indices, dtype=np.intp)
        h_offsets = np.zeros((len(h_parent_map), 3), dtype=np.float64)
        for i, (h_idx, parent_idx) in enumerate(h_parent_map):
            h_offsets[i] = pos_nm[h_idx] - pos_nm[parent_idx]

        self._cached_topology = topology
        self._cached_heavy_indices = heavy_idx_arr
        self._cached_h_parent_map = h_parent_map
        self._cached_h_offsets = h_offsets
        self._cached_all_z = np.array(all_z_list, dtype=np.int64)
        self._cached_positions_nm = pos_nm.astype(np.float32, copy=False)

        # Build protein-only key→idx map for remapping _boltz_to_omm.
        # openmm_atom_order in AllAtomTopology is relative to the full PDB
        # (protein + ligand) inventory, but this Context is protein-only.
        protein_omm_keys: list[tuple[str, int, str]] = []
        for atom in topology.atoms():
            chain_id = atom.residue.chain.id or "A"
            resseq = int(atom.residue.id)
            name = str(atom.name).strip().upper()
            protein_omm_keys.append((chain_id, resseq, name))
        self._protein_omm_key_to_idx: dict[tuple[str, int, str], int] = {
            k: i for i, k in enumerate(protein_omm_keys)
        }
        self._boltz_to_omm_remapped = False

        if self._config.max_minimize_steps > 0:
            mm.LocalEnergyMinimizer.minimize(
                context, maxIterations=self._config.max_minimize_steps
            )

        return context, n_atoms, heavy_mask, heavy_z

    # ------------------------------------------------------------------
    # Context lifecycle and position updates
    # ------------------------------------------------------------------

    def _position_cache_warm(self) -> bool:
        return (
            self._cached_topology is not None
            and self._cached_heavy_indices is not None
            and self._cached_h_offsets is not None
            and self._cached_h_parent_map is not None
        )

    def _clear_openmm_context(self) -> None:
        """Drop OpenMM Context and position caches (topology metadata from Boltz is kept)."""
        if self._context is not None:
            try:
                del self._context
            except Exception:
                pass
            self._context = None
        self._cached_topology = None
        self._cached_heavy_indices = None
        self._cached_h_parent_map = None
        self._cached_h_offsets = None
        self._cached_positions_nm = None
        self._context_needs_position_reset = False
        self._bridge = None
        self._h_placer = None
        self._all_atom_remap = None

    def _coords_to_setup_pdb(self, positions_angstrom: np.ndarray) -> str:
        """PDB string for one-time OpenMM system construction (not used per scoring call)."""
        return boltz_coords_to_pdb_string(self._topo, self._n_struct, positions_angstrom)

    def _ensure_openmm_context_from_coords(
        self, positions_angstrom: np.ndarray, ff: Any
    ) -> None:
        """Build Context from coords if needed; otherwise update positions in place."""
        if self._context is None or not self._position_cache_warm():
            if self._context is not None:
                logger.warning(
                    "AmoebaImplicitOpenMMTeacher: inconsistent Context/cache; rebuilding."
                )
                self._clear_openmm_context()
            if self._all_atom_mode and self._aa_topo is not None:
                # Extract heavy-atom positions from the interleaved all-atom input
                # before building the setup PDB.  boltz_coords_to_pdb_string
                # expects heavy-only rows; feeding all-atom rows would corrupt
                # atom identity / sequence and cause OpenMM addHydrogens to fail.
                heavy_mask = self._aa_topo.heavy_atom_mask
                n_input = len(positions_angstrom)
                n_mask = len(heavy_mask)
                if n_input >= n_mask:
                    heavy_positions = positions_angstrom[heavy_mask]
                else:
                    heavy_positions = positions_angstrom[heavy_mask[:n_input]]
                pdb_string = self._coords_to_setup_pdb(heavy_positions)
            else:
                pdb_string = self._coords_to_setup_pdb(positions_angstrom)
            self._context, self._n_total_atoms, self._heavy_atom_mask, self._expected_heavy_z = (
                self._build_context(pdb_string, ff)
            )
            # Inject the caller's coords (including NN-predicted H) instead of
            # relying on addHydrogens-placed geometry from the PDB build step.
            self._update_positions_from_array(positions_angstrom)
            return
        self._update_positions_from_array(positions_angstrom)

    def _ensure_all_atom_boltz_mapping(self, positions_angstrom: np.ndarray) -> None:
        """Build Boltz all-atom slot → OpenMM index map (once)."""
        if not self._all_atom_mode or self._boltz_to_omm is not None:
            return
        from tps_cofolding.io.all_atom_topology import build_all_atom_topology

        self._ensure_topo()
        self._aa_topo = build_all_atom_topology(self._topo)
        self._boltz_to_omm = self._aa_topo.openmm_atom_order
        self._n_boltz_protein_all = self._aa_topo.n_all

    def _update_positions_from_array(self, positions_angstrom: np.ndarray) -> None:
        """Inject coords into the OpenMM Context (heavy+H placement or all-atom direct)."""
        import openmm as mm  # noqa: PLC0415
        import openmm.unit as unit  # noqa: PLC0415

        from tps_cofolding.physics.openmm.boltz_pdb import sanitize_coords_for_pdb  # noqa: PLC0415

        positions_angstrom = sanitize_coords_for_pdb(
            positions_angstrom, n_struct=positions_angstrom.shape[0]
        ).astype(np.float64, copy=False)

        if self._all_atom_mode:
            self._ensure_all_atom_boltz_mapping(positions_angstrom)
            assert self._boltz_to_omm is not None
            # Remap _boltz_to_omm from full-topology indices to protein-only
            # Context indices (needed for holo systems where ligand chains were
            # stripped during _build_context).
            if (
                not self._boltz_to_omm_remapped
                and self._aa_topo is not None
                and hasattr(self, "_protein_omm_key_to_idx")
            ):
                aa_keys = self._aa_topo.atom_keys
                remapped = np.full_like(self._boltz_to_omm, -1)
                for i, key in enumerate(aa_keys):
                    if i < len(remapped):
                        remapped[i] = self._protein_omm_key_to_idx.get(key, -1)
                self._boltz_to_omm = remapped
                self._boltz_to_omm_remapped = True
            if (
                self._aa_topo is not None
                and not getattr(self, "_boltz_omm_mapping_validated", False)
            ):
                from tps_cofolding.physics.openmm.boltz_omm_mapping import (  # noqa: PLC0415
                    validate_boltz_to_omm_mapping,
                )

                validate_boltz_to_omm_mapping(
                    teacher_label="AmoebaImplicitOpenMMTeacher",
                    atom_keys=self._aa_topo.atom_keys,
                    boltz_to_omm=self._boltz_to_omm,
                )
                self._boltz_omm_mapping_validated = True
            n_all = self._n_total_atoms
            all_positions_nm = np.zeros((n_all, 3), dtype=np.float64)
            boltz_all = positions_angstrom[: self._n_boltz_protein_all].astype(
                np.float64, copy=False,
            )
            for boltz_i, omm_i in enumerate(self._boltz_to_omm):
                if omm_i >= 0 and boltz_i < boltz_all.shape[0]:
                    all_positions_nm[int(omm_i)] = boltz_all[boltz_i] / 10.0
            pos_quantity = [mm.Vec3(x, y, z) for x, y, z in all_positions_nm] * unit.nanometers
            self._context.setPositions(pos_quantity)
            if self._config.max_minimize_steps > 0:
                mm.LocalEnergyMinimizer.minimize(
                    self._context, maxIterations=self._config.max_minimize_steps
                )
            return

        protein_positions_nm = (
            positions_angstrom[self._protein_heavy_mask_boltz].astype(np.float64, copy=False)
            / 10.0
        )

        n_all = self._n_total_atoms
        all_positions_nm = np.zeros((n_all, 3), dtype=np.float64)
        heavy_idx = self._cached_heavy_indices
        assert heavy_idx is not None
        n_copy = min(len(protein_positions_nm), len(heavy_idx))
        all_positions_nm[heavy_idx[:n_copy]] = protein_positions_nm[:n_copy]

        assert self._cached_h_parent_map is not None
        assert self._cached_h_offsets is not None
        for i, (h_idx, parent_idx) in enumerate(self._cached_h_parent_map):
            if h_idx < n_all and parent_idx < n_all:
                all_positions_nm[h_idx] = all_positions_nm[parent_idx] + self._cached_h_offsets[i]

        pos_quantity = [mm.Vec3(x, y, z) for x, y, z in all_positions_nm] * unit.nanometers
        self._context.setPositions(pos_quantity)

        if self._config.max_minimize_steps > 0:
            mm.LocalEnergyMinimizer.minimize(
                self._context, maxIterations=self._config.max_minimize_steps
            )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def _ensure_protein_heavy_mask(self, n_total_heavy: int) -> np.ndarray:
        if not hasattr(self, "_protein_heavy_mask_boltz"):
            if self._all_atom_mode and self._aa_topo is not None:
                # All-atom mode: input contains interleaved heavy+H atoms.
                # Build a mask that is True for protein HEAVY atoms and False for
                # H atoms and ligand heavy atoms.  This is used by _compute_inner
                # to extract the protein heavy-Z subset for OpenMM Z-order
                # verification and for diagnostics.  (Force scattering in
                # all_atom_mode uses _boltz_to_omm, not this mask.)
                heavy_atom_mask = self._aa_topo.heavy_atom_mask
                n_avail = min(n_total_heavy, len(heavy_atom_mask))
                protein_mask = np.zeros(n_total_heavy, dtype=bool)
                protein_mask[:n_avail] = heavy_atom_mask[:n_avail]
                # Zero out heavy-atom slots belonging to non-protein chains (ligands).
                self._ensure_topo()
                heavy_to_all = self._aa_topo.heavy_to_all_index
                for ch in self._topo.chains:
                    if int(ch["mol_type"]) != 0:
                        h_start = int(ch["atom_idx"])
                        h_end = h_start + int(ch["atom_num"])
                        for hi in range(h_start, min(h_end, len(heavy_to_all))):
                            ai = int(heavy_to_all[hi])
                            if 0 <= ai < n_total_heavy:
                                protein_mask[ai] = False
            else:
                # Heavy-only mode: input is heavy atoms only; mask protein chains.
                protein_mask = np.ones(n_total_heavy, dtype=bool)
                for ch in self._topo.chains:
                    if int(ch["mol_type"]) != 0:
                        start = int(ch["atom_idx"])
                        end = min(start + int(ch["atom_num"]), n_total_heavy)
                        protein_mask[start:end] = False
            self._protein_heavy_mask_boltz = protein_mask
        return self._protein_heavy_mask_boltz

    def compute(
        self,
        positions_angstrom: np.ndarray,
        atomic_numbers: np.ndarray,
        *,
        total_charge: int | None = None,  # accepted for Protocol compat; not used
        total_spin: int | None = None,    # accepted for Protocol compat; not used
    ) -> tuple[float, np.ndarray, dict[str, Any]]:
        """Return (energy_ev, forces_ev_per_ang, info).

        Parameters
        ----------
        positions_angstrom:
            Shape ``(N, 3)`` in Å.  In heavy-only mode, N = number of heavy
            atoms (padded zeros stripped by callers).  In all-atom mode
            (``all_atom_mode=True``), N = total interleaved heavy + H atoms
            in Boltz all-atom ordering.
        atomic_numbers:
            Shape ``(N,)`` (used only for Z-order verification on first build;
            OpenMM uses residue names from the PDB for element typing).
        """
        self._n_calls += 1

        if not self._setup_complete:
            # Setup has not completed yet.  Let any exception propagate as
            # fatal so the caller sees ImportError / platform errors
            # immediately rather than silently receiving zero gradients.
            return self._compute_inner(positions_angstrom, atomic_numbers)

        # SIGALRM-based timeout guards against OpenMM hanging indefinitely on
        # pathological geometries (addHydrogens or dipole iteration stalls).
        # SIGALRM is Unix-only but interrupts C extensions at the next Python
        # checkpoint, unlike thread-based approaches that cannot cancel threads.
        # Any exception (including timeout) propagates to the caller.
        timeout_s = self._config.per_call_timeout_s
        return run_with_sigalarm(
            lambda: self._compute_inner(positions_angstrom, atomic_numbers),
            timeout_s,
        )

    def compute_force_only(
        self,
        positions_angstrom: np.ndarray,
        atomic_numbers: np.ndarray,
        *,
        total_charge: int | None = None,
        total_spin: int | None = None,
    ) -> np.ndarray:
        """Return forces (eV/Å) without detailed energy breakdown.

        Delegates to :meth:`compute` and discards the energy and info dict.
        Used by the Adjoint MoE gate to evaluate the FF Boltzmann score
        s_M = −β ∇U without logging overhead.
        """
        _, forces, _ = self.compute(
            positions_angstrom,
            atomic_numbers,
            total_charge=total_charge,
            total_spin=total_spin,
        )
        return forces

    def compute_force_only_torch(
        self,
        x0_hat: torch.Tensor,
        atomic_numbers: np.ndarray | torch.Tensor | None = None,
        *,
        total_charge: int | None = None,
        total_spin: int | None = None,
        device: torch.device | None = None,
    ) -> torch.Tensor:
        """Torch-native AMOEBA force path, using the CUDA bridge when enabled."""
        del total_charge, total_spin
        if x0_hat.ndim != 3 or x0_hat.shape[-1] != 3:
            raise ValueError(f"x0_hat must have shape (B, N, 3), got {tuple(x0_hat.shape)}")

        target_device = torch.device(device) if device is not None else x0_hat.device
        if target_device.type != "cuda" or not self._config.use_cuda_bridge:
            return self._compute_force_only_torch_host(
                x0_hat,
                atomic_numbers,
                device=target_device,
            )
        if self._config.platform != "CUDA":
            raise ValueError("AMOEBA CUDA bridge requires AmoebaOpenMMConfig(platform='CUDA').")
        if x0_hat.device != target_device:
            x0_hat = x0_hat.to(target_device)
        if self._config.all_atom_mode:
            n_real = self._n_boltz_protein_all if self._n_boltz_protein_all > 0 else x0_hat.shape[1]
            ref_all_atom = x0_hat[0, :n_real].detach().float().cpu().numpy()
            self._ensure_cuda_bridge_setup(ref_all_atom, atomic_numbers, target_device)
            # Lazily build the GPU remap after _boltz_to_omm is finalised by
            # _update_positions_from_array (which runs inside _ensure_cuda_bridge_setup).
            if self._all_atom_remap is None and self._boltz_to_omm is not None and self._cached_positions_nm is not None:
                from tps_cofolding.physics.openmm.all_atom_bridge_remap import AllAtomBridgeRemap  # noqa: PLC0415
                ref_pos_angstrom = self._cached_positions_nm.astype(np.float32) * 10.0
                self._all_atom_remap = AllAtomBridgeRemap(
                    self._boltz_to_omm,
                    ref_pos_angstrom,
                    target_device,
                )
            if self._all_atom_remap is not None and self._bridge is not None:
                return self._compute_force_only_torch_all_atom_bridge(
                    x0_hat, n_real, target_device
                )
            # Bridge unavailable (use_cuda_bridge=False was already handled by the outer
            # guard; this path covers edge cases such as context re-build after clear).
            return self._compute_force_only_torch_host(
                x0_hat, atomic_numbers, device=target_device
            )
        if self._config.openmm_device_index is None:
            self._config = replace(
                self._config,
                openmm_device_index=resolve_cuda_device_index(target_device),
            )

        n_real = (
            int(atomic_numbers.shape[-1])
            if torch.is_tensor(atomic_numbers)
            else len(atomic_numbers) if atomic_numbers is not None else x0_hat.shape[1]
        )
        self._ensure_cuda_bridge_setup(
            x0_hat[0, :n_real].detach().float().cpu().numpy(),
            atomic_numbers,
            target_device,
        )
        assert self._h_placer is not None
        assert self._heavy_indices_tensor is not None
        assert self._protein_heavy_indices_tensor is not None

        protein_heavy = x0_hat.index_select(1, self._protein_heavy_indices_tensor)
        all_atom = self._h_placer.place(protein_heavy)
        if not all_atom.is_contiguous():
            all_atom = all_atom.contiguous()
        batch_size = all_atom.shape[0]
        n_scored_heavy = self._heavy_indices_tensor.numel()
        if torch.cuda.is_available():
            torch.cuda.synchronize()  # drain PyTorch async queue before OpenMM uses the primary ctx
        forces_protein = x0_hat.new_empty((batch_size, n_scored_heavy, 3))
        for i in range(batch_size):
            forces_all = self._bridge.evaluate(all_atom[i])
            forces_protein[i] = forces_all.index_select(
                0, self._heavy_indices_tensor
            ).to(dtype=x0_hat.dtype, copy=False)
        out_real = x0_hat.new_zeros((x0_hat.shape[0], n_real, 3))
        out_real[:, self._protein_heavy_indices_tensor, :] = forces_protein
        return scatter_heavy_forces(out_real, n_padded=x0_hat.shape[1])

    def _ensure_cuda_bridge_setup(
        self,
        reference_coords_angstrom: np.ndarray,
        atomic_numbers: np.ndarray | torch.Tensor | None,
        device: torch.device,
    ) -> None:
        self._ensure_topo()
        ligand_smiles = self._ensure_ligand_smiles()
        if not hasattr(self, "_ff") or self._ff is None:
            self._ff = self._make_force_field(ligand_smiles)

        protein_mask = self._ensure_protein_heavy_mask(len(reference_coords_angstrom))
        if self._context is None:
            self._ensure_openmm_context_from_coords(reference_coords_angstrom, self._ff)
            self._setup_complete = True

        assert self._expected_heavy_z is not None
        if not self._expected_heavy_z_checked:
            input_z = None
            if atomic_numbers is not None:
                input_z_arr = (
                    atomic_numbers.detach().cpu().numpy()
                    if torch.is_tensor(atomic_numbers)
                    else np.asarray(atomic_numbers)
                )
                input_z = np.asarray(input_z_arr, dtype=np.int64)[: len(protein_mask)][protein_mask]
            validate_heavy_atom_order(
                input_z,
                self._expected_heavy_z,
                backend_name="AmoebaImplicitOpenMMTeacher",
            )
            self._expected_heavy_z_checked = True

        if self._bridge is None:
            assert self._cached_positions_nm is not None
            assert self._cached_all_z is not None
            assert self._heavy_atom_mask is not None
            if self._all_atom_mode:
                self._bridge = build_cuda_bridge(
                    self._context, groups=self._config.force_group_mask,
                )
                return
            self._h_placer = CachedHydrogenPlacer.from_openmm(
                self._cached_positions_nm,
                self._cached_all_z,
                self._heavy_atom_mask,
                device=device,
            )
            self._heavy_indices_tensor = torch.as_tensor(
                np.flatnonzero(self._heavy_atom_mask),
                dtype=torch.long,
                device=device,
            )
            self._protein_heavy_indices_tensor = torch.as_tensor(
                np.flatnonzero(protein_mask),
                dtype=torch.long,
                device=device,
            )
            self._bridge = build_cuda_bridge(self._context, groups=self._config.force_group_mask)

    def _compute_force_only_torch_all_atom_bridge(
        self,
        x0_hat: torch.Tensor,
        n_real: int,
        device: torch.device,
    ) -> torch.Tensor:
        """All-atom CUDA bridge force path — no CPU round-trips.

        Replaces ``_compute_force_only_torch_host`` for all-atom mode
        when ``use_cuda_bridge=True`` and the bridge + remap are ready.

        Per batch item:
        1. GPU-remap Boltz all-atom coords → OMM atom ordering (Å).
        2. ``bridge.evaluate`` → forces in eV/Å on GPU.
        3. GPU-remap OMM forces → padded Boltz tensor.
        """
        assert self._all_atom_remap is not None
        assert self._bridge is not None
        batch_size = x0_hat.shape[0]
        n_padded = x0_hat.shape[1]
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        evaluate_batch = getattr(self._bridge, "evaluate_batch", None)
        if callable(evaluate_batch):
            omm_coords = self._all_atom_remap.boltz_coords_batch_to_omm_angstrom(
                x0_hat[:, :n_real],
            )
            forces_omm = evaluate_batch(omm_coords.contiguous())
            return self._all_atom_remap.omm_forces_batch_to_boltz(
                forces_omm,
                n_padded,
            ).to(dtype=x0_hat.dtype)
        force_parts: list[torch.Tensor] = []
        for i in range(batch_size):
            omm_coords = self._all_atom_remap.boltz_coords_to_omm_angstrom(
                x0_hat[i, :n_real],
            )
            forces_omm = self._bridge.evaluate(omm_coords.contiguous())
            force_parts.append(
                self._all_atom_remap.omm_forces_to_boltz(forces_omm, n_padded).to(
                    dtype=x0_hat.dtype,
                )
            )
        return torch.stack(force_parts, dim=0)

    def _compute_force_only_torch_host(
        self,
        x0_hat: torch.Tensor,
        atomic_numbers: np.ndarray | torch.Tensor | None,
        *,
        device: torch.device,
    ) -> torch.Tensor:
        target_device = torch.device(device)
        n_real = (
            int(atomic_numbers.shape[-1])
            if torch.is_tensor(atomic_numbers)
            else len(atomic_numbers) if atomic_numbers is not None else x0_hat.shape[1]
        )
        z_np = (
            atomic_numbers.detach().cpu().numpy()
            if torch.is_tensor(atomic_numbers)
            else np.asarray(atomic_numbers, dtype=np.int64)
        )
        if x0_hat.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize()
        x_np = x0_hat.detach().float().cpu().numpy()
        batch_size = x0_hat.shape[0]
        forces_np = np.zeros((batch_size, n_real, 3), dtype=np.float64)
        for i in range(batch_size):
            forces_np[i] = self.compute_force_only(
                x_np[i, :n_real],
                z_np[:n_real],
            )
        forces = torch.as_tensor(forces_np, dtype=x0_hat.dtype, device=target_device)
        return scatter_heavy_forces(forces, n_padded=x0_hat.shape[1])

    def _compute_inner(
        self,
        positions_angstrom: np.ndarray,
        atomic_numbers: np.ndarray,
    ) -> tuple[float, np.ndarray, dict[str, Any]]:
        import openmm.unit as unit  # noqa: PLC0415

        # Validate input dimensions before touching OpenMM
        if len(positions_angstrom) != len(atomic_numbers):
            raise ValueError(
                f"positions_angstrom has {len(positions_angstrom)} atoms but "
                f"atomic_numbers has {len(atomic_numbers)}; they must match."
            )

        self._ensure_topo()
        ligand_smiles = self._ensure_ligand_smiles()

        # Lazy-init force field (once per teacher instance)
        if not hasattr(self, "_ff") or self._ff is None:
            self._ff = self._make_force_field(ligand_smiles)

        # ---------------------------------------------------------------
        # Protein-only mask in Boltz heavy-atom space.
        # AMOEBA and GAFF are type-system incompatible (AmoebaBondGenerator
        # requires AMOEBA atom types for every atom, which GAFF-typed ligand
        # atoms don't have).  We compute AMOEBA energy/forces for protein
        # chains only and zero-fill the returned force array for ligand atoms.
        # ---------------------------------------------------------------
        self._ensure_protein_heavy_mask(len(positions_angstrom))

        # Positions for protein-only AMOEBA context
        protein_positions = positions_angstrom[self._protein_heavy_mask_boltz]
        protein_atomic_numbers = atomic_numbers[self._protein_heavy_mask_boltz]

        first_build = self._context is None
        self._ensure_openmm_context_from_coords(positions_angstrom, self._ff)
        if first_build:
            self._setup_complete = True
            _verify_heavy_z_order(protein_atomic_numbers, self._expected_heavy_z)

        state = self._context.getState(getEnergy=True, getForces=True)
        # Reset consecutive failure counter on successful evaluation
        self._tracker.record_success()
        e_kjmol = float(state.getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole))
        f_kjmol_nm = np.array(
            state.getForces(asNumpy=True).value_in_unit(
                unit.kilojoules_per_mole / unit.nanometer
            ),
            dtype=np.float64,
        )  # shape (n_total_atoms_in_omm, 3) — protein + H only

        e_ev = e_kjmol * _KJMOL_TO_EV

        # Extract forces for protein heavy atoms, convert units.
        # OpenMM getForces() returns −∇E (ASE sign convention); no flip needed.
        assert self._heavy_atom_mask is not None
        if self._all_atom_mode and self._boltz_to_omm is not None:
            f_omm = f_kjmol_nm * _KJMOL_PER_NM_TO_EV_PER_ANG
            n_total_heavy = positions_angstrom.shape[0]
            f_full_ev_ang = np.zeros((n_total_heavy, 3), dtype=np.float64)
            boltz_protein = np.zeros((self._n_boltz_protein_all, 3), dtype=np.float64)
            for boltz_i, omm_i in enumerate(self._boltz_to_omm):
                if omm_i >= 0 and boltz_i < boltz_protein.shape[0]:
                    boltz_protein[boltz_i] = f_omm[int(omm_i)]
            n_protein_all = min(self._n_boltz_protein_all, f_full_ev_ang.shape[0])
            f_full_ev_ang[:n_protein_all] = boltz_protein[:n_protein_all]
        else:
            f_protein_ev_ang = f_kjmol_nm[self._heavy_atom_mask] * _KJMOL_PER_NM_TO_EV_PER_ANG
            n_total_heavy = positions_angstrom.shape[0]
            f_full_ev_ang = np.zeros((n_total_heavy, 3), dtype=np.float64)
            f_full_ev_ang[self._protein_heavy_mask_boltz] = f_protein_ev_ang

        n_protein_heavy = int(self._protein_heavy_mask_boltz.sum())
        info: dict[str, Any] = {
            "E_amoeba_gk_ev": e_ev,
            "n_total_atoms": self._n_total_atoms,
            "n_heavy_atoms": int(n_total_heavy),
            "n_protein_heavy": n_protein_heavy,
            "n_ligand_heavy": int((~self._protein_heavy_mask_boltz).sum()),
            "all_atom_mode": self._all_atom_mode,
        }
        return e_ev, f_full_ev_ang, info

    def teardown(self) -> None:
        """Release the cached OpenMM Context (frees GPU / CPU memory)."""
        self._clear_openmm_context()
        if hasattr(self, "_ff"):
            self._ff = None
        self._consecutive_failures = 0
        logger.debug("AmoebaImplicitOpenMMTeacher: Context released.")

    def stats(self) -> dict[str, Any]:
        return {
            "n_calls": self._n_calls,
            "n_failures": self._n_failures,
            "platform": self._config.platform,
        }

    def compute_batch(
        self,
        positions_list: list[np.ndarray],
        atomic_numbers_list: list[np.ndarray],
        *,
        total_charge: int | None = None,
        total_spin: int | None = None,
    ) -> tuple[list[float], list[np.ndarray], list[dict[str, Any]]]:
        """Evaluate energy and forces for multiple structures, reusing the cached Context.

        Avoids repeated GPU-CPU sync and Python overhead by looping over
        ``context.setPositions`` + ``getState`` in a tight loop.
        """
        energies: list[float] = []
        forces: list[np.ndarray] = []
        infos: list[dict[str, Any]] = []
        for pos, z in zip(positions_list, atomic_numbers_list, strict=True):
            e, f, info = self.compute(
                pos, z, total_charge=total_charge, total_spin=total_spin
            )
            energies.append(e)
            forces.append(f)
            infos.append(info)
        return energies, forces, infos

    def release_cuda(self) -> None:
        """Destroy the OpenMM Context to free CUDA memory, keeping cached topology.

        The Context will be lazily rebuilt on the next ``compute`` call using the
        cached topology.  Useful for releasing VRAM between scoring windows when
        sharing a GPU with Boltz-2.
        """
        if self._context is not None:
            self._clear_openmm_context()
            logger.debug(
                "AmoebaImplicitOpenMMTeacher: CUDA Context released (rebuilt on next compute)."
            )


# ---------------------------------------------------------------------------
# Atom-order verification helper
# ---------------------------------------------------------------------------

def _verify_heavy_z_order(
    input_z: np.ndarray,
    topology_z: np.ndarray,
) -> None:
    """Raise if the input ``atomic_numbers`` disagree with the OpenMM topology.

    A mismatch means ``boltz_coords_to_pdb_string`` produced atoms in a
    different order than the Boltz coordinate tensor, which would cause forces
    to be mapped to the wrong atoms — a silent corruption of the training signal.
    """
    input_arr = np.asarray(input_z, dtype=np.int64)
    if not np.array_equal(input_arr, topology_z):
        raise ValueError(
            "AmoebaImplicitOpenMMTeacher: heavy-atom Z ordering mismatch.\n"
            f"  Input atomic_numbers : {input_arr.tolist()}\n"
            f"  OpenMM topology Z    : {topology_z.tolist()}\n"
            "Forces would be mapped to wrong atoms. Check topo_npz / mol_dir."
        )
