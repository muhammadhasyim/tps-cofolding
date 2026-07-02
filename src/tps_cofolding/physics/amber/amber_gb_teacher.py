"""AMBER+GB teacher using OpenMM CUDA kernels with an optional CUDA bridge."""

from __future__ import annotations

import logging
from dataclasses import replace
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from tps_cofolding.physics.amber.amber_config import AmberGBConfig
from tps_cofolding.physics.amber.amber_system import (
    AmberGBSystemBundle,
    build_amber_gb_system_from_all_atom_inventory,
    build_amber_gb_system_from_boltz,
)
from tps_cofolding.physics.amber.gpu_hydrogen import CachedHydrogenPlacer
from tps_cofolding.physics.openmm.cuda_bridge_runtime import (
    build_cuda_bridge,
    build_cuda_bridges_per_group,
    resolve_cuda_device_index,
    scatter_heavy_forces,
    validate_heavy_atom_order,
)
from tps_cofolding.physics.openmm.batch_scoring import (
    AmberBridgeBatchScorer,
    ReplicatedBridgeBatchScorer,
)
from tps_cofolding.physics.openmm.resilience import OpenMMFailureTracker, run_with_sigalarm
from tps_cofolding.utils.device_transfer import tensor_to_cpu_numpy

logger = logging.getLogger(__name__)

_BONDED_TERM_NAMES = frozenset({"bond", "angle", "torsion"})

# kJ/mol/nm  →  eV/Å  (CODATA 2018)
_KJMOL_PER_NM_TO_EV_PER_ANG = 1.0 / (96.4853321233100184 * 10.0)


class AmberGBCudaTeacher:
    """AMBER+GB energy teacher backed by OpenMM CUDA force kernels.

    Two operating modes
    -------------------
    **Heavy-atom mode** (default, ``all_atom_mode=False``)
        Input shape ``(B, N_heavy, 3)``.  A ``CachedHydrogenPlacer`` adds H at
        each call before calling OpenMM.  Forces are returned on heavy slots only
        (H-atom forces are implicit).  The CUDA bridge fast path is available.

    **All-atom mode** (``all_atom_mode=True``, ``boltz_all_atom: true``)
        Input shape ``(B, N_all, 3)`` with interleaved heavy + H children in
        Boltz ordering.  The caller must inject a pre-built ``AllAtomTopology``
        via :meth:`set_all_atom_topology` before the first scoring call (the
        runner does this automatically).  Forces are returned on all Boltz slots
        including H.  The CUDA bridge *is* used in this mode when
        ``use_cuda_bridge=True`` via
        :class:`~tps_cofolding.physics.openmm.all_atom_bridge_remap.AllAtomBridgeRemap`
        for GPU-resident coordinate/force remapping (host path when bridge
        is disabled).

    Resilience
    ----------
    - Per-call SIGALRM timeout (``config.per_call_timeout_s``) guards host-path
      OpenMM calls against indefinite stalls.
    - ``config.max_consecutive_failures`` is retained for YAML compatibility only;
      teachers do not invalidate contexts on scoring failures today.
    - Evaluation failures propagate as exceptions; callers must handle them.
    - Fatal setup errors (``ImportError``, wrong platform) propagate before the
      first successful ``_ensure_setup``; they are not silently swallowed.
    """

    def __init__(
        self,
        topo_npz: Path | str,
        mol_dir: Path | str | Sequence[Path | str] | None = None,
        config: AmberGBConfig | None = None,
    ) -> None:
        self._topo_npz = Path(topo_npz)
        self._mol_dir = mol_dir
        self._config = config or AmberGBConfig()
        self._bundle: AmberGBSystemBundle | None = None
        self._h_placer: CachedHydrogenPlacer | None = None
        self._bridge: Any | None = None
        self._heavy_indices: torch.Tensor | None = None
        self._heavy_z: np.ndarray | None = None
        self._heavy_z_checked = False
        # All-atom GPU remap (built lazily after setup + _boltz_to_omm are ready).
        self._all_atom_remap: Any | None = None
        self._bridge_batch_scorer: AmberBridgeBatchScorer | None = None
        self._cached_ref_coords_np: np.ndarray | None = None
        self._setup_reference_coords_np: np.ndarray | None = None

        # Per-term force-group decomposition: one CUDA bridge + batch scorer per
        # coarse Amber term (bond/angle/torsion/nonbond/gb).  Built lazily so the
        # default total-force path is unaffected when terms are never requested.
        self._term_bridges: dict[str, Any] | None = None
        self._term_scorers: dict[str, AmberBridgeBatchScorer] | None = None
        self._replicated_term_scorers: dict[int, dict[str, ReplicatedBridgeBatchScorer]] | None = None
        # Tier-2 per-atom bonded energy decomposition (bond/angle/torsion), built
        # lazily from the OpenMM system once the context + Boltz->OMM map exist.
        self._bonded_cache: Any | None = None
        # Tier-2 per-atom NonbondedForce 1-4/exception energy (added to the
        # nonbond bucket so its per-atom sum matches the OpenMM group scalar).
        self._exception_cache: Any | None = None

        # All-atom state
        self._aa_topo: Any | None = None          # AllAtomTopology (injected by runner)
        self._boltz_to_omm: np.ndarray | None = None   # boltz slot → OMM atom index
        self._ref_positions_omm_nm: np.ndarray | None = None  # OMM-ordered reference coords (nm)
        self._n_boltz_all: int = 0                 # len(aa_topo.atom_keys) when injected

        # Resilience tracking (shared pattern with AmoebaImplicitOpenMMTeacher)
        self._tracker = OpenMMFailureTracker()

    # ------------------------------------------------------------------
    # All-atom topology injection
    # ------------------------------------------------------------------

    def set_all_atom_topology(self, aa_topo: Any) -> None:
        """Inject the pre-built Boltz→OpenMM atom map from the bundle.

        Must be called before the first scoring call in all-atom mode.  The map
        is deferred until the AMBER context exists (``_ensure_setup`` runs on the
        first call), so it is safe to call this at construction time.
        """
        self._aa_topo = aa_topo
        self._n_boltz_all = len(aa_topo.atom_keys)
        # Map will be built in _ensure_all_atom_boltz_mapping once bundle exists.
        self._boltz_to_omm = None

    def set_setup_reference_coords(self, coords_angstrom: np.ndarray) -> None:
        """Native X_1* (or other physical reference) for one-time OpenMM context build."""
        self._setup_reference_coords_np = np.asarray(
            coords_angstrom, dtype=np.float64,
        )

    def _ensure_all_atom_boltz_mapping(self) -> None:
        """Build (or re-use) the Boltz→OMM index array from the AMBER topology."""
        if self._boltz_to_omm is not None:
            return
        if self._aa_topo is None:
            raise RuntimeError(
                "AmberGBCudaTeacher all_atom_mode=True but set_all_atom_topology() "
                "was never called.  The runner must inject the AllAtomTopology from "
                "bundle.all_atom_topology before the first scoring call."
            )
        assert self._bundle is not None

        omm_key_to_idx: dict[tuple[str, int, str], int] = {}
        for atom in self._bundle.topology.atoms():
            chain_id = atom.residue.chain.id or "A"
            resseq = int(atom.residue.id)
            name = str(atom.name).strip().upper()
            omm_key_to_idx[(chain_id, resseq, name)] = atom.index

        n_boltz = self._n_boltz_all
        boltz_to_omm = np.full(n_boltz, -1, dtype=np.int64)
        for i, key in enumerate(self._aa_topo.atom_keys):
            mapped = omm_key_to_idx.get(key, -1)
            boltz_to_omm[i] = mapped

        self._boltz_to_omm = boltz_to_omm

        # Store reference OMM positions (nm) so OMM-only atoms (e.g. OXT) keep
        # valid positions even though they are not diffused.
        self._ref_positions_omm_nm = self._bundle.positions_nm.copy()

        n_mapped = int((boltz_to_omm >= 0).sum())
        logger.debug(
            "AmberGBCudaTeacher all-atom Boltz→OMM map: %d/%d Boltz slots mapped.",
            n_mapped, n_boltz,
        )
        from tps_cofolding.physics.openmm.boltz_omm_mapping import (  # noqa: PLC0415
            validate_boltz_to_omm_mapping,
        )

        validate_boltz_to_omm_mapping(
            teacher_label="AmberGBCudaTeacher",
            atom_keys=self._aa_topo.atom_keys,
            boltz_to_omm=boltz_to_omm,
        )

    # ------------------------------------------------------------------
    # All-atom coordinate / force helpers (vectorized)
    # ------------------------------------------------------------------

    def _boltz_coords_to_omm_positions(
        self,
        boltz_coords_angstrom: np.ndarray,
    ) -> np.ndarray:
        """Return OMM-ordered positions (nm) with Boltz coords inserted.

        Uses vectorized NumPy scatter — O(n) with no Python loop.
        Non-finite input coordinates raise ``ValueError`` before any OpenMM call.
        """
        from tps_cofolding.physics.openmm.boltz_pdb import sanitize_coords_for_pdb  # noqa: PLC0415

        assert self._boltz_to_omm is not None
        assert self._ref_positions_omm_nm is not None

        boltz_coords_angstrom = sanitize_coords_for_pdb(
            boltz_coords_angstrom, n_struct=boltz_coords_angstrom.shape[0]
        ).astype(np.float64, copy=False)

        positions_nm = self._ref_positions_omm_nm.copy()
        n_boltz = min(len(boltz_coords_angstrom), self._n_boltz_all)
        b2o = self._boltz_to_omm[:n_boltz]
        valid = b2o >= 0
        omm_indices = b2o[valid]
        positions_nm[omm_indices] = boltz_coords_angstrom[:n_boltz][valid] / 10.0  # Å → nm
        return positions_nm

    def _omm_forces_to_boltz(
        self,
        forces_omm: np.ndarray,
        n_padded: int,
    ) -> np.ndarray:
        """Return Boltz-ordered forces (eV/Å) for all ``n_padded`` slots.

        Uses vectorized NumPy gather — O(n) with no Python loop.
        """
        assert self._boltz_to_omm is not None
        f_boltz = np.zeros((n_padded, 3), dtype=np.float64)
        n_boltz = min(self._n_boltz_all, n_padded)
        b2o = self._boltz_to_omm[:n_boltz]
        valid = (b2o >= 0) & (b2o < forces_omm.shape[0])
        boltz_indices = np.flatnonzero(valid)
        omm_indices = b2o[boltz_indices]
        f_boltz[boltz_indices] = forces_omm[omm_indices] * _KJMOL_PER_NM_TO_EV_PER_ANG
        return f_boltz

    # ------------------------------------------------------------------
    # Context lifecycle
    # ------------------------------------------------------------------

    def _invalidate_context(self) -> None:
        """Drop the OpenMM bundle and all derived state; keep topology metadata.

        After invalidation the teacher is in the same state as after
        ``__init__`` but with ``_aa_topo`` and ``_n_boltz_all`` intact so it
        can rebuild on the next call without requiring another
        ``set_all_atom_topology`` injection.
        """
        if self._bundle is not None:
            try:
                del self._bundle
            except Exception:  # noqa: BLE001
                pass
            self._bundle = None
        self._bridge = None
        self._bridge_batch_scorer = None
        self._term_bridges = None
        self._term_scorers = None
        self._replicated_term_scorers = None
        self._bonded_cache = None
        self._exception_cache = None
        self._cached_ref_coords_np = None
        self._all_atom_remap = None
        self._h_placer = None
        self._heavy_indices = None
        self._heavy_z = None
        self._heavy_z_checked = False
        self._boltz_to_omm = None
        self._ref_positions_omm_nm = None

    def release_cuda(self) -> None:
        """Destroy the OpenMM context to free CUDA memory; rebuild lazily on next score.

        Keeps ``_aa_topo`` and ``_n_boltz_all`` so the teacher can reconstruct
        without another ``set_all_atom_topology`` call.  Used by rollout code
        that releases teacher VRAM between Boltz-2 inference windows.
        """
        if self._bundle is not None:
            self._invalidate_context()
            logger.debug("AmberGBCudaTeacher: context released (rebuilt on next compute).")

    def teardown(self) -> None:
        """Full teardown — release all state including topology metadata (terminal)."""
        self._invalidate_context()
        self._aa_topo = None
        self._n_boltz_all = 0

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def _ensure_setup(
        self,
        *,
        device: torch.device,
        reference_coords_angstrom: np.ndarray | None = None,
    ) -> None:
        if self._bundle is not None:
            return
        if self._config.cuda_device_index is None and device.type == "cuda":
            self._config = replace(
                self._config,
                cuda_device_index=resolve_cuda_device_index(device),
            )

        if self._config.all_atom_mode and self._aa_topo is None:
            raise RuntimeError(
                "AmberGBCudaTeacher all_atom_mode=True requires AllAtomTopology; "
                "call set_all_atom_topology() before the first scoring call."
            )

        build_coords = reference_coords_angstrom
        if self._setup_reference_coords_np is not None:
            n_use = self._n_boltz_all or len(self._setup_reference_coords_np)
            build_coords = self._setup_reference_coords_np[:n_use]
        elif (
            self._config.all_atom_mode
            and self._aa_topo is not None
            and reference_coords_angstrom is not None
        ):
            n_all = self._n_boltz_all or len(reference_coords_angstrom)
            build_coords = reference_coords_angstrom[:n_all]
        elif (
            not self._config.all_atom_mode
            and self._aa_topo is not None
            and reference_coords_angstrom is not None
        ):
            heavy_mask = self._aa_topo.heavy_atom_mask
            n_input = len(reference_coords_angstrom)
            n_mask = len(heavy_mask)
            if n_input >= n_mask:
                build_coords = reference_coords_angstrom[heavy_mask]
            else:
                build_coords = reference_coords_angstrom[heavy_mask[:n_input]]

        def _do_build() -> AmberGBSystemBundle:
            if self._config.all_atom_mode and self._aa_topo is not None:
                if build_coords is None:
                    raise ValueError(
                        "all-atom Amber setup requires reference coordinates."
                    )
                try:
                    return build_amber_gb_system_from_all_atom_inventory(
                        self._aa_topo,
                        self._topo_npz,
                        self._mol_dir,
                        self._config,
                        reference_coords_angstrom=build_coords,
                    )
                except Exception as exc:
                    heavy_mask = self._aa_topo.heavy_atom_mask
                    heavy_coords = np.asarray(build_coords, dtype=np.float64)[heavy_mask]
                    logger.warning(
                        "All-atom inventory Amber build failed (%s); falling back to "
                        "heavy-native addHydrogens topology (coords from native X_1*).",
                        exc,
                    )
                    return build_amber_gb_system_from_boltz(
                        self._topo_npz,
                        self._mol_dir,
                        self._config,
                        reference_coords_angstrom=heavy_coords,
                    )
            ligand_h_names = None
            if self._aa_topo is not None:
                from tps_cofolding.io.all_atom_topology import _residue_name_by_chain_resseq
                from tps_cofolding.io.ligand_h_inventory import (
                    ligand_h_names_by_parent_from_topology,
                )
                from tps_cofolding.physics.openmm.boltz_pdb import load_boltz_topo

                topo, _ = load_boltz_topo(self._topo_npz)
                residue_names = _residue_name_by_chain_resseq(topo)
                ligand_h_names = ligand_h_names_by_parent_from_topology(
                    self._aa_topo,
                    residue_names,
                )
            return build_amber_gb_system_from_boltz(
                self._topo_npz,
                self._mol_dir,
                self._config,
                reference_coords_angstrom=build_coords,
                ligand_h_names_by_parent=ligand_h_names,
            )

        bundle = run_with_sigalarm(_do_build, self._config.per_call_timeout_s)
        self._bundle = bundle
        if not self._config.all_atom_mode:
            self._h_placer = CachedHydrogenPlacer.from_openmm(
                bundle.positions_nm,
                bundle.all_z,
                bundle.heavy_mask,
                device=device,
            )
            self._heavy_indices = torch.as_tensor(
                np.flatnonzero(bundle.heavy_mask),
                dtype=torch.long,
                device=device,
            )
        self._heavy_z = bundle.heavy_z
        if self._config.use_cuda_bridge:
            self._bridge = build_cuda_bridge(bundle.context, groups=self._config.force_group_mask)
            # Build one bridge per coarse force term (bond/angle/torsion/nonbond/gb)
            # so per-term forces can be evaluated independently for the physics
            # representation builder.  Scorers are built lazily once the all-atom
            # remap exists (see _ensure_term_scorers).
            if bundle.force_group_map:
                self._term_bridges = build_cuda_bridges_per_group(
                    bundle.context, bundle.force_group_map
                )
        logger.info(
            "AmberGBCudaTeacher ready: atoms=%d heavy=%d ff=%s gb=%s bridge=%s all_atom=%s",
            int(bundle.all_z.shape[0]),
            int(bundle.heavy_mask.sum()),
            self._config.ff_name,
            self._config.gb_model,
            self._bridge is not None,
            self._config.all_atom_mode,
        )
        if self._config.all_atom_mode:
            self._ensure_all_atom_boltz_mapping()
            if self._aa_topo is not None:
                from tps_cofolding.physics.openmm.boltz_pdb import (  # noqa: PLC0415
                    log_frozen_ligand_hydrogens,
                )

                log_frozen_ligand_hydrogens(
                    bundle.topology,
                    boltz_atom_keys=frozenset(self._aa_topo.atom_keys),
                    target_label=str(self._topo_npz),
                )
            # Re-inject the caller's full all-atom coords (including NN-predicted H)
            # instead of the addHydrogens geometry used during context construction.
            if reference_coords_angstrom is not None and self._boltz_to_omm is not None:
                positions_nm = self._boltz_coords_to_omm_positions(
                    reference_coords_angstrom[: self._n_boltz_all]
                )
                import openmm.unit as unit  # noqa: PLC0415
                import openmm as mm  # noqa: PLC0415
                vecs = [
                    mm.Vec3(float(x), float(y), float(z))
                    for x, y, z in positions_nm.astype(np.float64)
                ]
                bundle.context.setPositions(vecs * unit.nanometers)
        self._tracker.setup_complete = True

    def _check_heavy_z(self, atomic_numbers: np.ndarray | torch.Tensor | None) -> None:
        if self._heavy_z_checked or atomic_numbers is None or self._heavy_z is None:
            return
        validate_heavy_atom_order(
            atomic_numbers,
            self._heavy_z,
            backend_name="AmberGBCudaTeacher",
        )
        self._heavy_z_checked = True

    # ------------------------------------------------------------------
    # Force evaluation — all-atom path
    # ------------------------------------------------------------------

    def _compute_all_atom_force_numpy_omm_ordered(
        self,
        positions_nm: np.ndarray,
    ) -> np.ndarray:
        """Evaluate AMBER+GB with OMM-ordered positions (nm); return forces (kJ/mol/nm)."""
        import openmm as mm  # noqa: PLC0415
        import openmm.unit as unit  # noqa: PLC0415

        if self._bundle is None:
            raise RuntimeError("Teacher has not been initialized")
        vecs = [
            mm.Vec3(float(x), float(y), float(z))
            for x, y, z in positions_nm.astype(np.float64)
        ]
        self._bundle.context.setPositions(vecs * unit.nanometers)
        state = self._bundle.context.getState(getForces=True)
        return np.asarray(
            state.getForces(asNumpy=True).value_in_unit(
                unit.kilojoules_per_mole / unit.nanometer
            ),
            dtype=np.float64,
        )

    # ------------------------------------------------------------------
    # Force evaluation — heavy-atom path (original)
    # ------------------------------------------------------------------

    def _compute_all_atom_force_numpy(self, all_atom_angstrom: np.ndarray) -> np.ndarray:
        import openmm as mm  # noqa: PLC0415
        import openmm.unit as unit  # noqa: PLC0415

        if self._bundle is None:
            raise RuntimeError("Teacher has not been initialized")
        vecs = [
            mm.Vec3(*(np.asarray(xyz, dtype=float) * 0.1))
            for xyz in np.asarray(all_atom_angstrom, dtype=np.float64)
        ]
        self._bundle.context.setPositions(vecs * unit.nanometers)
        state = self._bundle.context.getState(getForces=True)
        f = np.asarray(
            state.getForces(asNumpy=True).value_in_unit(
                unit.kilojoules_per_mole / unit.nanometer
            ),
            dtype=np.float32,
        )
        return f / (96.4853321233100184 * 10.0)

    # ------------------------------------------------------------------
    # Internal per-item scoring helpers
    # ------------------------------------------------------------------

    def _score_one_all_atom_numpy(self, coords_angstrom: np.ndarray, n_padded: int) -> np.ndarray:
        """Score one all-atom structure on the host path; return (n_padded, 3) forces eV/Å."""
        positions_nm = self._boltz_coords_to_omm_positions(coords_angstrom)

        def _eval() -> np.ndarray:
            return self._compute_all_atom_force_numpy_omm_ordered(positions_nm)

        forces_omm = run_with_sigalarm(_eval, self._config.per_call_timeout_s)
        return self._omm_forces_to_boltz(forces_omm, n_padded)

    def _score_one_heavy_numpy(self, all_atom_angstrom: np.ndarray) -> np.ndarray:
        """Score one heavy+H structure on the host path; return raw OMM-shaped forces eV/Å."""
        def _eval() -> np.ndarray:
            return self._compute_all_atom_force_numpy(all_atom_angstrom)

        return run_with_sigalarm(_eval, self._config.per_call_timeout_s)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def compute_force_only_torch(
        self,
        x0_hat: torch.Tensor,
        atomic_numbers: np.ndarray | torch.Tensor | None = None,
        *,
        total_charge: int | None = None,
        total_spin: int | None = None,
        device: torch.device | None = None,
    ) -> torch.Tensor:
        """Return AMBER+GB forces for a padded torch coordinate batch.

        Exceptions propagate on both setup failures and per-geometry scoring
        failures.  SIGALRM timeout applies to the host-path scoring; the CUDA
        bridge path is not interruptible via SIGALRM.
        """
        del total_charge, total_spin
        if x0_hat.ndim != 3 or x0_hat.shape[-1] != 3:
            raise ValueError(f"x0_hat must have shape (B, N, 3), got {tuple(x0_hat.shape)}")
        target_device = torch.device(device) if device is not None else x0_hat.device
        if target_device.type != "cuda":
            raise ValueError("AmberGBCudaTeacher.compute_force_only_torch requires a CUDA device")
        if x0_hat.device != target_device:
            x0_hat = x0_hat.to(target_device)

        self._tracker.n_calls += 1

        if self._config.all_atom_mode:
            return self._compute_force_only_torch_all_atom(x0_hat, target_device)

        # --- Heavy-atom path ---
        n_real = (
            int(atomic_numbers.shape[-1])
            if torch.is_tensor(atomic_numbers)
            else len(atomic_numbers) if atomic_numbers is not None else x0_hat.shape[1]
        )
        ref = self._reference_coords_numpy(x0_hat, n_real)

        if not self._tracker.setup_complete:
            # Fatal on setup failure
            self._ensure_setup(device=target_device, reference_coords_angstrom=ref)
        else:
            try:
                self._ensure_setup(device=target_device, reference_coords_angstrom=ref)
            except Exception as exc:
                # Context was invalidated and rebuild failed — still fatal
                raise RuntimeError(
                    f"AmberGBCudaTeacher: context rebuild failed: {exc}"
                ) from exc

        self._check_heavy_z(atomic_numbers)
        assert self._h_placer is not None
        assert self._heavy_indices is not None

        n_heavy = self._h_placer.n_heavy
        heavy = x0_hat[:, :n_heavy, :]
        all_atom = self._h_placer.place(heavy)
        B = all_atom.shape[0]
        N_padded = x0_hat.shape[1]

        if self._bridge is None:
            return self._compute_force_only_torch_host_heavy(
                all_atom, N_padded, target_device
            )

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        force_parts: list[torch.Tensor] = []
        for i in range(B):
            forces_all = self._bridge.evaluate(all_atom[i].contiguous())
            force_parts.append(
                forces_all.index_select(0, self._heavy_indices).to(dtype=x0_hat.dtype)
            )
            self._tracker.record_success()
        forces_heavy = torch.stack(force_parts, dim=0)
        return scatter_heavy_forces(forces_heavy, n_padded=N_padded)

    def _compute_force_only_torch_all_atom(
        self,
        x0_hat: torch.Tensor,
        target_device: torch.device,
    ) -> torch.Tensor:
        """All-atom branch: accept interleaved H+heavy coords, return forces on all slots.

        Uses the CUDA bridge when ``use_cuda_bridge=True`` (GPU-resident remap,
        no CPU round-trips).  Uses the host NumPy path when the bridge is
        disabled.  All failures propagate as exceptions.
        """
        n_all = self._n_boltz_all if self._n_boltz_all > 0 else x0_hat.shape[1]
        ref = self._reference_coords_numpy(x0_hat, n_all)

        if not self._tracker.setup_complete:
            # Fatal on first-time setup failure
            self._ensure_setup(device=target_device, reference_coords_angstrom=ref)
        else:
            try:
                self._ensure_setup(device=target_device, reference_coords_angstrom=ref)
            except Exception as exc:
                raise RuntimeError(
                    f"AmberGBCudaTeacher: all-atom context rebuild failed: {exc}"
                ) from exc

        assert self._boltz_to_omm is not None

        # Lazily build the GPU remap after _boltz_to_omm and _ref_positions_omm_nm
        # are finalised by _ensure_all_atom_boltz_mapping (runs inside _ensure_setup).
        if (
            self._all_atom_remap is None
            and self._bridge is not None
            and self._ref_positions_omm_nm is not None
        ):
            from tps_cofolding.physics.openmm.all_atom_bridge_remap import AllAtomBridgeRemap  # noqa: PLC0415
            ref_pos_angstrom = (self._ref_positions_omm_nm * 10.0).astype(np.float32)
            self._all_atom_remap = AllAtomBridgeRemap(
                self._boltz_to_omm,
                ref_pos_angstrom,
                target_device,
            )

        if self._all_atom_remap is not None and self._bridge is not None:
            return self._compute_force_only_torch_all_atom_bridge(
                x0_hat, n_all, target_device
            )

        # CPU host path (bridge disabled or not yet initialised).
        B, N_padded, _ = x0_hat.shape
        # Single synchronising GPU->CPU transfer via the shared helper. The
        # explicit .float() previously here is equivalent to the helper's
        # float32 cast, so values are bit-for-bit identical.
        x_cpu = tensor_to_cpu_numpy(x0_hat, dtype=np.float32)

        force_tensors: list[torch.Tensor] = []
        for i in range(B):
            coords_angstrom = x_cpu[i, :n_all, :]
            f_boltz = self._score_one_all_atom_numpy(coords_angstrom, N_padded)
            self._tracker.record_success()
            force_tensors.append(
                torch.as_tensor(f_boltz, dtype=x0_hat.dtype, device=target_device)
            )
        return torch.stack(force_tensors, dim=0)

    def _reference_coords_numpy(
        self,
        x0_hat: torch.Tensor,
        n_real: int,
    ) -> np.ndarray:
        """Return reference coords for setup, preferring injected native X_1*."""
        if self._setup_reference_coords_np is not None:
            n_use = min(n_real, len(self._setup_reference_coords_np))
            return self._setup_reference_coords_np[:n_use]
        if self._cached_ref_coords_np is not None:
            return self._cached_ref_coords_np
        ref = tensor_to_cpu_numpy(x0_hat[0, :n_real], dtype=np.float64)
        self._cached_ref_coords_np = ref
        return ref

    def _ensure_all_atom_bridge_scorer(self, target_device: torch.device) -> AmberBridgeBatchScorer:
        if self._bridge_batch_scorer is not None:
            return self._bridge_batch_scorer
        assert self._all_atom_remap is not None
        assert self._bridge is not None
        self._bridge_batch_scorer = AmberBridgeBatchScorer(
            remap=self._all_atom_remap,
            bridge=self._bridge,
            on_success=self._tracker.record_success,
        )
        return self._bridge_batch_scorer

    # ------------------------------------------------------------------
    # Per-term force decomposition (force-group bridges)
    # ------------------------------------------------------------------

    def _ensure_all_atom_remap(self, target_device: torch.device) -> None:
        """Build the GPU Boltz<->OMM remap if missing (all-atom + bridge mode)."""
        if (
            self._all_atom_remap is None
            and self._bridge is not None
            and self._ref_positions_omm_nm is not None
            and self._boltz_to_omm is not None
        ):
            from tps_cofolding.physics.openmm.all_atom_bridge_remap import (  # noqa: PLC0415
                AllAtomBridgeRemap,
            )

            ref_pos_angstrom = (self._ref_positions_omm_nm * 10.0).astype(np.float32)
            self._all_atom_remap = AllAtomBridgeRemap(
                self._boltz_to_omm,
                ref_pos_angstrom,
                target_device,
            )

    def _ensure_term_scorers(self) -> dict[str, AmberBridgeBatchScorer] | None:
        """Build one batch scorer per force term, sharing the all-atom remap."""
        if self._term_bridges is None or self._all_atom_remap is None:
            return None
        if self._term_scorers is None:
            self._term_scorers = {
                name: AmberBridgeBatchScorer(
                    remap=self._all_atom_remap,
                    bridge=bridge,
                    on_success=self._tracker.record_success,
                )
                for name, bridge in self._term_bridges.items()
            }
        return self._term_scorers

    def _ensure_replicated_term_scorers(
        self,
        batch_size: int,
    ) -> dict[str, ReplicatedBridgeBatchScorer]:
        """Build replicated super-system scorers for ``nonbond``/``gb`` at fixed ``B``."""
        if self._bundle is None or self._all_atom_remap is None:
            raise RuntimeError(
                "Replicated bridge requires a built AMBER bundle and all-atom remap."
            )
        if self._replicated_term_scorers is None:
            self._replicated_term_scorers = {}
        cached = self._replicated_term_scorers.get(batch_size)
        if cached is not None:
            return cached

        from tps_cofolding.physics.amber.replicated_system import (  # noqa: PLC0415
            build_replicated_amber_system,
        )
        from tps_cofolding.physics.openmm.cuda_bridge_runtime import (  # noqa: PLC0415
            build_cuda_bridges_per_group,
        )

        rep = build_replicated_amber_system(
            self._bundle,
            self._config,
            batch_size,
            spatial_offset_angstrom=self._config.replicated_spatial_offset_angstrom,
        )
        rep_bridges = build_cuda_bridges_per_group(
            rep.bundle.context,
            rep.bundle.force_group_map or {},
        )
        scorers: dict[str, ReplicatedBridgeBatchScorer] = {}
        for name in ("nonbond", "gb"):
            bridge = rep_bridges.get(name)
            if bridge is None:
                continue
            scorers[name] = ReplicatedBridgeBatchScorer(
                remap=self._all_atom_remap,
                bridge=bridge,
                n_atoms_per_replica=rep.n_atoms_per_replica,
                spatial_offset_angstrom=rep.spatial_offset_angstrom,
                on_success=self._tracker.record_success,
            )
        self._replicated_term_scorers[batch_size] = scorers
        return scorers

    def _bridge_scorers_for_batch(
        self,
        batch_size: int,
        serial_scorers: dict[str, AmberBridgeBatchScorer],
    ) -> dict[str, AmberBridgeBatchScorer]:
        """Return bridge scorers, substituting replicated super-system paths when enabled."""
        bridge = {
            name: scorer
            for name, scorer in serial_scorers.items()
            if name not in _BONDED_TERM_NAMES
        }
        if (
            not self._config.use_replicated_bridge
            or batch_size <= 1
            or not bridge
        ):
            return bridge
        try:
            rep_scorers = self._ensure_replicated_term_scorers(batch_size)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Replicated bridge unavailable for batch_size=%d (%s); "
                "falling back to serial bridge.",
                batch_size,
                exc,
            )
            return bridge
        out = dict(bridge)
        for name, scorer in rep_scorers.items():
            out[name] = scorer
        return out

    def static_atom_params(self) -> dict[str, np.ndarray] | None:
        """Return static per-atom (charge, sigma, epsilon) in Boltz ordering.

        ``None`` when the bundle is not built or the system has no NonbondedForce.
        Length matches the Boltz all-atom width in all-atom mode (zeros for slots
        with no OMM counterpart) or the heavy-atom count in heavy mode.
        """
        if self._bundle is None or self._bundle.atom_charges is None:
            return None
        q = self._bundle.atom_charges
        s = self._bundle.atom_sigmas
        e = self._bundle.atom_epsilons
        if self._config.all_atom_mode and self._boltz_to_omm is not None:
            n = self._n_boltz_all
            out_q = np.zeros(n, dtype=np.float32)
            out_s = np.zeros(n, dtype=np.float32)
            out_e = np.zeros(n, dtype=np.float32)
            b2o = self._boltz_to_omm[:n]
            valid = (b2o >= 0) & (b2o < len(q))
            boltz_idx = np.flatnonzero(valid)
            omm_idx = b2o[boltz_idx]
            out_q[boltz_idx] = q[omm_idx]
            out_s[boltz_idx] = s[omm_idx]
            out_e[boltz_idx] = e[omm_idx]
            return {"charge": out_q, "sigma": out_s, "epsilon": out_e}
        # Heavy-atom mode: return parameters for heavy slots only.
        hm = self._bundle.heavy_mask
        return {"charge": q[hm], "sigma": s[hm], "epsilon": e[hm]}

    def compute_force_terms_torch(
        self,
        x0_hat: torch.Tensor,
        *,
        device: torch.device | None = None,
    ) -> dict[str, torch.Tensor]:
        """Return per-term AMBER+GB forces for a padded torch coordinate batch.

        Output maps each coarse term (subset of bond/angle/torsion/nonbond/gb,
        whichever are present in the system) to a ``(B, N, 3)`` force tensor in
        eV/Å on ``device``.  Padded slots are zero.  Requires the CUDA bridge and
        force-group decomposition (built at setup); raises otherwise.
        """
        if x0_hat.ndim != 3 or x0_hat.shape[-1] != 3:
            raise ValueError(f"x0_hat must have shape (B, N, 3), got {tuple(x0_hat.shape)}")
        target_device = torch.device(device) if device is not None else x0_hat.device
        if target_device.type != "cuda":
            raise ValueError(
                "AmberGBCudaTeacher.compute_force_terms_torch requires a CUDA device"
            )
        if x0_hat.device != target_device:
            x0_hat = x0_hat.to(target_device)

        self._tracker.n_calls += 1

        if not self._config.all_atom_mode:
            raise NotImplementedError(
                "compute_force_terms_torch currently supports all_atom_mode=True only."
            )

        n_all = self._n_boltz_all if self._n_boltz_all > 0 else x0_hat.shape[1]
        ref = self._reference_coords_numpy(x0_hat, n_all)
        if not self._tracker.setup_complete:
            self._ensure_setup(device=target_device, reference_coords_angstrom=ref)
        else:
            try:
                self._ensure_setup(device=target_device, reference_coords_angstrom=ref)
            except Exception as exc:  # noqa: BLE001
                raise RuntimeError(
                    f"AmberGBCudaTeacher: all-atom context rebuild failed: {exc}"
                ) from exc

        self._ensure_all_atom_remap(target_device)
        scorers = self._ensure_term_scorers()
        if scorers is None:
            raise RuntimeError(
                "compute_force_terms_torch requires use_cuda_bridge=True and a "
                "force-group decomposition (bundle.force_group_map). Got bridge="
                f"{self._bridge is not None}, term_bridges="
                f"{self._term_bridges is not None}, remap="
                f"{self._all_atom_remap is not None}."
            )

        n_padded = x0_hat.shape[1]
        bonded_forces = self.compute_bonded_forces_torch(
            x0_hat, device=target_device
        )
        bridge_scorers = self._bridge_scorers_for_batch(
            x0_hat.shape[0], scorers
        )
        if not bridge_scorers:
            return bonded_forces
        bridge_forces = self._score_term_forces_parallel(
            bridge_scorers,
            x0_hat,
            n_all=n_all,
            n_padded=n_padded,
        )
        return {**bonded_forces, **bridge_forces}

    def _score_term_forces_parallel(
        self,
        scorers: dict[str, AmberBridgeBatchScorer],
        x0_hat: torch.Tensor,
        *,
        n_all: int,
        n_padded: int,
    ) -> dict[str, torch.Tensor]:
        """Evaluate per-term bridge forces; parallelize independent groups on CUDA."""
        batch_size = x0_hat.shape[0]
        device = x0_hat.device
        dtype = x0_hat.dtype
        if device.type != "cuda" or batch_size <= 1 or len(scorers) <= 1:
            out: dict[str, torch.Tensor] = {}
            for name, scorer in scorers.items():
                forces = scorer.score_batch(
                    x0_hat, n_all=n_all, n_padded=n_padded, dtype=dtype
                )
                out[name] = forces.clone()
            return out

        out = {}
        streams = [torch.cuda.Stream(device=device) for _ in scorers]
        current = torch.cuda.current_stream(device)
        for (name, scorer), stream in zip(scorers.items(), streams):
            with torch.cuda.stream(stream):
                forces = scorer.score_batch(
                    x0_hat, n_all=n_all, n_padded=n_padded, dtype=dtype
                )
                out[name] = forces.clone()
        for stream in streams:
            current.wait_stream(stream)
        return out

    def _add_nonbond_exception_energy(
        self,
        out: dict[str, torch.Tensor],
        x0_hat: torch.Tensor,
        device: torch.device,
    ) -> None:
        """Add Tier-2 1-4 exception energy into the nonbond per-atom bucket."""
        if "nonbond" not in out:
            return
        exc_cache = self._ensure_exception_cache(device)
        if exc_cache is None or exc_cache.exc_i.numel() == 0:
            return
        from tps_cofolding.physics.amber.bonded_energy import (  # noqa: PLC0415
            nonbonded_exception_energy_torch,
        )

        exc_e = nonbonded_exception_energy_torch(exc_cache, x0_hat)
        nb = out["nonbond"]
        if exc_e.shape[1] != nb.shape[1]:
            fixed = nb.new_zeros(nb.shape)
            width = min(exc_e.shape[1], nb.shape[1])
            fixed[:, :width] = exc_e[:, :width]
            exc_e = fixed
        out["nonbond"] = nb + exc_e

    def compute_physics_terms_torch(
        self,
        x0_hat: torch.Tensor,
        *,
        energy_per_atom_mode: str = "all",
        device: torch.device | None = None,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """Return per-term forces and per-atom energies in one pass.

        For ``nonbond``/``gb`` with ``energy_per_atom_mode='all'``, uses a single
        fused bridge call per group (``evaluate_batch_with_atom_energy``) instead
        of separate force + energy bridge round-trips.  Bonded terms use Tier-2
        torch forces and per-atom energies (no OpenMM bridge).
        """
        if energy_per_atom_mode not in ("bonded_only", "all"):
            raise ValueError(
                "energy_per_atom_mode must be 'bonded_only' or 'all', got "
                f"{energy_per_atom_mode!r}"
            )
        if x0_hat.ndim != 3 or x0_hat.shape[-1] != 3:
            raise ValueError(f"x0_hat must have shape (B, N, 3), got {tuple(x0_hat.shape)}")
        target_device = torch.device(device) if device is not None else x0_hat.device
        if target_device.type != "cuda":
            raise ValueError(
                "AmberGBCudaTeacher.compute_physics_terms_torch requires a CUDA device"
            )
        if x0_hat.device != target_device:
            x0_hat = x0_hat.to(target_device)

        self._tracker.n_calls += 1
        if not self._config.all_atom_mode:
            raise NotImplementedError(
                "compute_physics_terms_torch currently supports all_atom_mode=True only."
            )

        n_all = self._n_boltz_all if self._n_boltz_all > 0 else x0_hat.shape[1]
        ref = self._reference_coords_numpy(x0_hat, n_all)
        if not self._tracker.setup_complete:
            self._ensure_setup(device=target_device, reference_coords_angstrom=ref)
        else:
            try:
                self._ensure_setup(device=target_device, reference_coords_angstrom=ref)
            except Exception as exc:  # noqa: BLE001
                raise RuntimeError(
                    f"AmberGBCudaTeacher: all-atom context rebuild failed: {exc}"
                ) from exc

        self._ensure_all_atom_remap(target_device)
        scorers = self._ensure_term_scorers()
        if scorers is None:
            raise RuntimeError(
                "compute_physics_terms_torch requires use_cuda_bridge=True and a "
                "force-group decomposition."
            )

        n_padded = x0_hat.shape[1]
        dtype = x0_hat.dtype
        energies = self.compute_bonded_energies_torch(x0_hat, device=target_device)
        forces = self.compute_bonded_forces_torch(x0_hat, device=target_device)
        bridge_scorers = self._bridge_scorers_for_batch(
            x0_hat.shape[0], scorers
        )
        use_fused = energy_per_atom_mode == "all"

        if use_fused and len(bridge_scorers) > 1 and x0_hat.shape[0] > 1:
            streams = [torch.cuda.Stream(device=target_device) for _ in bridge_scorers]
            current = torch.cuda.current_stream(target_device)
            for (name, scorer), stream in zip(bridge_scorers.items(), streams):
                with torch.cuda.stream(stream):
                    if name in ("nonbond", "gb") and hasattr(
                        scorer, "score_batch_forces_and_atom_energy"
                    ):
                        f, e = scorer.score_batch_forces_and_atom_energy(
                            x0_hat, n_all=n_all, n_padded=n_padded, dtype=dtype
                        )
                        forces[name] = f.clone()
                        energies[name] = e.clone()
                    else:
                        forces[name] = scorer.score_batch(
                            x0_hat, n_all=n_all, n_padded=n_padded, dtype=dtype
                        ).clone()
            for stream in streams:
                current.wait_stream(stream)
        else:
            for name, scorer in bridge_scorers.items():
                if (
                    use_fused
                    and name in ("nonbond", "gb")
                    and hasattr(scorer, "score_batch_forces_and_atom_energy")
                ):
                    f, e = scorer.score_batch_forces_and_atom_energy(
                        x0_hat, n_all=n_all, n_padded=n_padded, dtype=dtype
                    )
                    forces[name] = f.clone()
                    energies[name] = e.clone()
                else:
                    forces[name] = scorer.score_batch(
                        x0_hat, n_all=n_all, n_padded=n_padded, dtype=dtype
                    ).clone()

        if use_fused:
            self._add_nonbond_exception_energy(energies, x0_hat, target_device)
        return forces, energies

    def _ensure_bonded_cache(self, device: torch.device) -> Any | None:
        """Build (once) the Tier-2 bonded interaction cache from the OpenMM system."""
        if self._bonded_cache is not None:
            return self._bonded_cache
        if self._bundle is None or self._boltz_to_omm is None:
            return None
        from tps_cofolding.physics.amber.bonded_energy import (  # noqa: PLC0415
            build_bonded_interaction_cache,
        )

        system = self._bundle.context.getSystem()
        n_boltz = self._n_boltz_all if self._n_boltz_all > 0 else len(self._boltz_to_omm)
        self._bonded_cache = build_bonded_interaction_cache(
            system, self._boltz_to_omm, n_boltz, device
        )
        return self._bonded_cache

    def _ensure_exception_cache(self, device: torch.device) -> Any | None:
        """Build (once) the NonbondedForce 1-4/exception cache from the system."""
        if self._exception_cache is not None:
            return self._exception_cache
        if self._bundle is None or self._boltz_to_omm is None:
            return None
        from tps_cofolding.physics.amber.bonded_energy import (  # noqa: PLC0415
            build_nonbonded_exception_cache,
        )

        system = self._bundle.context.getSystem()
        n_boltz = self._n_boltz_all if self._n_boltz_all > 0 else len(self._boltz_to_omm)
        self._exception_cache = build_nonbonded_exception_cache(
            system, self._boltz_to_omm, n_boltz, device
        )
        return self._exception_cache

    def compute_bonded_energies_torch(
        self,
        x0_hat: torch.Tensor,
        *,
        device: torch.device | None = None,
    ) -> dict[str, torch.Tensor]:
        """Return per-atom bond/angle/torsion energies (eV) for a coord batch.

        Tier-2 path: the bonded energy is a sum of local interactions, so it is
        recomputed in torch from cached force-field parameters and split equally
        among each interaction's atoms.  Returns ``{}`` if the system/cache is
        unavailable.  Padded slots are zero; nonbonded/GB terms are not included
        (they require the OpenMM CUDA per-atom energy fork).
        """
        if x0_hat.ndim != 3 or x0_hat.shape[-1] != 3:
            raise ValueError(f"x0_hat must have shape (B, N, 3), got {tuple(x0_hat.shape)}")
        target_device = torch.device(device) if device is not None else x0_hat.device
        if x0_hat.device != target_device:
            x0_hat = x0_hat.to(target_device)
        cache = self._ensure_bonded_cache(target_device)
        if cache is None:
            return {}
        from tps_cofolding.physics.amber.bonded_energy import (  # noqa: PLC0415
            bonded_energy_torch,
        )

        return bonded_energy_torch(cache, x0_hat)

    def compute_bonded_forces_torch(
        self,
        x0_hat: torch.Tensor,
        *,
        device: torch.device | None = None,
    ) -> dict[str, torch.Tensor]:
        """Return per-term bond/angle/torsion forces (eV/Å) via Tier-2 torch path."""
        if x0_hat.ndim != 3 or x0_hat.shape[-1] != 3:
            raise ValueError(f"x0_hat must have shape (B, N, 3), got {tuple(x0_hat.shape)}")
        target_device = torch.device(device) if device is not None else x0_hat.device
        if x0_hat.device != target_device:
            x0_hat = x0_hat.to(target_device)
        cache = self._ensure_bonded_cache(target_device)
        if cache is None:
            return {}
        from tps_cofolding.physics.amber.bonded_energy import (  # noqa: PLC0415
            bonded_forces_torch,
        )

        return bonded_forces_torch(cache, x0_hat)

    def compute_per_atom_energies_torch(
        self,
        x0_hat: torch.Tensor,
        *,
        energy_per_atom_mode: str = "bonded_only",
        device: torch.device | None = None,
    ) -> dict[str, torch.Tensor]:
        """Return per-atom energies (eV) per coarse term for a coord batch.

        ``bonded_only``
            Tier-2 path only: per-atom ``bond``/``angle``/``torsion`` energies
            recomputed in torch (see :meth:`compute_bonded_energies_torch`).
        ``all``
            Additionally the Tier-3 ``nonbond``/``gb`` per-atom energies read back
            from the OpenMM CUDA per-atom energy fork via the per-term bridges
            (``evaluate_*_with_atom_energy``).

        Output maps each available term to a ``(B, N)`` energy tensor in eV on the
        target device; padded slots are zero and unavailable terms are omitted
        (matching the masking convention consumed by ``build_amber_physics_graph``).
        """
        if energy_per_atom_mode not in ("bonded_only", "all"):
            raise ValueError(
                "energy_per_atom_mode must be 'bonded_only' or 'all', got "
                f"{energy_per_atom_mode!r}"
            )
        target_device = torch.device(device) if device is not None else x0_hat.device
        if x0_hat.device != target_device:
            x0_hat = x0_hat.to(target_device)

        if energy_per_atom_mode == "bonded_only":
            return self.compute_bonded_energies_torch(x0_hat, device=target_device)

        # Tier-3: nonbond/gb per-atom energies require the CUDA bridge + per-group
        # force decomposition.  Mirror the setup guards used by force scoring.
        if target_device.type != "cuda":
            raise ValueError(
                "compute_per_atom_energies_torch(mode='all') requires a CUDA device"
            )
        if not self._config.all_atom_mode:
            raise NotImplementedError(
                "compute_per_atom_energies_torch currently supports all_atom_mode=True only."
            )
        # Build the OpenMM context/mapping FIRST so the Tier-2 bonded cache (which
        # needs the system + Boltz->OMM map) can be constructed; otherwise the
        # bonded terms silently drop out on the first call.
        n_all = self._n_boltz_all if self._n_boltz_all > 0 else x0_hat.shape[1]
        ref = self._reference_coords_numpy(x0_hat, n_all)
        self._ensure_setup(device=target_device, reference_coords_angstrom=ref)
        self._ensure_all_atom_remap(target_device)

        out = self.compute_bonded_energies_torch(x0_hat, device=target_device)
        scorers = self._ensure_term_scorers()
        if scorers is None:
            # No per-group bridges available: leave nonbond/gb masked (omitted).
            return out

        n_padded = x0_hat.shape[1]
        for name in ("nonbond", "gb"):
            scorer = scorers.get(name)
            if scorer is None:
                continue
            energies = scorer.score_batch_atom_energy(
                x0_hat, n_all=n_all, n_padded=n_padded, dtype=x0_hat.dtype
            )
            out[name] = energies.clone()

        self._add_nonbond_exception_energy(out, x0_hat, target_device)
        return out

    def _compute_force_only_torch_all_atom_bridge(
        self,
        x0_hat: torch.Tensor,
        n_all: int,
        device: torch.device,
    ) -> torch.Tensor:
        """GPU bridge scoring path for all-atom AMBER — no CPU round-trips."""
        scorer = self._ensure_all_atom_bridge_scorer(device)
        return scorer.score_batch(
            x0_hat,
            n_all=n_all,
            n_padded=x0_hat.shape[1],
            dtype=x0_hat.dtype,
        )

    def _compute_force_only_torch_host_heavy(
        self,
        all_atom: torch.Tensor,
        n_padded: int,
        device: torch.device,
    ) -> torch.Tensor:
        """Host API path used when the bridge is disabled (heavy-atom mode)."""
        assert self._heavy_indices is not None
        forces: list[torch.Tensor] = []
        for i in range(all_atom.shape[0]):
            coords = all_atom[i].detach().cpu().numpy()
            f_np = self._score_one_heavy_numpy(coords)
            self._tracker.record_success()
            forces.append(torch.as_tensor(f_np, dtype=all_atom.dtype, device=device))
        forces_all = torch.stack(forces, dim=0)
        forces_heavy = forces_all.index_select(1, self._heavy_indices)
        return scatter_heavy_forces(forces_heavy, n_padded=n_padded)

    def compute_force_only(
        self,
        positions_angstrom: np.ndarray,
        atomic_numbers: np.ndarray,
        *,
        total_charge: int | None = None,
        total_spin: int | None = None,
    ) -> np.ndarray:
        """NumPy EnergyTeacher host path for single-structure callers.

        In all-atom mode, ``positions_angstrom`` must be ``(N_all, 3)`` in Boltz
        ordering (interleaved heavy + H).  Returns forces on all Boltz slots.
        In heavy-atom mode, input is ``(N_heavy, 3)`` and forces are on heavy
        slots only.

        SIGALRM timeout (``config.per_call_timeout_s``) guards this call.
        Exceptions propagate — callers must not assume zero-force returns.
        """
        del total_charge, total_spin
        self._tracker.n_calls += 1
        pos = np.asarray(positions_angstrom, dtype=np.float32)
        cuda_dev = torch.device("cuda", self._config.cuda_device_index or 0)

        if self._config.all_atom_mode:
            if not self._tracker.setup_complete:
                self._ensure_setup(device=cuda_dev, reference_coords_angstrom=pos)
            else:
                try:
                    self._ensure_setup(device=cuda_dev, reference_coords_angstrom=pos)
                except Exception as exc:
                    raise RuntimeError(
                        f"AmberGBCudaTeacher: context rebuild failed: {exc}"
                    ) from exc
            assert self._boltz_to_omm is not None
            result = self._score_one_all_atom_numpy(pos.astype(np.float64), len(pos))
            self._tracker.record_success()
            return result

        # Heavy-atom path
        if not self._tracker.setup_complete:
            self._ensure_setup(device=cuda_dev, reference_coords_angstrom=pos)
        else:
            try:
                self._ensure_setup(device=cuda_dev, reference_coords_angstrom=pos)
            except Exception as exc:
                raise RuntimeError(
                    f"AmberGBCudaTeacher: context rebuild failed: {exc}"
                ) from exc
        self._check_heavy_z(atomic_numbers)
        assert self._h_placer is not None
        heavy = torch.as_tensor(pos, dtype=torch.float32, device=self._h_placer.topology.all_z.device)
        all_atom = self._h_placer.place(heavy).detach().cpu().numpy()
        f_all = self._score_one_heavy_numpy(all_atom)
        self._tracker.record_success()
        assert self._bundle is not None
        return f_all[self._bundle.heavy_mask]

    def compute(
        self,
        positions_angstrom: np.ndarray,
        atomic_numbers: np.ndarray,
        *,
        total_charge: int | None = None,
        total_spin: int | None = None,
    ) -> tuple[float, np.ndarray, dict[str, Any]]:
        """Return ``(energy_ev, forces_ev_per_ang, info)``.

        Energy is always 0.0 (AMBER+GB does not compute energy in the current
        code path); forces are the primary output.  Evaluation failures
        propagate as exceptions — callers must not assume zero-force returns.
        """
        forces = self.compute_force_only(
            positions_angstrom,
            atomic_numbers,
            total_charge=total_charge,
            total_spin=total_spin,
        )
        return 0.0, forces, {
            "backend": "amber_gb_cuda",
            "energy_available": False,
            "all_atom_mode": self._config.all_atom_mode,
        }

    def stats(self) -> dict[str, Any]:
        """Return diagnostic counters for monitoring."""
        return {
            **self._tracker.stats(),
            "platform": self._config.platform,
            "all_atom_mode": self._config.all_atom_mode,
            "bridge_active": self._bridge is not None,
        }
