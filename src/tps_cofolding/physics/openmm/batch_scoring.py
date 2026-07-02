"""Batched OpenMM CUDA bridge scoring helpers."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

from tps_cofolding.physics.openmm.all_atom_bridge_remap import AllAtomBridgeRemap
from tps_cofolding.utils.nvtx_util import nvtx_range


class AmberBridgeBatchScorer:
    """Score a padded coordinate batch via the OpenMM CUDA bridge on GPU.

    Sync contract
    -------------
    The scorer does not force a full device synchronization by default. The
    remap kernels and bridge calls operate in call order on the current device;
    callers that require a legacy full barrier can opt in with
    ``synchronize_before_score=True``.
    """

    def __init__(
        self,
        *,
        remap: AllAtomBridgeRemap,
        bridge: Any,
        on_success: Callable[[], None] | None = None,
        synchronize_before_score: bool = False,
    ) -> None:
        self._remap = remap
        self._bridge = bridge
        self._on_success = on_success
        self._synchronize_before_score = bool(synchronize_before_score)
        self._forces_cache: torch.Tensor | None = None
        self._cache_shape: tuple[int, int, int] | None = None
        self._coords_scratch_a: torch.Tensor | None = None
        self._coords_scratch_b: torch.Tensor | None = None
        self._atom_energy_cache: torch.Tensor | None = None
        self._atom_energy_cache_shape: tuple[int, int] | None = None

    def score_batch(
        self,
        x0_hat: torch.Tensor,
        *,
        n_all: int,
        n_padded: int,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Return forces ``(B, n_padded, 3)`` on ``x0_hat.device``."""
        batch_size = x0_hat.shape[0]
        device = x0_hat.device
        cache_shape = (batch_size, n_padded, 3)
        if self._forces_cache is None or self._cache_shape != cache_shape:
            self._forces_cache = torch.empty(
                cache_shape, device=device, dtype=dtype
            )
            self._cache_shape = cache_shape
        forces_out = self._forces_cache

        # Reuse a single (n_omm, 3) coordinate scratch buffer across frames.
        # boltz_coords_to_omm_angstrom returns float32 (ref-position dtype), so
        # match that to keep the bridge input bit-for-bit identical.
        n_omm = self._remap.n_omm
        scratch_dtype = self._remap.ref_dtype
        for buf in (self._coords_scratch_a, self._coords_scratch_b):
            if buf is None or buf.shape[0] != n_omm or buf.device != device:
                self._coords_scratch_a = torch.empty(
                    (n_omm, 3), device=device, dtype=scratch_dtype
                )
                self._coords_scratch_b = torch.empty(
                    (n_omm, 3), device=device, dtype=scratch_dtype
                )
                break

        if self._synchronize_before_score and device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(device)

        evaluate_batch = getattr(self._bridge, "evaluate_batch", None)
        if callable(evaluate_batch):
            with nvtx_range("amber_bridge_evaluate_batch"):
                omm_coords = self._remap.boltz_coords_batch_to_omm_angstrom(
                    x0_hat[:, :n_all],
                )
                forces_omm = evaluate_batch(omm_coords.contiguous())
                self._remap.omm_forces_batch_to_boltz(
                    forces_omm, n_padded, out=forces_out,
                )
                if self._on_success is not None:
                    for _ in range(batch_size):
                        self._on_success()
            return forces_out

        with nvtx_range("amber_bridge_evaluate"):
            for i in range(batch_size):
                coords_scratch = (
                    self._coords_scratch_a if i % 2 == 0 else self._coords_scratch_b
                )
                omm_coords = self._remap.boltz_coords_to_omm_angstrom(
                    x0_hat[i, :n_all], out=coords_scratch
                )
                forces_omm = self._bridge.evaluate(omm_coords.contiguous())
                # Write the remapped forces directly into the output row; the
                # row already has dtype ``dtype`` so no extra ``.to`` is needed.
                self._remap.omm_forces_to_boltz(
                    forces_omm, n_padded, out=forces_out[i]
                )
                if self._on_success is not None:
                    self._on_success()

        return forces_out

    def score_batch_forces_and_atom_energy(
        self,
        x0_hat: torch.Tensor,
        *,
        n_all: int,
        n_padded: int,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return forces ``(B, n_padded, 3)`` and per-atom energies ``(B, n_padded)``.

        Single bridge round-trip via ``evaluate_batch_with_atom_energy`` /
        ``evaluate_with_atom_energy``. Use this when both force and per-atom
        energy for the same term group are needed (avoids duplicate OpenMM work).
        """
        evaluate_batch_ae = getattr(
            self._bridge, "evaluate_batch_with_atom_energy", None
        )
        evaluate_ae = getattr(self._bridge, "evaluate_with_atom_energy", None)
        if not callable(evaluate_batch_ae) and not callable(evaluate_ae):
            raise RuntimeError(
                "CUDA bridge does not expose per-atom energy "
                "(evaluate_with_atom_energy); rebuild the OpenMM CUDA fork (Tier-3)."
            )

        batch_size = x0_hat.shape[0]
        device = x0_hat.device
        force_shape = (batch_size, n_padded, 3)
        energy_shape = (batch_size, n_padded)
        if self._forces_cache is None or self._cache_shape != force_shape:
            self._forces_cache = torch.empty(
                force_shape, device=device, dtype=dtype
            )
            self._cache_shape = force_shape
        if (
            self._atom_energy_cache is None
            or self._atom_energy_cache_shape != energy_shape
        ):
            self._atom_energy_cache = torch.empty(
                energy_shape, device=device, dtype=dtype
            )
            self._atom_energy_cache_shape = energy_shape
        forces_out = self._forces_cache
        energy_out = self._atom_energy_cache

        n_omm = self._remap.n_omm
        scratch_dtype = self._remap.ref_dtype
        for buf in (self._coords_scratch_a, self._coords_scratch_b):
            if buf is None or buf.shape[0] != n_omm or buf.device != device:
                self._coords_scratch_a = torch.empty(
                    (n_omm, 3), device=device, dtype=scratch_dtype
                )
                self._coords_scratch_b = torch.empty(
                    (n_omm, 3), device=device, dtype=scratch_dtype
                )
                break

        if (
            self._synchronize_before_score
            and device.type == "cuda"
            and torch.cuda.is_available()
        ):
            torch.cuda.synchronize(device)

        if callable(evaluate_batch_ae):
            with nvtx_range("amber_bridge_evaluate_batch_with_atom_energy"):
                omm_coords = self._remap.boltz_coords_batch_to_omm_angstrom(
                    x0_hat[:, :n_all],
                )
                forces_omm, energy_omm = evaluate_batch_ae(omm_coords.contiguous())
                self._remap.omm_forces_batch_to_boltz(
                    forces_omm, n_padded, out=forces_out,
                )
                self._remap.omm_energies_batch_to_boltz(
                    energy_omm, n_padded, out=energy_out,
                )
                if self._on_success is not None:
                    for _ in range(batch_size):
                        self._on_success()
            return forces_out, energy_out

        with nvtx_range("amber_bridge_evaluate_with_atom_energy"):
            for i in range(batch_size):
                coords_scratch = (
                    self._coords_scratch_a if i % 2 == 0 else self._coords_scratch_b
                )
                omm_coords = self._remap.boltz_coords_to_omm_angstrom(
                    x0_hat[i, :n_all], out=coords_scratch
                )
                forces_omm, energy_omm = evaluate_ae(omm_coords.contiguous())
                self._remap.omm_forces_to_boltz(
                    forces_omm, n_padded, out=forces_out[i]
                )
                self._remap.omm_energies_to_boltz(
                    energy_omm, n_padded, out=energy_out[i]
                )
                if self._on_success is not None:
                    self._on_success()

        return forces_out, energy_out

    def score_batch_atom_energy(
        self,
        x0_hat: torch.Tensor,
        *,
        n_all: int,
        n_padded: int,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Return per-atom energies ``(B, n_padded)`` in eV on ``x0_hat.device``.

        Tier-3 path: invokes the OpenMM CUDA bridge's per-atom energy decomposition
        (``evaluate_batch_with_atom_energy`` / ``evaluate_with_atom_energy``) for the
        bound force group and remaps OMM-ordered energies into the padded Boltz
        layout.  Forces returned alongside the energies are discarded here (the
        force terms are produced separately via :meth:`score_batch`).
        """
        evaluate_batch_ae = getattr(
            self._bridge, "evaluate_batch_with_atom_energy", None
        )
        evaluate_ae = getattr(self._bridge, "evaluate_with_atom_energy", None)
        if not callable(evaluate_batch_ae) and not callable(evaluate_ae):
            raise RuntimeError(
                "CUDA bridge does not expose per-atom energy "
                "(evaluate_with_atom_energy); rebuild the OpenMM CUDA fork (Tier-3)."
            )

        batch_size = x0_hat.shape[0]
        device = x0_hat.device
        cache_shape = (batch_size, n_padded)
        if (
            self._atom_energy_cache is None
            or self._atom_energy_cache_shape != cache_shape
        ):
            self._atom_energy_cache = torch.empty(
                cache_shape, device=device, dtype=dtype
            )
            self._atom_energy_cache_shape = cache_shape
        energy_out = self._atom_energy_cache

        n_omm = self._remap.n_omm
        scratch_dtype = self._remap.ref_dtype
        for buf in (self._coords_scratch_a, self._coords_scratch_b):
            if buf is None or buf.shape[0] != n_omm or buf.device != device:
                self._coords_scratch_a = torch.empty(
                    (n_omm, 3), device=device, dtype=scratch_dtype
                )
                self._coords_scratch_b = torch.empty(
                    (n_omm, 3), device=device, dtype=scratch_dtype
                )
                break

        if (
            self._synchronize_before_score
            and device.type == "cuda"
            and torch.cuda.is_available()
        ):
            torch.cuda.synchronize(device)

        if callable(evaluate_batch_ae):
            with nvtx_range("amber_bridge_evaluate_batch_atom_energy"):
                omm_coords = self._remap.boltz_coords_batch_to_omm_angstrom(
                    x0_hat[:, :n_all],
                )
                _forces_omm, energy_omm = evaluate_batch_ae(omm_coords.contiguous())
                self._remap.omm_energies_batch_to_boltz(
                    energy_omm, n_padded, out=energy_out,
                )
                if self._on_success is not None:
                    for _ in range(batch_size):
                        self._on_success()
            return energy_out

        with nvtx_range("amber_bridge_evaluate_atom_energy"):
            for i in range(batch_size):
                coords_scratch = (
                    self._coords_scratch_a if i % 2 == 0 else self._coords_scratch_b
                )
                omm_coords = self._remap.boltz_coords_to_omm_angstrom(
                    x0_hat[i, :n_all], out=coords_scratch
                )
                _forces_omm, energy_omm = evaluate_ae(omm_coords.contiguous())
                self._remap.omm_energies_to_boltz(
                    energy_omm, n_padded, out=energy_out[i]
                )
                if self._on_success is not None:
                    self._on_success()

        return energy_out


class ReplicatedBridgeBatchScorer(AmberBridgeBatchScorer):
    """Score a batch via one replicated super-system OpenMM launch per term."""

    def __init__(
        self,
        *,
        remap: AllAtomBridgeRemap,
        bridge: Any,
        n_atoms_per_replica: int,
        spatial_offset_angstrom: float,
        on_success: Callable[[], None] | None = None,
        synchronize_before_score: bool = False,
    ) -> None:
        super().__init__(
            remap=remap,
            bridge=bridge,
            on_success=on_success,
            synchronize_before_score=synchronize_before_score,
        )
        self._n_atoms_per_replica = int(n_atoms_per_replica)
        self._spatial_offset_angstrom = float(spatial_offset_angstrom)

    def score_batch_forces_and_atom_energy(
        self,
        x0_hat: torch.Tensor,
        *,
        n_all: int,
        n_padded: int,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        evaluate_super = getattr(
            self._bridge, "evaluate_super_batch_with_atom_energy", None
        )
        if not callable(evaluate_super):
            from tps_cofolding.physics.amber.replicated_system import (  # noqa: PLC0415
                evaluate_super_system_serial,
            )

            batch_size = x0_hat.shape[0]
            device = x0_hat.device
            force_shape = (batch_size, n_padded, 3)
            energy_shape = (batch_size, n_padded)
            if self._forces_cache is None or self._cache_shape != force_shape:
                self._forces_cache = torch.empty(
                    force_shape, device=device, dtype=dtype
                )
                self._cache_shape = force_shape
            if (
                self._atom_energy_cache is None
                or self._atom_energy_cache_shape != energy_shape
            ):
                self._atom_energy_cache = torch.empty(
                    energy_shape, device=device, dtype=dtype
                )
                self._atom_energy_cache_shape = energy_shape
            omm_coords = self._remap.boltz_coords_batch_to_omm_angstrom(
                x0_hat[:, :n_all],
            )
            with nvtx_range("amber_bridge_evaluate_super_batch_with_atom_energy"):
                forces_omm, energy_omm = evaluate_super_system_serial(
                    self._bridge,
                    omm_coords,
                    n_atoms_per_replica=self._n_atoms_per_replica,
                    spatial_offset_angstrom=self._spatial_offset_angstrom,
                )
                self._remap.omm_forces_batch_to_boltz(
                    forces_omm, n_padded, out=self._forces_cache,
                )
                self._remap.omm_energies_batch_to_boltz(
                    energy_omm, n_padded, out=self._atom_energy_cache,
                )
                if self._on_success is not None:
                    for _ in range(batch_size):
                        self._on_success()
            return self._forces_cache, self._atom_energy_cache

        batch_size = x0_hat.shape[0]
        device = x0_hat.device
        force_shape = (batch_size, n_padded, 3)
        energy_shape = (batch_size, n_padded)
        if self._forces_cache is None or self._cache_shape != force_shape:
            self._forces_cache = torch.empty(
                force_shape, device=device, dtype=dtype
            )
            self._cache_shape = force_shape
        if (
            self._atom_energy_cache is None
            or self._atom_energy_cache_shape != energy_shape
        ):
            self._atom_energy_cache = torch.empty(
                energy_shape, device=device, dtype=dtype
            )
            self._atom_energy_cache_shape = energy_shape

        if (
            self._synchronize_before_score
            and device.type == "cuda"
            and torch.cuda.is_available()
        ):
            torch.cuda.synchronize(device)

        with nvtx_range("amber_bridge_evaluate_super_batch_with_atom_energy"):
            omm_coords = self._remap.boltz_coords_batch_to_omm_angstrom(
                x0_hat[:, :n_all],
            )
            forces_omm, energy_omm = evaluate_super(
                omm_coords.contiguous(),
                self._n_atoms_per_replica,
                self._spatial_offset_angstrom,
            )
            self._remap.omm_forces_batch_to_boltz(
                forces_omm, n_padded, out=self._forces_cache,
            )
            self._remap.omm_energies_batch_to_boltz(
                energy_omm, n_padded, out=self._atom_energy_cache,
            )
            if self._on_success is not None:
                for _ in range(batch_size):
                    self._on_success()
        return self._forces_cache, self._atom_energy_cache


__all__ = ["AmberBridgeBatchScorer", "ReplicatedBridgeBatchScorer"]
