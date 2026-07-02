"""GPU-resident all-atom Boltz↔OpenMM index remapper for CUDA bridge scoring.

This module provides :class:`AllAtomBridgeRemap`, which replaces the CPU
``NumPy`` remap loops in both :class:`~tps_cofolding.physics.openmm.amoeba_implicit_teacher.AmoebaImplicitOpenMMTeacher`
and :class:`~tps_cofolding.physics.amber.amber_gb_teacher.AmberGBCudaTeacher`
when operating in all-atom mode with the OpenMM CUDA bridge enabled.

Boltz uses an interleaved heavy+H ordering derived from its diffusion model
topology.  OpenMM uses the ordering established by the forcefield build step
(``addHydrogens``, AMBER ``tleap``, etc.).  This module caches the mapping as
PyTorch ``LongTensor`` indices on the target device so that
:func:`boltz_coords_to_omm_angstrom` and :func:`omm_forces_to_boltz` are pure
PyTorch index operations with no CPU round-trips.

Units
-----
- Positions: **Å** throughout (the CUDA bridge's ``evaluate()`` method expects
  positions in Å and returns forces in eV/Å).
- Forces: **eV/Å** (returned by ``bridge.evaluate``; no unit conversion needed
  here).
"""

from __future__ import annotations

import numpy as np
import torch


class AllAtomBridgeRemap:
    """GPU-resident bidirectional Boltz↔OpenMM atom-index map.

    Parameters
    ----------
    boltz_to_omm:
        Integer array of shape ``(n_boltz,)`` where entry *i* contains the
        OMM atom index that corresponds to Boltz slot *i*.  Entries ``< 0``
        indicate Boltz atoms with no OMM counterpart (e.g. ligand atoms
        excluded from a protein-only AMOEBA system).
    ref_positions_omm_angstrom:
        Float array of shape ``(n_omm, 3)`` in **Å**.  OMM atoms that have
        *no* Boltz mapping (OMM-only atoms such as OXT) keep these reference
        positions on every call so the OpenMM Context always receives
        chemically valid coordinates.
    device:
        Target :class:`torch.device`.  All index and position tensors are
        allocated here at construction time.
    """

    def __init__(
        self,
        boltz_to_omm: np.ndarray,
        ref_positions_omm_angstrom: np.ndarray,
        device: torch.device,
    ) -> None:
        if boltz_to_omm.ndim != 1:
            raise ValueError(
                f"boltz_to_omm must be 1-D, got shape {boltz_to_omm.shape}"
            )
        if ref_positions_omm_angstrom.ndim != 2 or ref_positions_omm_angstrom.shape[1] != 3:
            raise ValueError(
                f"ref_positions_omm_angstrom must have shape (n_omm, 3), "
                f"got {ref_positions_omm_angstrom.shape}"
            )

        self._n_omm: int = ref_positions_omm_angstrom.shape[0]

        # Find the valid (non-negative) entries — these are the atoms shared
        # between Boltz and OMM.
        valid_mask: np.ndarray = boltz_to_omm >= 0
        boltz_idx: np.ndarray = np.where(valid_mask)[0].astype(np.int64)
        omm_idx: np.ndarray = boltz_to_omm[valid_mask].astype(np.int64)

        self._boltz_idx: torch.Tensor = torch.as_tensor(
            boltz_idx, dtype=torch.long, device=device
        )
        self._omm_idx: torch.Tensor = torch.as_tensor(
            omm_idx, dtype=torch.long, device=device
        )
        self._ref_positions: torch.Tensor = torch.as_tensor(
            ref_positions_omm_angstrom.astype(np.float32, copy=False),
            device=device,
        )
        self._device = device

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def n_omm(self) -> int:
        """Number of atoms in the OpenMM context."""
        return self._n_omm

    @property
    def n_boltz_mapped(self) -> int:
        """Number of Boltz slots that have a valid OMM mapping."""
        return int(self._boltz_idx.numel())

    @property
    def ref_dtype(self) -> torch.dtype:
        """dtype of the reference positions (the OMM-ordered coord output)."""
        return self._ref_positions.dtype

    # ------------------------------------------------------------------
    # Core GPU remap operations
    # ------------------------------------------------------------------

    def boltz_coords_to_omm_angstrom(
        self,
        x_boltz: torch.Tensor,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Remap a single-frame Boltz coord tensor to OMM atom ordering.

        Parameters
        ----------
        x_boltz:
            Shape ``(n_boltz, 3)`` or larger on a CUDA device, in **Å**.
            Only the first ``n_boltz`` rows (up to the length of
            ``boltz_to_omm``) are consumed.
        out:
            Optional pre-allocated ``(n_omm, 3)`` scratch buffer to write into.
            When provided it is filled with the reference positions and then
            updated in place, avoiding a per-call ``clone``.  The result is
            bit-for-bit identical to the allocating path.

        Returns
        -------
        torch.Tensor
            Shape ``(n_omm, 3)`` in **Å** on the same device as the stored
            reference positions.  OMM atoms with no Boltz counterpart keep
            their cached reference coordinates.
        """
        if out is None:
            out = self._ref_positions.clone()
        else:
            out.copy_(self._ref_positions)
        out[self._omm_idx] = x_boltz[self._boltz_idx].to(out.dtype)
        return out

    def boltz_coords_batch_to_omm_angstrom(
        self,
        x_boltz: torch.Tensor,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Remap a coordinate batch to OMM atom ordering.

        ``x_boltz`` has shape ``(B, n_boltz, 3)``.  The output has shape
        ``(B, n_omm, 3)`` with OMM-only atoms filled from cached references.
        """
        if x_boltz.dim() != 3:
            raise ValueError(
                f"x_boltz must have shape (B, n_boltz, 3), got {tuple(x_boltz.shape)}",
            )
        batch = int(x_boltz.shape[0])
        if out is None:
            out = self._ref_positions.unsqueeze(0).expand(batch, -1, -1).clone()
        else:
            out.copy_(self._ref_positions.unsqueeze(0).expand(batch, -1, -1))
        out[:, self._omm_idx] = x_boltz[:, self._boltz_idx].to(out.dtype)
        return out

    def omm_forces_to_boltz(
        self,
        f_omm: torch.Tensor,
        n_padded: int,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Remap OMM-ordered forces to a padded Boltz force tensor.

        Parameters
        ----------
        f_omm:
            Shape ``(n_omm, 3)`` in **eV/Å** (returned directly by
            ``bridge.evaluate``).
        n_padded:
            Number of rows in the output tensor (the padded Boltz batch
            width, typically ``x0_hat.shape[1]``).
        out:
            Optional pre-allocated ``(n_padded, 3)`` buffer to write into. When
            provided it is zeroed and then scattered into in place, avoiding a
            per-call allocation.  The result is bit-for-bit identical to the
            allocating path.

        Returns
        -------
        torch.Tensor
            Shape ``(n_padded, 3)`` in **eV/Å**.  Boltz slots with no OMM
            counterpart stay zero.
        """
        if out is None:
            out = f_omm.new_zeros(n_padded, 3)
        else:
            out.zero_()
        out[self._boltz_idx] = f_omm[self._omm_idx].to(out.dtype)
        return out

    def omm_forces_batch_to_boltz(
        self,
        f_omm: torch.Tensor,
        n_padded: int,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Remap OMM-ordered force batch to padded Boltz force batch."""
        if f_omm.dim() != 3:
            raise ValueError(
                f"f_omm must have shape (B, n_omm, 3), got {tuple(f_omm.shape)}",
            )
        batch = int(f_omm.shape[0])
        if out is None:
            out = f_omm.new_zeros(batch, n_padded, 3)
        else:
            out.zero_()
        out[:, self._boltz_idx] = f_omm[:, self._omm_idx].to(out.dtype)
        return out

    def omm_energies_to_boltz(
        self,
        e_omm: torch.Tensor,
        n_padded: int,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Remap OMM-ordered per-atom energies to a padded Boltz energy tensor.

        Parameters
        ----------
        e_omm:
            Shape ``(n_omm,)`` in **eV** (returned by the CUDA bridge's
            ``evaluate_with_atom_energy``).
        n_padded:
            Number of entries in the output tensor (padded Boltz batch width).
        out:
            Optional pre-allocated ``(n_padded,)`` buffer; zeroed then scattered
            into in place.

        Returns
        -------
        torch.Tensor
            Shape ``(n_padded,)`` in **eV**.  Boltz slots with no OMM
            counterpart stay zero.
        """
        if out is None:
            out = e_omm.new_zeros(n_padded)
        else:
            out.zero_()
        out[self._boltz_idx] = e_omm[self._omm_idx].to(out.dtype)
        return out

    def omm_energies_batch_to_boltz(
        self,
        e_omm: torch.Tensor,
        n_padded: int,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Remap OMM-ordered per-atom energy batch to padded Boltz energy batch.

        ``e_omm`` has shape ``(B, n_omm)`` in **eV**; the output has shape
        ``(B, n_padded)`` with unmapped Boltz slots zero.
        """
        if e_omm.dim() != 2:
            raise ValueError(
                f"e_omm must have shape (B, n_omm), got {tuple(e_omm.shape)}",
            )
        batch = int(e_omm.shape[0])
        if out is None:
            out = e_omm.new_zeros(batch, n_padded)
        else:
            out.zero_()
        out[:, self._boltz_idx] = e_omm[:, self._omm_idx].to(out.dtype)
        return out
