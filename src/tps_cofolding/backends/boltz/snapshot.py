"""GPU-native snapshots for Boltz TPS — no OpenPathSampling dependency.

``TrajFrame`` is the primary, lightweight snapshot used by the GPU-native
TPS driver.  ``BoltzSnapshot`` is a plain Python class kept for
compatibility with campaign scripts that still build individual snapshots.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch


# ---------------------------------------------------------------------------
# Per-edge latent draws (unchanged)
# ---------------------------------------------------------------------------


@dataclass
class BoltzEdgeLatents:
    """Per-edge latent draws and log-actions for extended-state TPS scoring."""

    step_idx: int
    kind: str
    eps: torch.Tensor | None = None
    random_r: torch.Tensor | None = None
    random_tr: torch.Tensor | None = None
    center_mean_before_step: torch.Tensor | None = None
    noise_var: float | None = None
    logp_forward: torch.Tensor | None = None
    logq_backward: torch.Tensor | None = None
    solve_cause: str | None = None
    picard_res: float | None = None
    recovered: bool = False


# ---------------------------------------------------------------------------
# BoltzSnapshot — standalone (no OPS inheritance)
# ---------------------------------------------------------------------------


class BoltzSnapshot:
    """Standalone snapshot holding GPU coordinates and diffusion metadata.

    Previously a subclass of an OPS SnapshotFactory-generated class; now a
    plain Python class with the same public interface.
    """

    def __init__(
        self,
        coordinates: np.ndarray,
        topology: Any = None,
        *,
        tensor_coords_gpu: torch.Tensor | None = None,
        step_index: int = 0,
        sigma: float | None = None,
        eps_used: torch.Tensor | None = None,
        rotation_R: torch.Tensor | None = None,
        translation_t: torch.Tensor | None = None,
        center_mean_before_step: torch.Tensor | None = None,
        generated_by_backward: bool = False,
        backward_proposal_noise_var: float | None = None,
        defer_numpy_coords: bool = False,
        edge_latents: BoltzEdgeLatents | None = None,
    ) -> None:
        if defer_numpy_coords and tensor_coords_gpu is not None:
            self._coordinates = None
        else:
            self._coordinates = np.asarray(coordinates, dtype=np.float32)
        self.topology = topology
        self._tensor_coords_gpu = tensor_coords_gpu
        self.step_index = int(step_index)
        self.sigma = sigma
        self.eps_used = eps_used
        self.rotation_R = rotation_R
        self.translation_t = translation_t
        self.center_mean_before_step = center_mean_before_step
        self.generated_by_backward = bool(generated_by_backward)
        self.backward_proposal_noise_var = backward_proposal_noise_var
        self._defer_numpy_coords = bool(defer_numpy_coords) and tensor_coords_gpu is not None
        self._numpy_coords_cache: np.ndarray | None = None
        self.edge_latents: BoltzEdgeLatents | None = edge_latents

    @classmethod
    def from_gpu_batch(
        cls,
        coords_gpu: torch.Tensor,
        *,
        step_index: int = 0,
        sigma: float | None = None,
        eps_used: torch.Tensor | None = None,
        rotation_R: torch.Tensor | None = None,
        translation_t: torch.Tensor | None = None,
        center_mean_before_step: torch.Tensor | None = None,
        topology: Any = None,
        generated_by_backward: bool = False,
        backward_proposal_noise_var: float | None = None,
        defer_numpy_coords: bool = True,
        edge_latents: BoltzEdgeLatents | None = None,
    ) -> BoltzSnapshot:
        """Build a snapshot from batched GPU coordinates ``(B, N, 3)``."""
        if not isinstance(coords_gpu, torch.Tensor):
            raise TypeError("coords_gpu must be a torch.Tensor")
        if coords_gpu.dim() != 3:
            raise ValueError("coords_gpu must have shape (batch, n_atoms, 3)")
        m = int(coords_gpu.shape[1])
        placeholder = np.zeros((m, 3), dtype=np.float32)
        stored = coords_gpu.detach().clone()
        return cls(
            placeholder,
            topology=topology,
            tensor_coords_gpu=stored,
            step_index=step_index,
            sigma=sigma,
            eps_used=eps_used,
            rotation_R=rotation_R,
            translation_t=translation_t,
            center_mean_before_step=center_mean_before_step,
            generated_by_backward=generated_by_backward,
            backward_proposal_noise_var=backward_proposal_noise_var,
            defer_numpy_coords=defer_numpy_coords,
            edge_latents=edge_latents,
        )

    @property
    def coordinates(self) -> np.ndarray:
        if self._numpy_coords_cache is not None:
            return self._numpy_coords_cache
        if self._defer_numpy_coords and self._tensor_coords_gpu is not None:
            self._numpy_coords_cache = (
                self._tensor_coords_gpu.detach().cpu().numpy()[0].astype(np.float32)
            )
            self._defer_numpy_coords = False
            return self._numpy_coords_cache
        if self._coordinates is not None:
            return self._coordinates
        return np.zeros((0, 3), dtype=np.float32)

    @coordinates.setter
    def coordinates(self, value: np.ndarray) -> None:
        self._numpy_coords_cache = None
        self._defer_numpy_coords = False
        self._coordinates = np.asarray(value, dtype=np.float32)

    @property
    def tensor_coords(self) -> torch.Tensor | None:
        """Stored GPU coordinate tensor ``(B, N, 3)`` or None."""
        return self._tensor_coords_gpu

    @property
    def has_gpu_coords(self) -> bool:
        return self._tensor_coords_gpu is not None

    @property
    def device(self) -> torch.device:
        if self._tensor_coords_gpu is None:
            raise RuntimeError(
                "BoltzSnapshot has no tensor_coords_gpu; device is only defined for GPU-backed snapshots"
            )
        return self._tensor_coords_gpu.device

    def lazy_numpy_coordinates(self) -> np.ndarray:
        if self._tensor_coords_gpu is not None:
            arr = self._tensor_coords_gpu.detach().cpu().numpy()
            # Stored tensor is ``(B, N, 3)``; return a single ``(N, 3)`` frame to
            # match ``coordinates`` and the other snapshot accessors.
            if arr.ndim == 3:
                return arr[0]
            return arr
        return np.asarray(self.coordinates, dtype=np.float32)

    def clear_cache(self) -> None:
        pass

    def create_reversed(self) -> BoltzSnapshot:
        coords = np.asarray(self.coordinates, dtype=np.float32)
        rev = BoltzSnapshot(
            coords,
            topology=self.topology,
            tensor_coords_gpu=(
                self._tensor_coords_gpu.detach().clone()
                if self._tensor_coords_gpu is not None
                else None
            ),
            step_index=self.step_index,
            sigma=self.sigma,
            eps_used=self.eps_used,
            rotation_R=self.rotation_R,
            translation_t=self.translation_t,
            center_mean_before_step=self.center_mean_before_step,
            generated_by_backward=self.generated_by_backward,
            backward_proposal_noise_var=self.backward_proposal_noise_var,
            defer_numpy_coords=False,
            edge_latents=self.edge_latents,
        )
        rev._numpy_coords_cache = (
            self._numpy_coords_cache.copy()
            if self._numpy_coords_cache is not None
            else None
        )
        rev._defer_numpy_coords = False
        rev._reversed = self  # type: ignore[attr-defined]
        self._reversed = rev  # type: ignore[attr-defined]
        return rev

    def clone_for_metadata_attach(self) -> BoltzSnapshot:
        coords = np.asarray(self.coordinates, dtype=np.float32)
        clone = BoltzSnapshot(
            coords,
            topology=self.topology,
            tensor_coords_gpu=self._tensor_coords_gpu,
            step_index=self.step_index,
            sigma=self.sigma,
            eps_used=self.eps_used,
            rotation_R=self.rotation_R,
            translation_t=self.translation_t,
            center_mean_before_step=self.center_mean_before_step,
            generated_by_backward=self.generated_by_backward,
            backward_proposal_noise_var=self.backward_proposal_noise_var,
            defer_numpy_coords=False,
            edge_latents=None,
        )
        clone._numpy_coords_cache = (
            self._numpy_coords_cache.copy()
            if self._numpy_coords_cache is not None
            else None
        )
        clone._defer_numpy_coords = False
        analytic_eps = getattr(self, "analytic_eps", None)
        if analytic_eps is not None:
            clone.analytic_eps = analytic_eps  # type: ignore[attr-defined]
        return clone


# ---------------------------------------------------------------------------
# Stub for callers that used SnapshotDescriptor (now a no-op dict)
# ---------------------------------------------------------------------------


def boltz_snapshot_descriptor(n_atoms: int, n_spatial: int = 3) -> dict:
    """Return a metadata dict (replaces the old OPS SnapshotDescriptor)."""
    return {"snapshot_class": BoltzSnapshot, "n_atoms": n_atoms, "n_spatial": n_spatial}


# ---------------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------------


def _sync_tensor_device_for_readback(_tc: torch.Tensor) -> None:
    """No-op: host readback via ``.cpu()`` / ``.numpy()`` already synchronizes CUDA."""


def snapshot_frame_numpy_copy(snap: BoltzSnapshot) -> np.ndarray:
    """Return one ``(n_atoms, 3)`` float32 frame copied to host."""
    tc = snap.tensor_coords
    if tc is not None:
        _sync_tensor_device_for_readback(tc)
        arr = tc.detach().clone().to("cpu", non_blocking=False).float().contiguous().numpy()
        return np.asarray(arr[0], dtype=np.float32, order="C").copy()
    c = np.asarray(snap.coordinates, dtype=np.float32)
    if c.ndim == 3:
        return c[0].copy()
    return c.copy()


def snapshot_frame_tensor_view(snap: BoltzSnapshot) -> torch.Tensor:
    """Return one ``(n_atoms, 3)`` frame as a tensor (no host readback if possible)."""
    tc = snap.tensor_coords
    if tc is not None:
        if tc.dim() == 3:
            return tc[0]
        return tc
    c = torch.as_tensor(np.asarray(snap.coordinates, dtype=np.float32))
    if c.dim() == 3:
        return c[0]
    return c


# ---------------------------------------------------------------------------
# GPU-native TrajFrame (preferred replacement for BoltzSnapshot in new code)
# ---------------------------------------------------------------------------


@dataclass
class TrajFrame:
    """Lightweight, OPS-free snapshot for GPU-native TPS.

    Parameters
    ----------
    coords : torch.Tensor
        ``(B, M, 3)`` coordinate tensor on device.
    step_index : int
        Diffusion schedule step index that *produced* this frame.
    sigma : float
        Noise scale at this frame.
    edge_latents : BoltzEdgeLatents or None
        Per-edge latent state (optional).
    """

    coords: torch.Tensor
    step_index: int
    sigma: float
    edge_latents: BoltzEdgeLatents | None = None

    @property
    def device(self) -> torch.device:
        return self.coords.device

    @classmethod
    def from_gpu_batch(
        cls,
        coords_gpu: torch.Tensor,
        *,
        step_index: int = 0,
        sigma: float = 0.0,
        edge_latents: BoltzEdgeLatents | None = None,
    ) -> TrajFrame:
        return cls(
            coords=coords_gpu.detach().clone(),
            step_index=step_index,
            sigma=sigma,
            edge_latents=edge_latents,
        )
