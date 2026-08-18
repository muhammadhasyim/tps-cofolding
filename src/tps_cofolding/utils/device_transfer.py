"""Shared CPU/GPU tensor transfer helpers for MLIP scoring boundaries."""

from __future__ import annotations

import numpy as np
import torch


def async_to_device(
    tensor: torch.Tensor,
    device: torch.device,
    *,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Move *tensor* to *device* with ``non_blocking`` when source is pinned CPU.

    Tensors that participate in autograd (``requires_grad=True``) are moved
    without detaching so torch-native MLIP scoring can backprop through coords.
    """
    out = tensor if tensor.requires_grad else tensor.detach()
    if dtype is not None:
        out = out.to(dtype=dtype)
    non_blocking = device.type == "cuda" and out.device.type == "cpu" and out.is_pinned()
    return out.to(device, non_blocking=non_blocking)


def tensor_to_cpu_numpy(
    tensor: torch.Tensor,
    *,
    dtype: np.dtype = np.float32,
) -> np.ndarray:
    """Single sync GPU→CPU conversion for NumPy teacher paths."""
    return tensor.detach().float().to("cpu", non_blocking=False).numpy().astype(dtype, copy=False)


def write_forces_into_pinned_buffer(
    forces_np_view: np.ndarray,
    forces_list: list[np.ndarray],
    *,
    n_real: int,
) -> None:
    """Fill a pinned ``(B, N, 3)`` buffer from per-structure force arrays."""
    forces_np_view[:] = 0.0
    batch = min(len(forces_list), forces_np_view.shape[0])
    for i, f_i in enumerate(forces_list[:batch]):
        f_arr = np.asarray(f_i, dtype=np.float32)
        if not np.isfinite(f_arr).all():
            f_arr = np.zeros_like(f_arr)
        forces_np_view[i, :n_real, :] = f_arr


def ensure_pinned_forces_buffer(
    existing: torch.Tensor | None,
    shape: tuple[int, int, int],
) -> torch.Tensor:
    """Return a pinned CPU buffer of *shape*, reusing *existing* when possible."""
    if existing is not None and tuple(existing.shape) == shape:
        return existing
    buf = torch.zeros(shape, dtype=torch.float32)
    if torch.cuda.is_available():
        return buf.pin_memory()
    return buf


__all__ = [
    "async_to_device",
    "ensure_pinned_forces_buffer",
    "tensor_to_cpu_numpy",
    "write_forces_into_pinned_buffer",
]
