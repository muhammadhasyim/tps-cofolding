"""CUDA-safe batched linear algebra helpers."""

from __future__ import annotations

import logging
import os

import torch
from torch import Tensor

logger = logging.getLogger(__name__)

_DEFAULT_EIGH_CHUNK = 32


def configure_cuda_linalg_backend(backend: str | None = None) -> bool:
    """Prefer a stable cuSOLVER backend for batched ``eigh`` on CUDA.

    Returns ``True`` when the preference was applied on a CUDA build.
    """
    if not torch.cuda.is_available():
        return False
    chosen = backend or os.environ.get("GENAI_TPS_LINALG_BACKEND", "magma")
    try:
        torch.backends.cuda.preferred_linalg_library(chosen)  # type: ignore[attr-defined]
        logger.info("CUDA linalg backend preference set to %r", chosen)
        return True
    except Exception as exc:  # noqa: BLE001 — optional PyTorch API
        logger.debug("Could not set CUDA linalg backend %r: %s", chosen, exc)
        return False


def batched_symmetric_eigh(
    cov: Tensor,
    *,
    chunk_size: int = _DEFAULT_EIGH_CHUNK,
) -> tuple[Tensor, Tensor]:
    """Batched symmetric eigen-decomposition with optional chunking.

    Chunking avoids ``CUSOLVER_STATUS_INTERNAL_ERROR`` from large batched
    ``cusolverDnXsyevBatched`` calls when the flattened batch size is large.

    Supports arbitrary leading batch dimensions, e.g. ``(..., 3, 3)`` or
    ``(B, 3, 3)``.
    """
    if cov.ndim < 2:
        raise ValueError(f"expected at least 2D covariance tensor, got shape {tuple(cov.shape)}")
    *batch_shape, n, m = cov.shape
    if n != m:
        raise ValueError(f"expected square trailing dims, got shape {tuple(cov.shape)}")
    if not batch_shape:
        evals, evecs = _eigh_chunked(cov.unsqueeze(0), chunk_size=chunk_size)
        return evals.squeeze(0), evecs.squeeze(0)
    flat = cov.reshape(-1, n, m)
    evals, evecs = _eigh_chunked(flat, chunk_size=chunk_size)
    return (
        evals.reshape(*batch_shape, n),
        evecs.reshape(*batch_shape, n, n),
    )


def _eigh_chunked(cov: Tensor, *, chunk_size: int) -> tuple[Tensor, Tensor]:
    batch = int(cov.shape[0])
    chunk = max(int(chunk_size), 1)
    if batch <= chunk:
        return torch.linalg.eigh(cov)
    evals_parts: list[Tensor] = []
    evecs_parts: list[Tensor] = []
    for start in range(0, batch, chunk):
        end = min(start + chunk, batch)
        evals, evecs = torch.linalg.eigh(cov[start:end])
        evals_parts.append(evals)
        evecs_parts.append(evecs)
    return torch.cat(evals_parts, dim=0), torch.cat(evecs_parts, dim=0)


__all__ = ["batched_symmetric_eigh", "configure_cuda_linalg_backend"]
