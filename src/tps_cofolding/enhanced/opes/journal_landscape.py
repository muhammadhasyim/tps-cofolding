"""The landscape from the kernels of a journal."""

from __future__ import annotations

from collections.abc import Sequence
import numpy as np
import torch

from tps_cofolding.io.journal import DepositRecord
from tps_cofolding.enhanced.opes.heights import UNBIASED_HEIGHT_RULES, journal_height_scales

__all__ = [
    "journal_kernel_fes_1d",
    "journal_kernel_fes_2d",
    "JOURNAL_BACKENDS",
    "resolve_journal_device",
]


JOURNAL_BACKENDS = ("auto", "numpy", "torch")


def resolve_journal_device(device: str | torch.device | None = "auto") -> torch.device:
    """Map ``auto`` / ``cpu`` / ``cuda`` to a Torch device."""
    if device is None or str(device).strip().lower() == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _journal_chunk_size(
    n_grid: int,
    n_centers: int,
    deposit_chunk: int | None,
) -> int:
    """Deposit-chunk that keeps the ``(P, N_chunk, 2)`` workspace bounded."""
    del n_centers
    if deposit_chunk is not None:
        chunk_size = int(deposit_chunk)
    else:
        chunk_size = max(256, min(8192, 32_768_000 // max(int(n_grid), 1)))
    if chunk_size <= 0:
        raise ValueError(f"deposit_chunk must be positive, got {deposit_chunk}")
    return chunk_size


def _journal_mixture_raw_numpy(
    grid: np.ndarray,
    centers: np.ndarray,
    inv_sigma: np.ndarray,
    heights: np.ndarray,
    periods: np.ndarray | None,
    deposit_chunk: int | None,
) -> np.ndarray:
    """Unnormalized mixture ``sum_i h_i exp(-0.5 ||(s-c_i)/σ_i||^2)`` on CPU."""
    chunk_size = _journal_chunk_size(int(grid.shape[0]), int(centers.shape[0]), deposit_chunk)
    raw = np.zeros(int(grid.shape[0]), dtype=np.float64)
    for start in range(0, int(centers.shape[0]), chunk_size):
        end = min(start + chunk_size, int(centers.shape[0]))
        delta = grid[:, None, :] - centers[start:end][None, :, :]
        if periods is not None:
            for dim, width in enumerate(periods):
                if width > 0.0:
                    delta[:, :, dim] -= width * np.round(delta[:, :, dim] / width)
        log_g = -0.5 * np.sum((delta * inv_sigma[None, start:end, :]) ** 2, axis=-1)
        raw += np.exp(log_g, dtype=np.float64) @ heights[start:end]
    return raw


def _journal_mixture_raw_torch(
    grid: np.ndarray,
    centers: np.ndarray,
    inv_sigma: np.ndarray,
    heights: np.ndarray,
    periods: np.ndarray | None,
    deposit_chunk: int | None,
    device: torch.device,
) -> np.ndarray:
    """Same unmerged mixture as NumPy, batched on ``device``."""
    chunk_size = _journal_chunk_size(int(grid.shape[0]), int(centers.shape[0]), deposit_chunk)
    grid_t = torch.as_tensor(grid, dtype=torch.float64, device=device)
    centers_t = torch.as_tensor(centers, dtype=torch.float64, device=device)
    inv_t = torch.as_tensor(inv_sigma, dtype=torch.float64, device=device)
    heights_t = torch.as_tensor(heights, dtype=torch.float64, device=device)
    period_t = (
        torch.as_tensor(periods, dtype=torch.float64, device=device)
        if periods is not None
        else None
    )
    raw = torch.zeros(int(grid_t.shape[0]), dtype=torch.float64, device=device)
    n_centers = int(centers_t.shape[0])
    for start in range(0, n_centers, chunk_size):
        end = min(start + chunk_size, n_centers)
        delta = grid_t[:, None, :] - centers_t[start:end][None, :, :]
        if period_t is not None:
            for dim, width in enumerate(period_t):
                if float(width) > 0.0:
                    delta[:, :, dim] = delta[:, :, dim] - width * torch.round(
                        delta[:, :, dim] / width,
                    )
        log_g = -0.5 * ((delta * inv_t[None, start:end, :]) ** 2).sum(dim=-1)
        raw = raw + torch.exp(log_g) @ heights_t[start:end]
    return raw.detach().cpu().numpy()


def journal_kernel_fes_2d(
    records: Sequence[DepositRecord],
    rule: str,
    axis_x: np.ndarray,
    axis_y: np.ndarray,
    *,
    kbt: float,
    period: Sequence[float] | None = None,
    biasfactor: float | None = None,
    heights: np.ndarray | None = None,
    deposit_chunk: int | None = None,
    backend: str = "auto",
    device: str | torch.device | None = "auto",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unmerged Gaussian-mixture landscape of the bias state from journaled deposits.

    ``p_hat(s) ~ sum_i h_i G(s; c_i, sigma_i)`` with ``zed=1``,
    ``norm = sum h_i``, and ``eps=0``. Unbiased rules (SNIS / MBAR /
    equal-replica) use ``sf=1``. Vanilla and path-weight keep explore
    ``sf=gamma`` when ``biasfactor`` is given.

    Parameters
    ----------
    kbt
        Thermal energy; retained for the public signature. The returned
        surface is already in units of ``kBT``.
    period
        Optional per-CV periods. Periodic wrap is applied to ``s - c``.
    biasfactor
        Explore ``gamma`` for vanilla / path-weight diagnostic surfaces.
    backend
        ``auto`` (Torch, CUDA if available), ``torch``, or ``numpy``.
    device
        Torch device when ``backend`` is ``auto`` or ``torch``.

    Returns
    -------
    tuple
        ``(fes_2d_kbt, centers, heights)`` with ``fes_2d_kbt`` shaped
        ``(len(axis_y), len(axis_x))``.
    """
    del kbt
    backend_name = str(backend).strip().lower()
    if backend_name not in JOURNAL_BACKENDS:
        raise ValueError(
            f"unknown journal backend {backend!r}; expected one of {JOURNAL_BACKENDS}",
        )
    if not records:
        raise ValueError("journal_kernel_fes_2d requires at least one deposit")
    if heights is None:
        heights = journal_height_scales(records, rule)
    else:
        heights = np.asarray(heights, dtype=np.float64).ravel()
        if heights.size != len(records):
            raise ValueError(
                f"heights length {heights.size} != n_records {len(records)}",
            )
    centers = np.asarray([tuple(rec.cv[:2]) for rec in records], dtype=np.float64)
    sigmas = np.asarray(
        [tuple(rec.sigma[:2]) if rec.sigma else (1.0, 1.0) for rec in records],
        dtype=np.float64,
    )
    sigmas = np.clip(sigmas, 1.0e-300, None)
    axis_x = np.asarray(axis_x, dtype=np.float64)
    axis_y = np.asarray(axis_y, dtype=np.float64)
    xx, yy = np.meshgrid(axis_x, axis_y, indexing="xy")
    grid = np.stack([xx.ravel(), yy.ravel()], axis=1)
    periods = None
    if period is not None:
        periods = np.asarray(period, dtype=np.float64).reshape(-1)[:2]
    inv_sigma = 1.0 / sigmas
    if backend_name in {"auto", "torch"}:
        raw = _journal_mixture_raw_torch(
            grid,
            centers,
            inv_sigma,
            heights,
            periods,
            deposit_chunk,
            resolve_journal_device(device),
        )
    else:
        raw = _journal_mixture_raw_numpy(
            grid, centers, inv_sigma, heights, periods, deposit_chunk,
        )
    raw = np.maximum(raw, np.finfo(np.float64).tiny)
    name = str(rule).strip().lower()
    scale = 1.0
    if name not in UNBIASED_HEIGHT_RULES and biasfactor is not None:
        scale = float(biasfactor)
    fes = -scale * np.log(raw / float(np.max(raw)))
    return fes.reshape(axis_y.size, axis_x.size), centers, heights


def _journal_mixture_raw(
    grid: np.ndarray,
    centers: np.ndarray,
    inv_sigma: np.ndarray,
    heights: np.ndarray,
    periods: np.ndarray | None,
    deposit_chunk: int | None,
    backend: str,
    device: str | torch.device | None,
) -> np.ndarray:
    """Dispatch unmerged mixture to NumPy or Torch."""
    backend_name = str(backend).strip().lower()
    if backend_name not in JOURNAL_BACKENDS:
        raise ValueError(
            f"unknown journal backend {backend!r}; expected one of {JOURNAL_BACKENDS}",
        )
    if backend_name in {"auto", "torch"}:
        return _journal_mixture_raw_torch(
            grid,
            centers,
            inv_sigma,
            heights,
            periods,
            deposit_chunk,
            resolve_journal_device(device),
        )
    return _journal_mixture_raw_numpy(
        grid, centers, inv_sigma, heights, periods, deposit_chunk,
    )


def journal_kernel_fes_1d(
    records: Sequence[DepositRecord],
    heights: np.ndarray,
    axis: np.ndarray,
    *,
    period: float | None = None,
    deposit_chunk: int | None = None,
    backend: str = "auto",
    device: str | torch.device | None = "auto",
) -> np.ndarray:
    """Unmerged 1-D Gaussian-mixture landscape along the first journaled CV.

    Same mixture as :func:`journal_kernel_fes_2d` with ``zed=1``, ``eps=0``,
    and ``sf=1`` (already-reweighted heights). Returns ``F/kBT`` mintozero.

    Parameters
    ----------
    records, heights
        Journal deposits and the height vector already used for the 2-D
        surface (typically SNIS / MBAR / vanilla scales).
    axis
        Evaluation grid along ``cv[0]``.
    period
        Optional wrap width for the first CV. ``None`` or ``<= 0`` is open.
    backend, device
        Same dispatch as :func:`journal_kernel_fes_2d`.
    """
    if not records:
        raise ValueError("journal_kernel_fes_1d requires at least one deposit")
    heights = np.asarray(heights, dtype=np.float64).ravel()
    if heights.size != len(records):
        raise ValueError(
            f"heights length {heights.size} != n_records {len(records)}",
        )
    centers = np.asarray([float(rec.cv[0]) for rec in records], dtype=np.float64).reshape(-1, 1)
    sigmas = np.asarray(
        [float(rec.sigma[0]) if rec.sigma else 1.0 for rec in records],
        dtype=np.float64,
    )
    sigmas = np.clip(sigmas, 1.0e-300, None).reshape(-1, 1)
    axis = np.asarray(axis, dtype=np.float64).reshape(-1)
    grid = axis.reshape(-1, 1)
    periods = None
    if period is not None and float(period) > 0.0:
        periods = np.asarray([float(period)], dtype=np.float64)
    raw = _journal_mixture_raw(
        grid,
        centers,
        1.0 / sigmas,
        heights,
        periods,
        deposit_chunk,
        backend,
        device,
    )
    raw = np.maximum(raw, np.finfo(np.float64).tiny)
    return -np.log(raw / float(np.max(raw)))
