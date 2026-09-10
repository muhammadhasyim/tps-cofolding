"""FES from OPES kernel state (PLUMED ``FES_from_State.py``).

GPU path: delegate to :meth:`TorchOPESBias.fes_state_grid`.
CPU path: reference implementation for golden tests.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any, Sequence

import numpy as np
import torch
from scipy import ndimage

from tps_cofolding.physics.bias.opes_gpu import TorchOPESBias


def fes_scale_factor_from_state(bias_state: dict[str, Any]) -> float:
    """``sf = gamma`` (explore) or ``1`` (convergence)."""
    bf = bias_state.get("biasfactor", 1.0)
    if bf == "inf" or (isinstance(bf, float) and math.isinf(bf)):
        return 1.0
    if bool(bias_state.get("explore", False)):
        return float(bf)
    return 1.0


def zed_denominator_from_state(bias_state: dict[str, Any]) -> float:
    zed = float(bias_state["zed"])
    kde_norm = float(
        bias_state.get("kde_norm", bias_state.get("counter", 1.0)),
    )
    return zed * kde_norm


def _kernel_sum_cpu(
    bias_state: dict[str, Any],
    points: np.ndarray,
    *,
    period: np.ndarray | None = None,
) -> np.ndarray:
    kernels = bias_state.get("kernels") or []
    if not kernels:
        return np.zeros(points.shape[0], dtype=np.float64)
    centers = np.asarray([k["center"] for k in kernels], dtype=np.float64)
    sigmas = np.asarray([k["sigma"] for k in kernels], dtype=np.float64)
    heights = np.asarray([k["height"] for k in kernels], dtype=np.float64)
    if centers.ndim == 1:
        centers = centers.reshape(-1, 1)
        sigmas = sigmas.reshape(-1, 1)
    cutoff = float(bias_state["kernel_cutoff"])
    val_at_cutoff = math.exp(-0.5 * cutoff * cutoff)
    delta = points[:, np.newaxis, :] - centers[np.newaxis, :, :]
    if period is not None:
        ad = np.abs(delta)
        delta = np.minimum(ad, period.reshape(1, 1, -1) - ad)
    delta = delta / sigmas[np.newaxis, :, :]
    norm2 = (delta * delta).sum(axis=2)
    mask = norm2 < cutoff * cutoff
    gauss = np.exp(-0.5 * norm2) - val_at_cutoff
    gauss = np.maximum(gauss, 0.0) * mask
    return (gauss * heights[np.newaxis, :]).sum(axis=1)


def prob_grid_from_state_cpu(
    bias_state: dict[str, Any],
    grid_cv: np.ndarray,
    *,
    period: np.ndarray | None = None,
) -> np.ndarray:
    """CPU reference: ``prob = KDE/(Zed*norm) + epsilon``."""
    grid_cv = np.asarray(grid_cv, dtype=np.float64)
    if grid_cv.ndim == 1:
        grid_cv = grid_cv.reshape(1, -1)
    raw = _kernel_sum_cpu(bias_state, grid_cv, period=period)
    eps = float(bias_state["epsilon"])
    return raw / zed_denominator_from_state(bias_state) + eps


def fes_state_grid_cpu(
    bias_state: dict[str, Any],
    grid_cv: np.ndarray,
    *,
    mintozero: bool = True,
    period: np.ndarray | None = None,
) -> np.ndarray:
    """CPU reference F/kBT (PLUMED ``FES_from_State``)."""
    prob = prob_grid_from_state_cpu(bias_state, grid_cv, period=period)
    sf = fes_scale_factor_from_state(bias_state)
    ref = float(prob.max()) if mintozero else 1.0
    ref = max(ref, np.finfo(np.float64).tiny)
    return (-sf * np.log(prob / ref)).astype(np.float64)


def fes_state_grid(
    bias: TorchOPESBias | dict[str, Any],
    grid_cv: torch.Tensor,
    *,
    mintozero: bool = True,
    period: torch.Tensor | None = None,
    nlist_cutoff: float | None = None,
) -> torch.Tensor:
    """GPU F/kBT grid; single device tensor in/out.

    Parameters
    ----------
    bias
        :class:`TorchOPESBias` or checkpoint ``state_dict`` (loaded on ``grid_cv`` device).
    grid_cv
        Shape ``(P, ndim)`` on target device.
    nlist_cutoff
        If set and ``n_kernels`` is large, use neighbor list within this
        Mahalanobis radius (per-kernel sigma) before summing.
    """
    if isinstance(bias, dict):
        device = grid_cv.device
        dtype = grid_cv.dtype
        bias = TorchOPESBias.from_state_dict(bias, device=device, dtype=dtype)

    kernel_indices = None
    if nlist_cutoff is not None and bias.n_kernels > 0:
        kernel_indices = _nlist_indices_for_grid(bias, grid_cv, nlist_cutoff)

    return bias.fes_state_grid(
        grid_cv, mintozero=mintozero, period=period, kernel_indices=kernel_indices,
    )


def _leading_cv_batch(
    bias: TorchOPESBias | dict[str, Any],
    cv: torch.Tensor,
) -> torch.Tensor:
    """Shape ``(B, ndim)``, slicing dump extras past the leading kernel width."""
    if isinstance(bias, dict):
        raw_ndim = bias.get("ndim", cv.shape[-1] if cv.dim() > 0 else 1)
        ndim = max(1, int(raw_ndim))
    else:
        ndim = max(1, int(bias.ndim))
    if cv.dim() == 0:
        return cv.reshape(1, 1)
    if cv.dim() == 1:
        if ndim == 1:
            return cv.reshape(-1, 1)
        return cv.reshape(1, -1)[:, :ndim]
    return cv[:, :ndim]


def fes_state_point(
    bias: TorchOPESBias | dict[str, Any],
    cv: torch.Tensor,
    *,
    mintozero: bool = False,
    period: torch.Tensor | None = None,
) -> torch.Tensor:
    """Pointwise ``F/kBT`` on leading CVs. Default ``mintozero=False``.

    A singleton with ``mintozero=True`` sets ``ref = p(s)`` so ``F ≡ 0``
    and must not be used for autodiff of the CV force.
    """
    grid = _leading_cv_batch(bias, cv)
    return fes_state_grid(bias, grid, mintozero=mintozero, period=period)


def prob_grid_from_state(
    bias: TorchOPESBias | dict[str, Any],
    grid_cv: torch.Tensor,
    *,
    period: torch.Tensor | None = None,
) -> torch.Tensor:
    """GPU probability grid ``(P,)``."""
    if isinstance(bias, dict):
        bias = TorchOPESBias.from_state_dict(
            bias, device=grid_cv.device, dtype=grid_cv.dtype,
        )
    return bias.prob_grid(grid_cv, period=period)


def meshgrid_2d(
    axis0: np.ndarray,
    axis1: np.ndarray,
) -> tuple[torch.Tensor, tuple[int, int]]:
    """Build flattened ``(P, 2)`` grid and ``(ny, nx)`` shape."""
    xx, yy = np.meshgrid(axis0, axis1, indexing="xy")
    flat = np.stack([xx.ravel(), yy.ravel()], axis=1)
    return flat, (len(axis1), len(axis0))


def fes_state_grid_2d(
    bias: TorchOPESBias | dict[str, Any],
    axis0: np.ndarray,
    axis1: np.ndarray,
    *,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float64,
    mintozero: bool = True,
    cv_period: np.ndarray | Sequence[float] | None = None,
) -> np.ndarray:
    """Evaluate 2D FES; one GPU pass then single ``.cpu().numpy()``."""
    flat, shape = meshgrid_2d(axis0, axis1)
    grid_t = torch.as_tensor(flat, device=device, dtype=dtype)
    period_t: torch.Tensor | None = None
    if cv_period is not None:
        period_t = torch.as_tensor(cv_period, device=device, dtype=dtype)
    elif isinstance(bias, dict):
        raw_period = bias.get("cv_period")
        if raw_period is not None:
            period_t = torch.as_tensor(raw_period, device=device, dtype=dtype)
    elif hasattr(bias, "cv_period") and bias.cv_period is not None:
        period_t = torch.as_tensor(bias.cv_period, device=device, dtype=dtype)
    fes = fes_state_grid(
        bias,
        grid_t,
        mintozero=mintozero,
        period=period_t,
    )
    return fes.detach().cpu().numpy().reshape(shape)


def meshgrid_3d(
    axis_rho: np.ndarray,
    axis_theta: np.ndarray,
    axis_phi: np.ndarray,
) -> tuple[torch.Tensor, tuple[int, int, int]]:
    """Build flattened ``(P, 3)`` grid and ``(n_phi, n_theta, n_rho)`` shape."""
    xx, yy, zz = np.meshgrid(axis_rho, axis_theta, axis_phi, indexing="xy")
    flat = np.stack([xx.ravel(), yy.ravel(), zz.ravel()], axis=1)
    return flat, (len(axis_theta), len(axis_rho), len(axis_phi))


def fes_state_grid_3d(
    bias: TorchOPESBias | dict[str, Any],
    axis_rho: np.ndarray,
    axis_theta: np.ndarray,
    axis_phi: np.ndarray,
    *,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float64,
    mintozero: bool = True,
) -> np.ndarray:
    """Evaluate 3-D FES on ``(rho, theta, phi)`` with periodic ``theta``/``phi``."""
    flat, shape = meshgrid_3d(axis_rho, axis_theta, axis_phi)
    grid_t = torch.as_tensor(flat, device=device, dtype=dtype)
    theta_span = float(axis_theta[-1] - axis_theta[0]) if len(axis_theta) > 1 else math.pi
    phi_span = float(axis_phi[-1] - axis_phi[0]) if len(axis_phi) > 1 else 2.0 * math.pi
    if len(axis_phi) > 1 and phi_span < math.pi:
        phi_span = 2.0 * math.pi
    # Non-periodic rho: use a huge period so min-image does not wrap.
    period = torch.tensor([1.0e12, theta_span, phi_span], device=grid_t.device, dtype=grid_t.dtype)
    fes = fes_state_grid(
        bias,
        grid_t,
        mintozero=mintozero,
        period=period,
    )
    return fes.detach().cpu().numpy().reshape(shape)


@dataclasses.dataclass(frozen=True)
class PocketPathway:
    """One connected low-free-energy region in a 3-D FES grid."""

    label: int
    n_voxels: int
    f_min_kbt: float
    f_mean_kbt: float
    centroid_rho: float
    centroid_theta: float
    centroid_phi: float
    indices: tuple[tuple[int, int, int], ...]


def extract_pocket_pathways(
    fes_3d: np.ndarray,
    threshold_kbt: float,
    *,
    axis_rho: np.ndarray | None = None,
    axis_theta: np.ndarray | None = None,
    axis_phi: np.ndarray | None = None,
) -> list[PocketPathway]:
    """Return connected components with ``F <= min(F) + threshold_kbt``."""
    fes = np.asarray(fes_3d, dtype=np.float64)
    if fes.ndim != 3:
        raise ValueError(f"fes_3d must be 3-D, got shape {fes.shape}")
    finite = np.isfinite(fes)
    if not finite.any():
        return []
    f_min = float(np.min(fes[finite]))
    mask = finite & (fes <= f_min + float(threshold_kbt))
    if not mask.any():
        return []

    structure = np.ones((3, 3, 3), dtype=np.int8)
    labels, n_labels = ndimage.label(mask, structure=structure)
    if n_labels == 0:
        return []

    n_theta, n_rho, n_phi = fes.shape
    rho_axis = (
        np.asarray(axis_rho, dtype=np.float64)
        if axis_rho is not None
        else np.arange(n_rho, dtype=np.float64)
    )
    theta_axis = (
        np.asarray(axis_theta, dtype=np.float64)
        if axis_theta is not None
        else np.arange(n_theta, dtype=np.float64)
    )
    phi_axis = (
        np.asarray(axis_phi, dtype=np.float64)
        if axis_phi is not None
        else np.arange(n_phi, dtype=np.float64)
    )

    pathways: list[PocketPathway] = []
    for label in range(1, n_labels + 1):
        component = labels == label
        n_voxels = int(component.sum())
        if n_voxels == 0:
            continue
        vals = fes[component]
        itheta, irho, iphi = np.nonzero(component)
        pathways.append(
            PocketPathway(
                label=label,
                n_voxels=n_voxels,
                f_min_kbt=float(np.min(vals)),
                f_mean_kbt=float(np.mean(vals)),
                centroid_rho=float(np.mean(rho_axis[irho])),
                centroid_theta=float(np.mean(theta_axis[itheta])),
                centroid_phi=float(np.mean(phi_axis[iphi])),
                indices=tuple(
                    (int(i), int(j), int(k))
                    for i, j, k in zip(itheta, irho, iphi, strict=True)
                ),
            ),
        )
    pathways.sort(key=lambda p: (p.f_min_kbt, -p.n_voxels))
    return pathways


def _nlist_indices_for_grid(
    bias: TorchOPESBias,
    grid_cv: torch.Tensor,
    cutoff_mult: float,
) -> torch.Tensor | None:
    """Indices of kernels within ``cutoff_mult * max(sigma)`` of grid bounding box."""
    if bias.n_kernels == 0:
        return None
    c = bias._active_centers()
    s = bias._active_sigmas()
    gmin = grid_cv.min(dim=0).values
    gmax = grid_cv.max(dim=0).values
    reach = cutoff_mult * s.max(dim=1).values * bias.kernel_cutoff
    in_box = (
        (c >= gmin.unsqueeze(0) - reach.unsqueeze(1)).all(dim=1)
        & (c <= gmax.unsqueeze(0) + reach.unsqueeze(1)).all(dim=1)
    )
    idx = torch.nonzero(in_box, as_tuple=False).squeeze(-1)
    if idx.numel() == 0:
        return None
    if idx.numel() == bias.n_kernels:
        return None
    return idx
