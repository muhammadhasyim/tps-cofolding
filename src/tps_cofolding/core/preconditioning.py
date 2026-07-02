"""Karras EDM preconditioning coefficients and bridge-coordinate helpers.

Reference: NVlabs EDM (``third_party/edm/training/networks.py``) and Boltz
``AtomDiffusion``.  Used for adapter head reparameterization; ASBS Eq. 66 loss
is applied on the physical ``d_score`` after ``c_out * F``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import torch
import torch.nn as nn

from tps_cofolding.core.bridge import subtract_com

if TYPE_CHECKING:
    from tps_cofolding.core.bridge import AdjointNoiseSchedule

PrecondForwardMode = Literal["edm", "bms"]
BmsCOutMode = Literal["min", "empirical"]


def _atom_mask_3d(
    atom_mask: torch.Tensor | None,
    coords: torch.Tensor,
) -> torch.Tensor | None:
    """Broadcast ``(N,)`` / ``(1, N)`` masks to ``(B, N, 1)`` for ``coords``."""
    if atom_mask is None:
        return None
    from tps_cofolding.training.shared.atom_mask import expand_atom_mask

    mask_bn = expand_atom_mask(atom_mask, coords.shape[0])
    return mask_bn.unsqueeze(-1).to(coords.dtype)


@dataclass(frozen=True)
class EdmCoeffs:
    """Karras preconditioning scalars at noise level ``sigma``."""

    c_skip: torch.Tensor
    c_out: torch.Tensor
    c_in: torch.Tensor
    c_noise: torch.Tensor
    loss_weight: torch.Tensor


def bms_bridge_scalars(
    sigma: torch.Tensor,
    h1: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(a_sigma, kappa_{1|sigma})`` at EDM noise level ``sigma``.

    Uses the sigma-native closed form from ``docs/asbs_karras_derivation.tex``:
    ``a_sigma = h_1^2 / (sigma^2 + h_1^2)`` and
    ``kappa_{1|sigma} = h_1^2 (1 - a_sigma)``.
    """
    h = float(h1)
    if h <= 0:
        raise ValueError(f"h1 must be positive, got {h1}")
    sig = sigma.reshape(-1).to(dtype=torch.float32)
    sig_sq = sig.pow(2)
    h_sq = h * h
    a_sigma = h_sq / (sig_sq + h_sq)
    kappa_1_sigma = h_sq * (1.0 - a_sigma)
    return a_sigma, kappa_1_sigma


def karras_coeffs_bms(
    sigma: torch.Tensor,
    *,
    h1: float,
    sigma_data: float,
    c_xg: float = 0.0,
    c_out_mode: BmsCOutMode = "min",
    empirical_c_out: torch.Tensor | None = None,
) -> EdmCoeffs:
    """BMS Karras coefficients at EDM noise level ``sigma``.

    Default ``c_xg=0`` and ``c_out_mode='min'`` recover the **approximate**
    skip (independence, ``C_Xg=0``) from ``docs/asbs_karras_derivation.tex``
    §9.7.1.  With ``c_xg != 0``, applies the covariance-corrected skip (§9.7.2).
    With ``c_out_mode='empirical'``, ``c_out`` is taken from a sigma-binned EMA
    table (§9.7.3).

    Parameters
    ----------
    sigma:
        EDM noise levels, shape ``(B,)`` or broadcastable.
    h1:
        ``sqrt(kappa_{1|0})``, positive.
    sigma_data:
        Characteristic data scale (Boltz default 16.0).
    c_xg:
        Scalar ``C_Xg = (1/d) Tr Cov(X_1, nabla E(X_1)/tau)`` for skip correction.
    c_out_mode:
        ``"min"`` — ``(1-a_sigma) c_out^EDM``; ``"empirical"`` — lookup EMA table.
    empirical_c_out:
        Per-sample ``c_out`` when ``c_out_mode='empirical'``, shape ``(B,)``.
    """
    h = float(h1)
    if h <= 0:
        raise ValueError(f"h1 must be positive, got {h1}")
    sd = float(sigma_data)
    if sd <= 0:
        raise ValueError(f"sigma_data must be positive, got {sigma_data}")
    sig = sigma.reshape(-1).to(dtype=torch.float32)
    sig_sq = sig.pow(2)
    sd_sq = sd * sd
    denom = sig_sq + sd_sq
    a_sigma, kappa_1_sigma = bms_bridge_scalars(sig, h)
    cxg = float(c_xg)
    c_skip = (sd_sq + a_sigma * sig_sq - a_sigma * kappa_1_sigma * cxg) / denom
    c_out_edm = sig * sd / denom.sqrt()
    if c_out_mode == "empirical":
        if empirical_c_out is None:
            raise ValueError(
                "karras_coeffs_bms: empirical_c_out required when c_out_mode='empirical'",
            )
        c_out = empirical_c_out.reshape(-1).to(dtype=torch.float32).clamp(min=1e-12)
    elif c_out_mode == "min":
        c_out = (1.0 - a_sigma) * c_out_edm
    else:
        raise ValueError(f"c_out_mode must be 'min' or 'empirical', got {c_out_mode!r}")
    c_in = 1.0 / denom.sqrt()
    c_noise = sig.clamp(min=1e-12).log() / 4.0
    loss_weight = 1.0 / c_out.pow(2).clamp(min=1e-12)
    return EdmCoeffs(
        c_skip=c_skip,
        c_out=c_out,
        c_in=c_in,
        c_noise=c_noise,
        loss_weight=loss_weight,
    )


def karras_coeffs_bms_cov(
    sigma: torch.Tensor,
    *,
    h1: float,
    sigma_data: float,
    c_xg: float = 0.0,
    c_out_mode: BmsCOutMode = "min",
    empirical_c_out: torch.Tensor | None = None,
) -> EdmCoeffs:
    """Thin wrapper for covariance-corrected BMS coefficients."""
    return karras_coeffs_bms(
        sigma,
        h1=h1,
        sigma_data=sigma_data,
        c_xg=c_xg,
        c_out_mode=c_out_mode,
        empirical_c_out=empirical_c_out,
    )


def estimate_c_xg_batch(
    x1: torch.Tensor,
    grad_e_over_tau: torch.Tensor,
    atom_mask: torch.Tensor | None = None,
) -> float:
    """Trace-averaged ``C_Xg = (1/d) Tr Cov(X_1, nabla E(X_1)/tau)``.

    Inputs are detached; returns a Python float for EMA updates.
    """
    x = subtract_com(x1.detach(), atom_mask)
    g = subtract_com(grad_e_over_tau.detach(), atom_mask)
    batch_size = x.shape[0]
    x_flat = x.reshape(batch_size, -1)
    g_flat = g.reshape(batch_size, -1)
    x_center = x_flat - x_flat.mean(dim=0, keepdim=True)
    g_center = g_flat - g_flat.mean(dim=0, keepdim=True)
    # C_Xg = (1/d) Tr Cov(X_1, g) = (1/d) sum_i (1/B) sum_b x_c*g_c, i.e. the
    # mean over BOTH the batch and coordinate axes.  A separate ``.mean()`` over
    # coordinates followed by ``/dim`` double-divides by d.
    cov_trace = (x_center * g_center).mean()
    return float(cov_trace.item())


def estimate_sigma_e_sq_batch(
    grad_e_over_tau: torch.Tensor,
    atom_mask: torch.Tensor | None = None,
) -> float:
    """Per-coordinate ``Var(nabla E(X_1)/tau)`` trace average for z-hat BMS precond."""
    g = subtract_com(grad_e_over_tau.detach(), atom_mask)
    batch_size = g.shape[0]
    g_flat = g.reshape(batch_size, -1)
    g_center = g_flat - g_flat.mean(dim=0, keepdim=True)
    # (1/d) Tr Var = mean over both the batch and coordinate axes; a coordinate
    # ``.mean()`` followed by ``/dim`` would divide by d twice.
    var_trace = g_center.pow(2).mean()
    return float(var_trace.item())


def _per_sample_n_real(
    batch_size: int,
    n_atoms: int,
    n_dims: int,
    atom_mask: torch.Tensor | None,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    if atom_mask is not None:
        from tps_cofolding.training.shared.atom_mask import expand_atom_mask

        mask_bn = expand_atom_mask(atom_mask, batch_size)
        return mask_bn.float().sum(dim=1).clamp(min=1.0) * float(n_dims)
    return torch.full(
        (batch_size,),
        float(n_atoms * n_dims),
        dtype=dtype,
        device=device,
    )


def estimate_sigma_e_sq_per_sample(
    grad_e_over_tau: torch.Tensor,
    atom_mask: torch.Tensor | None = None,
) -> float:
    """Spatial mean ``(1/d) E[||nabla E(X_1)/tau||^2]`` averaged over batch rows.

    Diagnostic helper only — **not** a substitute for ``estimate_sigma_e_sq_batch``
    (cross-sample Var). For single-conformer overfit, batch Var is correctly zero.
    """
    g = subtract_com(grad_e_over_tau.detach(), atom_mask)
    batch_size = g.shape[0]
    n_real = _per_sample_n_real(
        batch_size,
        g.shape[1],
        g.shape[2],
        atom_mask,
        device=g.device,
        dtype=g.dtype,
    )
    g_flat = g.reshape(batch_size, -1)
    per_sample = g_flat.pow(2).sum(dim=1) / n_real.to(g_flat.device)
    return float(per_sample.mean().item())


def estimate_c_xg_per_sample(
    x1: torch.Tensor,
    grad_e_over_tau: torch.Tensor,
    atom_mask: torch.Tensor | None = None,
) -> float:
    """Spatial mean ``(1/d) E[X_1 · nabla E(X_1)/tau]`` averaged over batch rows.

    Diagnostic helper only — **not** a substitute for ``estimate_c_xg_batch``.
    """
    x = subtract_com(x1.detach(), atom_mask)
    g = subtract_com(grad_e_over_tau.detach(), atom_mask)
    batch_size = x.shape[0]
    n_real = _per_sample_n_real(
        batch_size,
        x.shape[1],
        x.shape[2],
        atom_mask,
        device=x.device,
        dtype=x.dtype,
    )
    x_flat = x.reshape(batch_size, -1)
    g_flat = g.reshape(batch_size, -1)
    per_sample = (x_flat * g_flat).sum(dim=1) / n_real.to(x_flat.device)
    return float(per_sample.mean().item())


def zhat_bridge_s_x(
    a_sigma: torch.Tensor,
    *,
    h1: float,
    sigma_data: float,
) -> torch.Tensor:
    """Per-coordinate bridge-state variance ``S_x`` from ``docs/asbs_karras_derivation.tex`` §zhat."""
    h_sq = float(h1) ** 2
    sd_sq = float(sigma_data) ** 2
    return h_sq * (1.0 - a_sigma) + a_sigma.pow(2) * sd_sq


def _zhat_coeffs_from_moments(
    sigma: torch.Tensor,
    *,
    s_z: torch.Tensor,
    cov_zx: torch.Tensor,
    h1: float,
    sigma_data: float,
    eps: float = 1e-12,
) -> BmsControlCoeffs:
    """Shared z-hat skip/out assembly from target variance and cross-covariance."""
    sig = sigma.reshape(-1).to(dtype=torch.float32)
    batch = sig.shape[0]
    dev = sig.device
    a_sigma, _kappa_1 = bms_bridge_scalars(sig, h1)
    s_x = zhat_bridge_s_x(a_sigma, h1=h1, sigma_data=sigma_data).clamp(min=eps)
    c_in = 1.0 / s_x.sqrt()
    c_skip = cov_zx / s_x
    residual = (s_z - cov_zx.pow(2) / s_x).clamp(min=eps)
    c_out = residual.sqrt()
    c_noise = bms_control_c_noise(sig, sigma_data=sigma_data)
    zeros = torch.zeros(batch, device=dev, dtype=torch.float32)
    return BmsControlCoeffs(
        c_in=c_in,
        c_skip=c_skip,
        c_out=c_out,
        c_noise=c_noise,
        mu_x=zeros,
        mu_z=zeros,
    )


def karras_coeffs_zhat_bm(
    sigma: torch.Tensor,
    *,
    h1: float,
    sigma_data: float,
    eps: float = 1e-12,
) -> BmsControlCoeffs:
    """Analytical z-hat BM coefficients (§``sec:zhat-precond`` in derivation notes)."""
    h = float(h1)
    sd = float(sigma_data)
    if h <= 0 or sd <= 0:
        raise ValueError(f"h1 and sigma_data must be positive, got h1={h1}, sigma_data={sigma_data}")
    sig = sigma.reshape(-1).to(dtype=torch.float32)
    a_sigma, _kappa_1 = bms_bridge_scalars(sig, h)
    h_sq = h * h
    sd_sq = sd * sd
    one_minus_a = (1.0 - a_sigma).clamp(min=eps)
    sqrt_a = a_sigma.sqrt()
    s_z = a_sigma * (sd_sq * one_minus_a + h_sq) / (h_sq * one_minus_a)
    cov_zx = sqrt_a / h * (a_sigma * sd_sq - h_sq)
    return _zhat_coeffs_from_moments(
        sig,
        s_z=s_z,
        cov_zx=cov_zx,
        h1=h,
        sigma_data=sd,
        eps=eps,
    )


def karras_coeffs_zhat_bms(
    sigma: torch.Tensor,
    *,
    h1: float,
    sigma_data: float,
    c_xg: float = 0.0,
    sigma_e_sq: float = 0.0,
    eps: float = 1e-12,
) -> BmsControlCoeffs:
    """Analytical z-hat BMS coefficients with optional ``C_Xg`` / ``sigma_E^2`` corrections."""
    h = float(h1)
    sd = float(sigma_data)
    if h <= 0 or sd <= 0:
        raise ValueError(f"h1 and sigma_data must be positive, got h1={h1}, sigma_data={sigma_data}")
    sig = sigma.reshape(-1).to(dtype=torch.float32)
    a_sigma, _kappa_1 = bms_bridge_scalars(sig, h)
    h_sq = h * h
    sd_sq = sd * sd
    cxg = float(c_xg)
    sig_e = float(sigma_e_sq)
    sqrt_a = a_sigma.sqrt()
    s_z = (
        a_sigma / h_sq * (sd_sq + (1.0 + a_sigma).pow(2) * h_sq)
        + h_sq * a_sigma.pow(3) * sig_e
        - 2.0 * a_sigma.pow(2) * cxg
    )
    cov_zx = (
        sqrt_a
        / h
        * (a_sigma * sd_sq - (1.0 - a_sigma.pow(2)) * h_sq - a_sigma.pow(2) * h_sq * cxg)
    )
    return _zhat_coeffs_from_moments(
        sig,
        s_z=s_z,
        cov_zx=cov_zx,
        h1=h,
        sigma_data=sd,
        eps=eps,
    )


def bms_target_residual_rms_sq(
    residual: torch.Tensor,
    atom_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Per-sample ``(1/d) ||residual||^2`` for ``c_out`` EMA updates."""
    res = residual.detach()
    mask_3d = _atom_mask_3d(atom_mask, res)
    if mask_3d is not None:
        res = res * mask_3d
        from tps_cofolding.training.shared.atom_mask import expand_atom_mask

        n_atoms = expand_atom_mask(atom_mask, res.shape[0]).float().sum(dim=1).clamp(min=1.0)
        per_sample = (res.pow(2).sum(dim=(1, 2))) / (n_atoms * 3.0)
    else:
        per_sample = res.pow(2).mean(dim=(1, 2))
    return per_sample


def _resolve_sigma_batch(
    sigma: torch.Tensor | float,
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    if isinstance(sigma, float):
        return torch.full((batch_size,), float(sigma), device=device, dtype=torch.float32)
    sig = sigma.reshape(-1).to(device=device, dtype=torch.float32)
    if sig.shape[0] == 1 and batch_size > 1:
        sig = sig.expand(batch_size)
    return sig[:batch_size]


def _score_model_r_update(
    diffusion: nn.Module,
    y_t: torch.Tensor,
    sigma: torch.Tensor,
    network_condition_kwargs: dict[str, Any],
) -> torch.Tensor:
    """Return raw head ``r_update`` using Boltz ``c_in`` / ``c_noise`` input scaling."""
    if hasattr(diffusion, "raw_network_forward"):
        out = diffusion.raw_network_forward(
            y_t,
            sigma,
            network_condition_kwargs=network_condition_kwargs,
        )
        if isinstance(out, dict):
            return out["r_update"]
        return out

    batch_size = y_t.shape[0]
    padded_sigma = sigma.view(-1, 1, 1)
    c_in_fn = getattr(diffusion, "c_in")
    c_noise_fn = getattr(diffusion, "c_noise")
    c_in = c_in_fn(padded_sigma).to(dtype=y_t.dtype)
    c_noise = c_noise_fn(sigma)
    score_model = getattr(diffusion, "score_model", None)
    if score_model is None:
        raise AttributeError("diffusion module has no score_model for raw forward")

    net_out = score_model(
        r_noisy=c_in * y_t,
        times=c_noise,
        **network_condition_kwargs,
    )
    if isinstance(net_out, dict):
        return net_out["r_update"]
    return net_out


def _assembly_coeffs(
    sigma: torch.Tensor,
    *,
    precond_mode: PrecondForwardMode,
    h1: float,
    sigma_data: float,
    c_xg: float = 0.0,
    c_out_mode: BmsCOutMode = "min",
    empirical_c_out: torch.Tensor | None = None,
) -> EdmCoeffs:
    if precond_mode == "bms":
        return karras_coeffs_bms(
            sigma,
            h1=h1,
            sigma_data=sigma_data,
            c_xg=c_xg,
            c_out_mode=c_out_mode,
            empirical_c_out=empirical_c_out,
        )
    if precond_mode == "edm":
        return karras_coeffs(sigma, sigma_data=sigma_data)
    raise ValueError(f"precond_mode must be 'edm' or 'bms', got {precond_mode!r}")


def preconditioned_score_forward(
    diffusion: nn.Module,
    y_t: torch.Tensor,
    sigma: torch.Tensor | float,
    *,
    network_condition_kwargs: dict[str, Any],
    precond_mode: PrecondForwardMode = "edm",
    h1: float,
    sigma_data: float,
    c_xg: float = 0.0,
    c_out_mode: BmsCOutMode = "min",
    empirical_c_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Call F_net with Boltz input scaling; assemble ``x_hat`` with chosen coeffs.

    ``c_in`` and ``c_noise`` always come from the Boltz diffusion module so the
    pretrained score head sees the same scaled input regardless of ``precond_mode``.
    Only ``c_skip`` and ``c_out`` in the output assembly differ between EDM and BMS.

    Parameters
    ----------
    diffusion:
        Boltz ``AtomDiffusion`` (or compatible stub with ``score_model``,
        ``raw_network_forward``, and ``c_in`` / ``c_noise``).
    y_t:
        Recentred network input, shape ``(B, N, 3)``.
    sigma:
        EDM noise levels, shape ``(B,)`` or scalar.
    network_condition_kwargs:
        Passed through to ``score_model``.
    precond_mode:
        ``"edm"`` — standard Karras assembly; ``"bms"`` — §9.7 BMS-optimal
        ``c_skip`` / ``c_out``.
    h1:
        ``sqrt(kappa_{1|0})``; required for ``precond_mode="bms"``.
    sigma_data:
        Characteristic data scale (Boltz default 16.0).

    Returns
    -------
    x_hat:
        Denoised endpoint prediction, shape ``(B, N, 3)``.
    r_update:
        Raw score-model head output before outer assembly.
    """
    if precond_mode == "bms" and float(h1) <= 0:
        raise ValueError(f"h1 must be positive for precond_mode='bms', got {h1}")
    batch_size = y_t.shape[0]
    sig = _resolve_sigma_batch(sigma, batch_size, y_t.device)
    r_update = _score_model_r_update(diffusion, y_t, sig, network_condition_kwargs)
    co = _assembly_coeffs(
        sig,
        precond_mode=precond_mode,
        h1=h1,
        sigma_data=sigma_data,
        c_xg=c_xg,
        c_out_mode=c_out_mode,
        empirical_c_out=empirical_c_out,
    )
    c_skip = co.c_skip.view(batch_size, 1, 1).to(dtype=y_t.dtype)
    c_out = co.c_out.view(batch_size, 1, 1).to(dtype=y_t.dtype)
    x_hat = c_skip * y_t + c_out * r_update
    return x_hat, r_update


def karras_coeffs(
    sigma: torch.Tensor,
    *,
    sigma_data: float,
) -> EdmCoeffs:
    """Return EDM ``c_skip``, ``c_out``, ``c_in``, ``c_noise``, and ``lambda(sigma)``."""
    sd = float(sigma_data)
    if sd <= 0:
        raise ValueError(f"sigma_data must be positive, got {sigma_data}")
    sig = sigma.reshape(-1).to(dtype=torch.float32)
    sig_sq = sig.pow(2)
    sd_sq = sd * sd
    denom = sig_sq + sd_sq
    c_skip = sd_sq / denom
    c_out = sig * sd / denom.sqrt()
    c_in = 1.0 / denom.sqrt()
    c_noise = sig.clamp(min=1e-12).log() / 4.0
    loss_weight = denom / (sig * sd).pow(2).clamp(min=1e-12)
    return EdmCoeffs(
        c_skip=c_skip,
        c_out=c_out,
        c_in=c_in,
        c_noise=c_noise,
        loss_weight=loss_weight,
    )


def sigma_edm_from_a(a_t: torch.Tensor, h1: float) -> torch.Tensor:
    """``sigma_edm = h(1) * sqrt((1 - a) / a)`` (Boltz adjoint controller convention)."""
    a = a_t.reshape(-1).clamp(min=1e-12, max=1.0 - 1e-12)
    h = float(h1)
    return h * ((1.0 - a) / a).sqrt()


def a_t_from_sigma_edm(sigma_edm: torch.Tensor, h1: float) -> torch.Tensor:
    """Inverse of :func:`sigma_edm_from_a`: ``a = h1^2 / (sigma^2 + h1^2)``."""
    h = float(h1)
    if h <= 0:
        raise ValueError(f"h1 must be positive, got {h1}")
    sig_sq = sigma_edm.reshape(-1).pow(2)
    return (h * h / (sig_sq + h * h)).clamp(min=1e-12, max=1.0 - 1e-12)


def t_from_sigma_edm(
    sigma_edm: torch.Tensor,
    schedule: AdjointNoiseSchedule,
    h1: float,
) -> torch.Tensor:
    """Map EDM noise level to bridge time via ``a_t`` inverse."""
    from tps_cofolding.core.bridge import _a_t_to_t_approx

    a_t = a_t_from_sigma_edm(sigma_edm, h1)
    return _a_t_to_t_approx(a_t, schedule)


def sample_edm_training_sigma(
    batch_size: int,
    device: torch.device,
    *,
    P_mean: float = -1.2,
    P_std: float = 1.2,
    sigma_min: float,
    sigma_max: float,
) -> torch.Tensor:
    """Log-normal ``sigma`` sampler (EDM ``EDMLoss``)."""
    if sigma_min <= 0 or sigma_max <= sigma_min:
        raise ValueError(
            f"require 0 < sigma_min < sigma_max, got ({sigma_min}, {sigma_max})"
        )
    rnd = torch.randn(batch_size, device=device, dtype=torch.float32)
    sigma = (rnd * float(P_std) + float(P_mean)).exp()
    return sigma.clamp(min=float(sigma_min), max=float(sigma_max))


def edm_sigma_ladder(
    num_steps: int,
    *,
    sigma_min: float,
    sigma_max: float,
    rho: float = 7.0,
    device: torch.device | None = None,
) -> torch.Tensor:
    """EDM rho-discretization ladder (``num_steps`` sigmas ending at 0)."""
    if num_steps < 1:
        raise ValueError(f"num_steps must be >= 1, got {num_steps}")
    idx = torch.arange(num_steps, dtype=torch.float64, device=device)
    if num_steps == 1:
        ramp = torch.zeros(1, dtype=torch.float64, device=device)
    else:
        ramp = idx / (num_steps - 1)
    sigmas = (
        sigma_max ** (1.0 / rho)
        + ramp * (sigma_min ** (1.0 / rho) - sigma_max ** (1.0 / rho))
    ) ** rho
    out = torch.cat([sigmas, torch.zeros(1, dtype=torch.float64, device=device)])
    return out.to(dtype=torch.float32)


def bridge_time_grid_from_edm_sigmas(
    sigmas: torch.Tensor,
    schedule: AdjointNoiseSchedule,
    h1: float,
) -> torch.Tensor:
    """Map an EDM sigma ladder (excluding terminal 0) to bridge times ``t``."""
    sig = sigmas.reshape(-1)
    if sig.numel() < 2:
        raise ValueError("sigmas must have at least two entries (including terminal 0)")
    positive = sig[:-1].clamp(min=1e-12)
    return t_from_sigma_edm(positive, schedule, h1)


def karras_noise_scale_ladder(
    num_steps: int,
    *,
    s_min: float,
    s_max: float,
    rho: float = 7.0,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Increasing Karras grid in total noise scale ``s`` (length ``num_steps + 1``).

    ``s_i = (s_min^{1/rho} + (i/N)(s_max^{1/rho} - s_min^{1/rho}))^rho`` with ``i=0..N``.
    """
    if num_steps < 1:
        raise ValueError(f"num_steps must be >= 1, got {num_steps}")
    if s_max < s_min:
        raise ValueError(f"require s_max >= s_min, got ({s_min}, {s_max})")
    idx = torch.arange(num_steps + 1, dtype=torch.float64, device=device)
    ramp = idx / float(num_steps)
    s_lo = max(float(s_min), 0.0)
    s_hi = float(s_max)
    if s_hi == s_lo:
        out = torch.full((num_steps + 1,), s_hi, dtype=torch.float64, device=device)
        return out.to(dtype=torch.float32)
    ladder = (
        s_lo ** (1.0 / rho)
        + ramp * (s_hi ** (1.0 / rho) - s_lo ** (1.0 / rho))
    ) ** rho
    return ladder.to(dtype=torch.float32)


def kappa_grid_from_noise_scale(
    s_grid: torch.Tensor,
    sigma_init: float,
) -> torch.Tensor:
    """``kappa_i = s_i^2 - sigma_init^2`` (accumulated process variance)."""
    sig0_sq = float(sigma_init) ** 2
    return s_grid.reshape(-1).pow(2) - sig0_sq


def build_karras_kappa_time_grid(
    n_steps: int,
    schedule: AdjointNoiseSchedule,
    *,
    sigma_init: float = 0.0,
    rho: float = 7.0,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Monotone bridge ``t`` grid from Karras spacing in accumulated noise scale.

    Uses total marginal std ``s = sqrt(sigma_init^2 + kappa_{t|0})`` with
    ``s_min = sigma_init`` and ``s_max = sqrt(sigma_init^2 + kappa_{1|0})``.
    """
    from tps_cofolding.core.bridge import t_from_kappa_t0

    kappa_10 = float(schedule.kappa_1_given_0().item())
    sig0 = max(float(sigma_init), 0.0)
    s_min = sig0
    s_max = math.sqrt(sig0 * sig0 + kappa_10)
    s_grid = karras_noise_scale_ladder(
        n_steps,
        s_min=s_min,
        s_max=s_max,
        rho=rho,
        device=device,
    )
    kappa_grid = kappa_grid_from_noise_scale(s_grid, sig0).clamp(min=0.0, max=kappa_10)
    t_grid = t_from_kappa_t0(kappa_grid, schedule)

    eps = 1e-7
    keep = [0]
    for i in range(1, t_grid.numel()):
        if float(t_grid[i] - t_grid[keep[-1]]) > eps:
            keep.append(i)
    if keep[-1] != t_grid.numel() - 1:
        keep.append(t_grid.numel() - 1)
    t_out = t_grid[keep]
    if float(t_out[0]) > eps:
        t_out = torch.cat(
            [torch.zeros(1, dtype=t_out.dtype, device=t_out.device), t_out],
            dim=0,
        )
    if float(t_out[-1]) < 1.0 - eps:
        t_out = torch.cat(
            [t_out, torch.ones(1, dtype=t_out.dtype, device=t_out.device)],
            dim=0,
        )
    return t_out


def build_edm_bridge_time_grid(
    n_steps: int,
    schedule: AdjointNoiseSchedule,
    h1: float,
    *,
    sigma_min: float,
    sigma_max: float,
    rho: float = 7.0,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Monotone bridge ``t`` grid from EDM sigma ladder (length ``n_steps + 1``)."""
    sigmas = edm_sigma_ladder(
        n_steps,
        sigma_min=sigma_min,
        sigma_max=sigma_max,
        rho=rho,
        device=device,
    )
    t_inner = bridge_time_grid_from_edm_sigmas(sigmas, schedule, h1)
    t0 = torch.zeros(1, device=t_inner.device, dtype=t_inner.dtype)
    t1 = torch.ones(1, device=t_inner.device, dtype=t_inner.dtype)
    grid = torch.cat([t0, t_inner.sort().values, t1], dim=0)
    grid = grid.unique(sorted=True)
    if grid[0].item() != 0.0:
        grid = torch.cat([t0.to(grid), grid], dim=0)
    if grid[-1].item() != 1.0:
        grid = torch.cat([grid, t1.to(grid)], dim=0)
    return grid


def bms_control_c_noise(
    sigma: torch.Tensor,
    *,
    sigma_data: float = 16.0,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Boltz-native time embedding for BMS/bm_control score head input.

    Matches upstream ``AtomDiffusion.c_noise``: ``log(sigma / sigma_data) / 4``.

    Parameters
    ----------
    sigma:
        EDM noise levels (positive), any shape.
    sigma_data:
        Boltz characteristic data scale (default 16 Å).
    eps:
        Floor for numerical stability before log.

    Returns
    -------
    c_noise:
        ``log(sigma / sigma_data) / 4``, same shape as ``sigma``.
    """
    sd = float(sigma_data)
    if sd <= 0:
        raise ValueError(f"sigma_data must be positive, got {sigma_data}")
    return (sigma.clamp(min=eps).to(dtype=torch.float32) / sd).log() / 4.0


@dataclass(frozen=True)
class BmsControlCoeffs:
    """Bridge-native control-regression preconditioning scalars.

    All tensors are shape ``(B,)`` float32.
    """

    c_in: torch.Tensor
    c_skip: torch.Tensor
    c_out: torch.Tensor
    c_noise: torch.Tensor
    mu_x: torch.Tensor
    mu_z: torch.Tensor


def compute_bms_control_batch_stats(
    x_t: torch.Tensor,
    z: torch.Tensor,
    atom_mask: torch.Tensor | None = None,
) -> dict[str, float]:
    """Compute scalar trace statistics from a batch of ``(X_t, z)`` pairs.

    Returns a dict with keys ``mu_x``, ``mu_z``, ``s_x_sq``, ``s_z_sq``,
    ``c_xz`` — Python floats suitable for EMA updates.

    Parameters
    ----------
    x_t:
        Bridge states ``(B, N, 3)`` detached.
    z:
        Scaled control targets ``(B, N, 3)`` detached.
    atom_mask:
        Real-atom mask ``(B, N)``; ``None`` means all atoms real.
    """
    x = x_t.detach().float()
    zt = z.detach().float()
    mask_3d = _atom_mask_3d(atom_mask, x)
    if mask_3d is not None:
        x = x * mask_3d
        zt = zt * mask_3d
        from tps_cofolding.training.shared.atom_mask import expand_atom_mask

        n_elem = (
            expand_atom_mask(atom_mask, x.shape[0]).float().sum(dim=1).clamp(min=1.0) * 3.0
        )
        mask_bn = expand_atom_mask(atom_mask, x.shape[0])
        mask_flat = (
            mask_bn.unsqueeze(-1).expand(-1, -1, x.shape[2]).reshape(x.shape[0], -1).float()
        )
    else:
        b, n, d = x.shape
        n_elem = torch.full((b,), float(n * d), device=x.device, dtype=torch.float32)
        mask_flat = None

    x_flat = x.reshape(x.shape[0], -1)
    z_flat = zt.reshape(zt.shape[0], -1)
    # Center each row (sample) by its OWN spatial mean, not a single scalar
    # global mean.  Using per-row means makes s_x_sq / s_z_sq / c_xz the true
    # per-sample trace variances/covariance averaged over the batch.
    mu_x_row = x_flat.sum(dim=1) / n_elem
    mu_z_row = z_flat.sum(dim=1) / n_elem
    x_c = x_flat - mu_x_row.unsqueeze(1)
    z_c = z_flat - mu_z_row.unsqueeze(1)
    if mask_flat is not None:
        # Re-mask so padded entries (now equal to -mu_row) do not contribute.
        x_c = x_c * mask_flat
        z_c = z_c * mask_flat
    mu_x_batch = mu_x_row.mean().item()
    mu_z_batch = mu_z_row.mean().item()
    s_x_sq = ((x_c.pow(2).sum(dim=1)) / n_elem).mean().item()
    s_z_sq = ((z_c.pow(2).sum(dim=1)) / n_elem).mean().item()
    c_xz = ((x_c * z_c).sum(dim=1) / n_elem).mean().item()
    return {
        "mu_x": mu_x_batch,
        "mu_z": mu_z_batch,
        "s_x_sq": s_x_sq,
        "s_z_sq": s_z_sq,
        "c_xz": c_xz,
    }


def bms_control_coeffs_from_stats(
    mu_x: float,
    mu_z: float,
    s_x_sq: float,
    s_z_sq: float,
    c_xz: float,
    sigma: torch.Tensor,
    *,
    sigma_data: float = 16.0,
    eps: float = 1e-6,
) -> BmsControlCoeffs:
    """Compute bridge-native control preconditioning coefficients from EMA stats.

    Implements the least-squares derivation from
    ``docs/bms_preconditioning_tsm.tex`` §ref{sec:coeff-derivation}:

    - ``c_in  = 1 / sqrt(s_x_sq + eps)``
    - ``c_skip = c_xz / (s_x_sq + eps)``
    - ``c_out  = sqrt(max(s_z_sq - c_xz^2 / (s_x_sq + eps), eps))``
    - ``c_noise = log(sigma / sigma_data) / 4``  (Boltz-native)

    Parameters
    ----------
    mu_x, mu_z:
        Scalar trace means of bridge state and scaled control.
    s_x_sq, s_z_sq:
        Scalar trace variances of bridge state and scaled control.
    c_xz:
        Scalar trace cross-covariance of bridge state and scaled control.
    sigma:
        Per-sample EDM noise levels shape ``(B,)``.
    eps:
        Numerical safety floor for denominators.
    """
    denom = float(s_x_sq) + float(eps)
    c_in_val = 1.0 / math.sqrt(denom)
    c_skip_val = float(c_xz) / denom
    residual_var = max(float(s_z_sq) - float(c_xz) ** 2 / denom, float(eps))
    c_out_val = math.sqrt(residual_var)

    batch = sigma.shape[0] if sigma.dim() > 0 else 1
    dev = sigma.device
    dtype = torch.float32
    c_in_t = torch.full((batch,), c_in_val, device=dev, dtype=dtype)
    c_skip_t = torch.full((batch,), c_skip_val, device=dev, dtype=dtype)
    c_out_t = torch.full((batch,), c_out_val, device=dev, dtype=dtype)
    mu_x_t = torch.full((batch,), mu_x, device=dev, dtype=dtype)
    mu_z_t = torch.full((batch,), mu_z, device=dev, dtype=dtype)
    c_noise_t = bms_control_c_noise(sigma, sigma_data=float(sigma_data))
    return BmsControlCoeffs(
        c_in=c_in_t,
        c_skip=c_skip_t,
        c_out=c_out_t,
        c_noise=c_noise_t,
        mu_x=mu_x_t,
        mu_z=mu_z_t,
    )


__all__ = [
    "BmsCOutMode",
    "BmsControlCoeffs",
    "EdmCoeffs",
    "PrecondForwardMode",
    "a_t_from_sigma_edm",
    "bms_bridge_scalars",
    "bms_control_c_noise",
    "bms_control_coeffs_from_stats",
    "bms_target_residual_rms_sq",
    "bridge_time_grid_from_edm_sigmas",
    "build_edm_bridge_time_grid",
    "build_karras_kappa_time_grid",
    "compute_bms_control_batch_stats",
    "edm_sigma_ladder",
    "estimate_c_xg_batch",
    "estimate_c_xg_per_sample",
    "estimate_sigma_e_sq_batch",
    "estimate_sigma_e_sq_per_sample",
    "karras_coeffs_zhat_bm",
    "karras_coeffs_zhat_bms",
    "zhat_bridge_s_x",
    "kappa_grid_from_noise_scale",
    "karras_coeffs",
    "karras_coeffs_bms",
    "karras_coeffs_bms_cov",
    "karras_noise_scale_ladder",
    "preconditioned_score_forward",
    "sample_edm_training_sigma",
    "sigma_edm_from_a",
    "t_from_sigma_edm",
]
