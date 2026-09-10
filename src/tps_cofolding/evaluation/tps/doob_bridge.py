"""Closed-loop min-energy CV feedback for controlled latent noise.

The controller returns the mean ``u_m`` of the Brownian increment used by the
unchanged stochastic-Heun map.  This is deliberately *not* an ``extra_shift``
of the resulting coordinates.  With ``dW ~ N(u_m, Q_m)`` the exact discrete
proposal correction is the Gaussian latent ratio ``log p(dW)/q_u(dW)``.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import torch

from tps_cofolding.physics.tilt import log_rn_increment

__all__ = [
    "heun_omitted_logdet_residual",
    "local_feedback_extra_shift",
    "local_feedback_log_rn",
    "local_feedback_noise_mean",
    "make_local_feedback_guide_fn",
]


def _period_wrap(delta: torch.Tensor, period: torch.Tensor | None) -> torch.Tensor:
    if period is None:
        return delta
    per = period.to(device=delta.device, dtype=delta.dtype).reshape(1, -1)
    return delta - per * torch.round(delta / per.clamp(min=1e-12))


def _jac_rows(
    cv_fn: Callable[[torch.Tensor], torch.Tensor],
    x_hat: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # generate_segment runs under inference_mode; reopen a grad tape for J.
    with torch.inference_mode(False), torch.enable_grad():
        work = x_hat.detach().clone().requires_grad_(True)
        s = cv_fn(work)
        if s.dim() == 1:
            s = s.unsqueeze(0)
        s = s.to(dtype=work.dtype)
        g0 = torch.autograd.grad(s[:, 0].sum(), work, retain_graph=True)[0]
        g1 = torch.autograd.grad(s[:, 1].sum(), work)[0]
        return s.detach(), g0.detach(), g1.detach()


def _solve_2x2(
    c00: torch.Tensor,
    c01: torch.Tensor,
    c11: torch.Tensor,
    e: torch.Tensor,
) -> torch.Tensor:
    det = c00 * c11 - c01 * c01
    inv00 = c11 / det
    inv11 = c00 / det
    inv01 = -c01 / det
    u0 = inv00 * e[:, 0] + inv01 * e[:, 1]
    u1 = inv01 * e[:, 0] + inv11 * e[:, 1]
    return torch.stack([u0, u1], dim=-1)


def local_feedback_noise_mean(
    x_hat: torch.Tensor,
    s_star: torch.Tensor,
    cv_fn: Callable[[torch.Tensor], torch.Tensor],
    *,
    q_m: float | torch.Tensor,
    tau_m: float | torch.Tensor,
    tau_min: float = 1e-8,
    eps: float = 1e-8,
    period: torch.Tensor | None = None,
) -> torch.Tensor:
    """Minimum-energy latent-noise mean ``u = λ J^T(JJ^T+eps I)^-1 e``.

    ``lambda = q_m / (tau_m + tau_min)`` is the VE bridge fraction.  Because
    the same shifted Brownian increment enters both the Heun predictor and
    corrector, this controller is only a local efficiency approximation to the
    exact Doob bridge; the MH/SMC correction remains exact in latent space.
    """
    s_hat, g0, g1 = _jac_rows(cv_fn, x_hat)
    n_lead = int(s_star.shape[-1])
    if n_lead != 2:
        raise ValueError(f"local feedback currently requires 2 leading CVs; got {n_lead}")
    if int(s_hat.shape[-1]) < n_lead:
        raise ValueError(
            f"cv_fn returned {int(s_hat.shape[-1])} CVs; need at least {n_lead} for s*"
        )
    s_hat = s_hat[..., :n_lead]
    lead_period = period
    if lead_period is not None:
        lead_period = lead_period.to(device=s_hat.device, dtype=s_hat.dtype).reshape(-1)[:n_lead]
    e = _period_wrap(
        s_star.to(dtype=s_hat.dtype, device=s_hat.device) - s_hat,
        lead_period,
    )
    c00 = (g0 * g0).sum(dim=(-2, -1)) + float(eps)
    c11 = (g1 * g1).sum(dim=(-2, -1)) + float(eps)
    c01 = (g0 * g1).sum(dim=(-2, -1))
    coeff = _solve_2x2(c00, c01, c11, e)
    q_t = torch.as_tensor(q_m, dtype=x_hat.dtype, device=x_hat.device)
    tau_t = torch.as_tensor(tau_m, dtype=x_hat.dtype, device=x_hat.device)
    lam = q_t / (tau_t + float(tau_min))
    while lam.dim() < 1:
        lam = lam.unsqueeze(0)
    if int(lam.shape[0]) == 1 and int(x_hat.shape[0]) > 1:
        lam = lam.expand(int(x_hat.shape[0]))
    direction = coeff[:, 0, None, None] * g0 + coeff[:, 1, None, None] * g1
    return (direction * lam.reshape(-1, 1, 1)).to(dtype=x_hat.dtype, device=x_hat.device)


# Compatibility name for callers/tests from the first terminal-MALA implementation.
# Its semantics are now the latent-noise mean, not a coordinate displacement.
def local_feedback_extra_shift(*args, **kwargs) -> torch.Tensor:
    return local_feedback_noise_mean(*args, **kwargs)


def local_feedback_log_rn(
    u: torch.Tensor,
    dW: torch.Tensor,
    q_m: float | torch.Tensor,
) -> torch.Tensor:
    """Exact ``log p(dW)/q_u(dW)`` for equal-covariance Gaussian latent laws."""
    return log_rn_increment(u, dW, q_m)


def make_local_feedback_guide_fn(
    s_star: torch.Tensor,
    cv_fn: Callable[[torch.Tensor], torch.Tensor],
    sigmas: torch.Tensor,
    *,
    tau_min: float = 1e-8,
    eps: float = 1e-8,
    period: torch.Tensor | None = None,
) -> Callable[[torch.Tensor, int], torch.Tensor]:
    """``guide_fn(x, step)`` returning the Brownian increment mean ``u_m``."""
    sigma_l = torch.as_tensor(sigmas).reshape(-1)
    sigma_l2 = float(sigma_l[-1] ** 2)

    def _guide(x: torch.Tensor, step_idx: int) -> torch.Tensor:
        j = int(step_idx)
        if j < 0 or j + 1 >= int(sigma_l.shape[0]):
            return torch.zeros_like(x)
        q_m = float(sigma_l[j] ** 2 - sigma_l[j + 1] ** 2)
        tau_m = float(sigma_l[j] ** 2 - sigma_l2)
        target = s_star.to(device=x.device, dtype=x.dtype)
        if int(target.shape[0]) == 1 and int(x.shape[0]) > 1:
            target = target.expand(int(x.shape[0]), -1)
        return local_feedback_noise_mean(
            x,
            target,
            cv_fn,
            q_m=q_m,
            tau_m=tau_m,
            tau_min=float(tau_min),
            eps=float(eps),
            period=period,
        )

    return _guide


def heun_omitted_logdet_residual(
    x: torch.Tensor,
    dW: torch.Tensor,
    a: torch.Tensor,
    *,
    alpha: float,
    h_sigma: float,
    q: float,
) -> torch.Tensor:
    """Diagnostic: old coordinate-space Euler RN minus exact linear-Heun RN.

    Production guidance no longer uses this coordinate-space correction; it is
    retained to guard against accidentally reintroducing ``extra_shift`` based
    Hastings factors.
    """
    del x
    scale = 1.0 - 0.5 * float(alpha) * float(h_sigma)
    approx = log_rn_increment(a, dW, float(q))
    n_dof = float(dW[0].numel())
    exact_var = (scale * scale) * float(q)
    exact = log_rn_increment(a, dW, exact_var) + n_dof * math.log(abs(scale))
    return approx - exact
