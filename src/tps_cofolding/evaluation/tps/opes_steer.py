"""Optional OPES steering as a controlled Brownian-noise proposal.

``guide_fn`` returns the mean ``u_j`` of the stochastic-Heun Brownian
increment.  The Heun map itself stays unchanged; the exact latent
``log p(dW)/q_u(dW)`` correction is evaluated from the stored realised noise.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

from tps_cofolding.evaluation.tps.fkc_steer import sync_steer_kernel_bank
from tps_cofolding.evaluation.tps.opes_steer_rn import _steer_shift, _step_variance


def make_opes_steer_guide_fn(
    opes_bias: Any,
    cv_fn: Callable[[torch.Tensor], torch.Tensor],
    *,
    lambda_t: float,
    sigmas: torch.Tensor | None = None,
    noise_scale: float = 1.0,
) -> Callable[[torch.Tensor, int], torch.Tensor] | None:
    """Build a latent-noise-mean ``guide_fn`` for stochastic Heun.

    Returns ``None`` when ``lambda_t <= 0`` so tube/shoot paths use the base
    Brownian law. ``sigmas`` is the EDM ladder (length ``n_steps+1``).  The
    controller scale uses the actual guided-noise covariance
    ``h_j = noise_scale^2 (sigma_j^2 - sigma_{j+1}^2)``.

    The closure holds the live bias object and rereads its kernel bank on
    every call after each MC deposit / merge.
    """
    if float(lambda_t) <= 0.0:
        return None
    if not hasattr(opes_bias, "evaluate_with_grad"):
        raise ValueError(
            "opes_steer_lambda > 0 requires a torch OPES bias with evaluate_with_grad",
        )
    if sigmas is None:
        raise ValueError("opes_steer_lambda > 0 requires sigmas for step variance h_j")

    sync_steer_kernel_bank(opes_bias)
    sigma_l = torch.as_tensor(sigmas)
    lam = float(lambda_t)
    c = float(noise_scale)

    def _guide(x: torch.Tensor, step_idx: int) -> torch.Tensor:
        h_j = _step_variance(sigma_l, int(step_idx), noise_scale=c)
        sigma_j = (
            float(sigma_l[int(step_idx)])
            if int(step_idx) < int(sigma_l.shape[0])
            else 0.0
        )
        return _steer_shift(
            coords=x,
            opes_bias=opes_bias,
            cv_fn=cv_fn,
            lambda_t=lam,
            h_j=h_j,
            sigma=sigma_j,
            step_idx=int(step_idx),
        )

    return _guide
