"""Optional OPES steering drift for stochastic-Heun TPS (disabled by default)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

from tps_cofolding.physics.tilt import OPESSteerTilt


def make_opes_steer_guide_fn(
    opes_bias: Any,
    cv_fn: Callable[[torch.Tensor], torch.Tensor],
    *,
    lambda_t: float,
) -> Callable[[torch.Tensor, int], torch.Tensor] | None:
    """Build a ``guide_fn`` for :meth:`BoltzSamplerCore.generate_segment`.

    Returns ``None`` when ``lambda_t <= 0`` so tube/shoot paths stay unbiased.
    """
    if float(lambda_t) <= 0.0:
        return None
    if not hasattr(opes_bias, "evaluate_with_grad"):
        raise ValueError(
            "opes_steer_lambda > 0 requires a torch OPES bias with evaluate_with_grad",
        )

    def _guide(x: torch.Tensor, step_idx: int) -> torch.Tensor:
        del step_idx
        lam = float(lambda_t)
        frame = x
        if frame.ndim == 3 and frame.shape[0] == 1:
            coords = frame.squeeze(0)
        elif frame.ndim == 2:
            coords = frame
        else:
            raise ValueError(f"guide_fn expected (B,N,3) or (N,3); got {tuple(frame.shape)}")
        _v, grad_coords = opes_bias.evaluate_with_grad(coords, cv_fn)
        grad_b = -grad_coords / float(getattr(opes_bias, "kbt", 1.0))
        tilt = OPESSteerTilt(grad_b=grad_b, lambda_t=lam)
        h = 1.0
        return tilt.drift_shift(
            x=x,
            mu_base=x,
            score=torch.zeros_like(x),
            h=h,
            sigma=0.0,
            step_index=step_idx,
            n_steps=1,
        )

    return _guide
