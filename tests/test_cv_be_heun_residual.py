"""Omitted Heun Jacobian in Mode-G Girsanov grows with |a|."""

from __future__ import annotations

import torch

from tps_cofolding.evaluation.tps.doob_bridge import heun_omitted_logdet_residual
from tps_cofolding.physics.tilt import log_rn_increment


def test_omitted_heun_logdet_grows_with_guide_shift() -> None:
    """Linear reverse velocity ``v = −α x`` makes Heun affine in ``dW``.

    Mode G scores ``N(μ + a, q I)``. The corrector depends on ``dW``, so the
    true map has an extra ``log|det(I + ∂x_next/∂dW − I)|`` vs Euler. The
    residual vs ``log_rn_increment`` increases with ``||a||``.
    """
    alpha = 0.8
    h = -0.15
    q = 0.2
    x = torch.tensor([[0.3, -0.1, 0.0]], dtype=torch.float64).reshape(1, 1, 3)
    dW = torch.tensor([[0.05, 0.02, -0.01]], dtype=torch.float64).reshape(1, 1, 3)
    shifts = [0.05, 0.25, 1.0]
    residuals = []
    for scale in shifts:
        a = torch.full_like(x, scale)
        omitted = heun_omitted_logdet_residual(
            x, dW, a, alpha=alpha, h_sigma=h, q=q,
        )
        euler = log_rn_increment(a, dW, q)
        residuals.append(float((omitted - euler).abs().mean()))
    assert residuals[0] < residuals[1] < residuals[2]
