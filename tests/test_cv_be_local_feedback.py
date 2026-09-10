"""Min-energy local feedback: Ja = λ e; Euclidean Jᵀ e does not."""

from __future__ import annotations

import torch

from tps_cofolding.backends.boltz.gpu_core import coords_for_compiled_network
from tps_cofolding.evaluation.tps.doob_bridge import (
    local_feedback_extra_shift,
    local_feedback_log_rn,
)
from tps_cofolding.physics.tilt import log_rn_increment


def _anisotropic_cv(coords: torch.Tensor) -> torch.Tensor:
    """``s0 = x00 + 2 x10``, ``s1 = x01``. Accepts ``(B, N, 3)``."""
    return torch.stack(
        [coords[:, 0, 0] + 2.0 * coords[:, 1, 0], coords[:, 0, 1]],
        dim=-1,
    )


def test_linear_cv_ja_equals_lambda_e() -> None:
    x_hat = torch.zeros(3, 2, 3, dtype=torch.float64)
    s_hat = _anisotropic_cv(x_hat)
    s_star = torch.tensor(
        [[0.5, -0.2], [0.1, 0.0], [-0.3, 0.4]],
        dtype=torch.float64,
    )
    q_m = 0.25
    tau = 1.0
    tau_min = 0.0
    a = local_feedback_extra_shift(
        x_hat,
        s_star,
        _anisotropic_cv,
        q_m=q_m,
        tau_m=tau,
        tau_min=tau_min,
    )
    assert a.shape == x_hat.shape
    x = x_hat.detach().clone().requires_grad_(True)
    s = _anisotropic_cv(x)
    j_a0 = torch.autograd.grad(s[:, 0].sum(), x, retain_graph=True)[0]
    j_a1 = torch.autograd.grad(s[:, 1].sum(), x)[0]
    j_times_a = torch.stack(
        [(j_a0 * a).sum(dim=(-2, -1)), (j_a1 * a).sum(dim=(-2, -1))],
        dim=-1,
    )
    lam = q_m / (tau + tau_min)
    e = s_star - s_hat
    torch.testing.assert_close(j_times_a, lam * e)


def test_jt_e_does_not_satisfy_bridge_identity() -> None:
    x_hat = torch.zeros(1, 2, 3, dtype=torch.float64, requires_grad=True)
    s_star = torch.tensor([[1.0, 1.0]], dtype=torch.float64)
    s = _anisotropic_cv(x_hat)
    g0 = torch.autograd.grad(s[:, 0].sum(), x_hat, retain_graph=True)[0]
    g1 = torch.autograd.grad(s[:, 1].sum(), x_hat)[0]
    e = s_star - s.detach()
    naive = e[:, 0, None, None] * g0 + e[:, 1, None, None] * g1
    j_naive = torch.stack(
        [(g0 * naive).sum(dim=(-2, -1)), (g1 * naive).sum(dim=(-2, -1))],
        dim=-1,
    )
    assert not torch.allclose(j_naive, e, atol=1e-6)


def test_batched_feedback_matches_sequential() -> None:
    x_hat = torch.randn(4, 3, 3, dtype=torch.float64)
    s_star = torch.randn(4, 2, dtype=torch.float64)
    kwargs = dict(q_m=0.4, tau_m=2.0, tau_min=0.05, cv_fn=_anisotropic_cv)
    batched = local_feedback_extra_shift(x_hat, s_star, **kwargs)
    parts = [
        local_feedback_extra_shift(x_hat[i : i + 1], s_star[i : i + 1], **kwargs)
        for i in range(4)
    ]
    torch.testing.assert_close(batched, torch.cat(parts, dim=0))


def test_feedback_uses_leading_two_when_cv_fn_is_wider() -> None:
    """Study cv_fn may return dump CVs; BE target s* is only the leading pair."""

    def wide_cv(coords: torch.Tensor) -> torch.Tensor:
        lead = _anisotropic_cv(coords)
        extra = torch.zeros(coords.shape[0], 4, dtype=coords.dtype, device=coords.device)
        extra[:, 0] = coords[:, 0, 2]
        return torch.cat([lead, extra], dim=-1)

    x_hat = torch.zeros(2, 2, 3, dtype=torch.float64)
    s_star = torch.tensor([[0.4, -0.1], [0.2, 0.3]], dtype=torch.float64)
    a_wide = local_feedback_extra_shift(
        x_hat, s_star, wide_cv, q_m=0.25, tau_m=1.0, tau_min=0.0,
    )
    a_lead = local_feedback_extra_shift(
        x_hat, s_star, _anisotropic_cv, q_m=0.25, tau_m=1.0, tau_min=0.0,
    )
    assert a_wide.shape == x_hat.shape
    torch.testing.assert_close(a_wide, a_lead)


def test_compiled_network_coords_downcast_float64() -> None:
    x64 = torch.zeros(1, 2, 3, dtype=torch.float64)
    x32 = torch.zeros(1, 2, 3, dtype=torch.float32)
    assert coords_for_compiled_network(x64).dtype == torch.float32
    assert coords_for_compiled_network(x32).dtype == torch.float32


def test_feedback_shift_keeps_coord_dtype_when_cv_is_float64() -> None:
    """Study CVs may upcast to float64; Mode-G shift must stay on the coord dtype.

    Compiled Boltz + autocast bfloat16 does not downcast float64. A float64
    extra_shift promotes the Heun state and the next denoiser call dies.
    """

    def cv_float64(coords: torch.Tensor) -> torch.Tensor:
        return _anisotropic_cv(coords.to(dtype=torch.float64))

    x_hat = torch.zeros(2, 2, 3, dtype=torch.float32)
    s_star = torch.tensor([[0.4, -0.1], [0.2, 0.3]], dtype=torch.float32)
    shift = local_feedback_extra_shift(
        x_hat, s_star, cv_float64, q_m=0.25, tau_m=1.0, tau_min=0.0,
    )
    assert shift.dtype == x_hat.dtype
    assert shift.shape == x_hat.shape


def test_guide_rn_matches_log_rn_increment() -> None:
    a = torch.randn(2, 4, 3, dtype=torch.float64)
    r = torch.randn(2, 4, 3, dtype=torch.float64)
    q = 0.3
    torch.testing.assert_close(
        local_feedback_log_rn(a, r, q),
        log_rn_increment(a, r, q),
    )
