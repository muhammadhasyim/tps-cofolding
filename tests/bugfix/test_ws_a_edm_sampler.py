"""WS-A bugs 4 & 5: Girsanov effective Heun drift + per-sample corrector skip."""

from __future__ import annotations

import math

import torch

from tps_cofolding.core.bridge import GeometricAdjointSchedule
import tps_cofolding.core.inference.edm_sampler as edm


class _ConstController:
    """Callable controller stub returning a fixed drift regardless of inputs."""

    def __init__(self, c: torch.Tensor) -> None:
        self._c = c

    def __call__(self, x_t, sigma, *, atom_mask=None, network_condition_kwargs=None):
        return self._c.to(x_t.dtype).expand_as(x_t).clone()


def _schedule_and_h1():
    schedule = GeometricAdjointSchedule(sigma_min=0.05, sigma_max=32.0)
    h1 = float(schedule.h(torch.tensor([1.0], dtype=torch.float64)).item())
    return schedule, h1


def test_per_sample_corrector_skip_when_sigma_to_zero():
    """Bug 5: a sample with sigma_to<=0 must use the Euler drift even if other
    batch members still run the Heun corrector."""
    schedule, h1 = _schedule_and_h1()
    torch.manual_seed(0)
    x_t = torch.randn(2, 2, 3, dtype=torch.float64)
    u0 = torch.randn(2, 2, 3, dtype=torch.float64)
    c = torch.full((1, 1, 3), 0.7, dtype=torch.float64)
    controller = _ConstController(c)

    sigma_from = torch.tensor([2.0, 2.0], dtype=torch.float64)
    sigma_to = torch.tensor([1.0, 0.0], dtype=torch.float64)

    x_next = edm.stochastic_heun_sigma_step(
        x_t, sigma_from, sigma_to, u0, controller, schedule, h1,
        stochastic=False, use_heun_corrector=True,
    )

    t_from = edm.t_from_sigma_edm(sigma_from, schedule, h1)
    t_to = edm.t_from_sigma_edm(sigma_to, schedule, h1)
    dk = edm.kappa_between(t_from, t_to, schedule).view(-1, 1, 1)
    a_i = edm.drift_coeff_rho(u0, t_from, schedule)
    a_pred = edm.drift_coeff_rho(controller(x_t, sigma_to), t_to, schedule)

    # Sample 0 (sigma_to>0): Heun corrector.
    exp0 = x_t[0] + 0.5 * (a_i[0] + a_pred[0]) * dk[0]
    # Sample 1 (sigma_to==0): Euler only.
    exp1 = x_t[1] + a_i[1] * dk[1]

    torch.testing.assert_close(x_next[0], exp0, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(x_next[1], exp1, rtol=1e-6, atol=1e-6)
    # And the Euler sample must NOT equal the (wrong) Heun result.
    heun1 = x_t[1] + 0.5 * (a_i[1] + a_pred[1]) * dk[1]
    assert not torch.allclose(x_next[1], heun1, rtol=1e-4, atol=1e-4)


def test_girsanov_uses_effective_heun_drift():
    """Bug 4: the Girsanov log-weight must use the effective Heun drift
    0.5*(a_i + a_pred), not the Euler drift a_i."""
    schedule, h1 = _schedule_and_h1()
    torch.manual_seed(3)
    x_t = torch.randn(1, 3, 3, dtype=torch.float64)
    u0 = torch.randn(1, 3, 3, dtype=torch.float64)
    xi = torch.randn(1, 3, 3, dtype=torch.float64)
    c = torch.full((1, 1, 3), -0.4, dtype=torch.float64)
    controller = _ConstController(c)

    sigma_from = torch.tensor([2.0], dtype=torch.float64)
    sigma_to = torch.tensor([1.0], dtype=torch.float64)

    step = edm.noise_level_step(
        x_t, sigma_from, sigma_to, u0, controller, schedule, h1,
        integrator="heun", stochastic=True, noise=xi, use_heun_corrector=True,
    )

    t_from = edm.t_from_sigma_edm(sigma_from, schedule, h1)
    t_to = edm.t_from_sigma_edm(sigma_to, schedule, h1)
    dk = edm.kappa_between(t_from, t_to, schedule)
    a_i = edm.drift_coeff_rho(u0, t_from, schedule)
    a_pred = edm.drift_coeff_rho(controller(x_t, sigma_to), t_to, schedule)
    u_eff = 0.5 * (a_i + a_pred)
    noise_draw = dk.clamp(min=0.0).sqrt().view(-1, 1, 1) * xi

    expected = edm.girsanov_log_increment_kappa(
        u_eff, torch.zeros_like(u_eff), noise_draw, dk,
    )
    torch.testing.assert_close(step.girsanov_log_w, expected, rtol=1e-6, atol=1e-6)

    # The Euler-drift (buggy) weight must differ from the effective one here.
    euler_w = edm.girsanov_log_increment_kappa(
        a_i, torch.zeros_like(a_i), noise_draw, dk,
    )
    assert not torch.allclose(step.girsanov_log_w, euler_w, rtol=1e-4, atol=1e-4)


def test_kappa_step_skips_corrector_when_sigma_to_zero():
    """kappa-time Heun must match sigma-step gating when sigma_to<=0."""
    schedule, h1 = _schedule_and_h1()
    torch.manual_seed(1)
    x_t = torch.randn(2, 2, 3, dtype=torch.float64)
    u0 = torch.randn(2, 2, 3, dtype=torch.float64)
    c = torch.full((1, 1, 3), 0.55, dtype=torch.float64)
    controller = _ConstController(c)

    sigma_from = torch.tensor([2.0, 2.0], dtype=torch.float64)
    sigma_to = torch.tensor([1.0, 0.0], dtype=torch.float64)
    t_from = edm.t_from_sigma_edm(sigma_from, schedule, h1)
    t_to = edm.t_from_sigma_edm(sigma_to, schedule, h1)

    x_next = edm.stochastic_heun_kappa_step(
        x_t, t_from, t_to, u0, controller, schedule, h1=h1, stochastic=False,
    )

    dk = edm.kappa_between(t_from, t_to, schedule).view(-1, 1, 1)
    a_i = edm.drift_coeff_rho(u0, t_from, schedule)
    safe_sigma_to = torch.where(sigma_to > 0, sigma_to, torch.ones_like(sigma_to))
    u_pred = edm.drift_coeff_rho(controller(x_t + a_i * dk, safe_sigma_to), t_to, schedule)
    exp0 = x_t[0] + 0.5 * (a_i[0] + u_pred[0]) * dk[0]
    exp1 = x_t[1] + a_i[1] * dk[1]

    torch.testing.assert_close(x_next[0], exp0, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(x_next[1], exp1, rtol=1e-6, atol=1e-6)
