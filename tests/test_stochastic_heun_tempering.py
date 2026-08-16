"""Reverse-SDE Euler / stochastic Heun: 2 v_PF drift, same ΔW in the predictor."""

from __future__ import annotations

import math

import pytest
import torch

from tps_cofolding.backends.boltz.gpu_core import BoltzSamplerCore
from tps_cofolding.backends.boltz.stochastic_heun import (
    _affine_gamma_update,
    pf_velocity,
    reverse_sde_brownian,
    reverse_sde_euler_maruyama_step,
    reverse_sde_heun_corrector,
    reverse_sde_heun_predictor,
    reverse_sde_heun_step,
    reverse_sde_sigma_increment,
    reverse_sde_step_variance,
    reverse_sde_velocity,
)
from tps_cofolding.physics.tilt import (
    log_rn_increment,
    score_tempering_log_weight_from_stats,
)
from tests.mock_boltz_diffusion import MockDiffusion, ShrinkingMockDiffusion


def test_reverse_sde_step_variance() -> None:
    assert reverse_sde_step_variance(2.0, 1.0) == pytest.approx(3.0)
    with pytest.raises(ValueError, match="positive"):
        reverse_sde_step_variance(1.0, 1.0)


def test_pf_velocity_is_x_minus_d_over_sigma() -> None:
    x = torch.tensor([[[2.0, 0.0, 0.0]]])
    denoised = torch.tensor([[[0.5, 0.0, 0.0]]])
    assert torch.allclose(pf_velocity(x, denoised, 2.0), torch.tensor([[[0.75, 0.0, 0.0]]]))


def test_reverse_sde_velocity_is_two_times_pf_at_lambda_one() -> None:
    x = torch.randn(1, 4, 3)
    denoised = 0.4 * x
    v_pf = pf_velocity(x, denoised, 1.5)
    v_sde = reverse_sde_velocity(x, denoised, 1.5, diffusion_scale=1.0)
    v_ode = reverse_sde_velocity(x, denoised, 1.5, diffusion_scale=0.0)
    assert torch.allclose(v_sde, 2.0 * v_pf)
    assert torch.allclose(v_ode, v_pf)


def test_euler_maruyama_matches_boxed_reverse_sde() -> None:
    """x + 2(x-D)/σ (σ'−σ) + √(σ²−σ'²) z."""
    torch.manual_seed(0)
    x = torch.randn(2, 5, 3)
    denoised = 0.3 * x
    sigma, sigma_next = 2.0, 1.25
    z = torch.randn_like(x)
    x_next, base_eps, *_ = reverse_sde_euler_maruyama_step(
        x, denoised, sigma, sigma_next, z=z,
    )
    h = sigma_next - sigma
    q = sigma**2 - sigma_next**2
    v = 2.0 * (x - denoised) / sigma
    expected = x + h * v + math.sqrt(q) * z
    assert torch.allclose(x_next, expected, atol=1e-6)
    assert torch.allclose(base_eps, math.sqrt(q) * z)


def test_lambda_zero_euler_is_probability_flow() -> None:
    x = torch.randn(1, 3, 3)
    denoised = 0.2 * x
    sigma, sigma_next = 1.8, 1.1
    z = torch.randn_like(x)
    x_next, base_eps, *_ = reverse_sde_euler_maruyama_step(
        x, denoised, sigma, sigma_next, diffusion_scale=0.0, z=z,
    )
    h = sigma_next - sigma
    expected = x + h * (x - denoised) / sigma
    assert torch.allclose(x_next, expected, atol=1e-6)
    assert torch.allclose(base_eps, math.sqrt(sigma**2 - sigma_next**2) * z)
    assert torch.allclose(x_next, x + h * pf_velocity(x, denoised, sigma))


def test_heun_predictor_includes_the_same_brownian_increment() -> None:
    torch.manual_seed(2)
    x = torch.randn(1, 6, 3)
    denoised = 0.5 * x
    sigma, sigma_next = 1.6, 1.1
    z = torch.randn_like(x)
    x_pred, v0, dW, h, q, z_out = reverse_sde_heun_predictor(
        x, denoised, sigma, sigma_next, z=z,
    )
    assert z_out is z
    assert h == pytest.approx(sigma_next - sigma)
    assert q == pytest.approx(sigma**2 - sigma_next**2)
    assert torch.allclose(v0, 2.0 * (x - denoised) / sigma)
    assert torch.allclose(dW, math.sqrt(q) * z)
    assert torch.allclose(x_pred, x + h * v0 + dW)


def test_heun_corrector_uses_noisy_second_velocity() -> None:
    """x_next − ΔW still depends on z through v(x_pred)."""
    torch.manual_seed(3)
    x = torch.randn(1, 4, 3)
    d0 = 0.25 * x
    sigma, sigma_next = 2.0, 1.4
    z = torch.randn_like(x)
    x_pred, v0, dW, h, q, _ = reverse_sde_heun_predictor(
        x, d0, sigma, sigma_next, z=z,
    )
    d1 = 0.25 * x_pred
    v1 = reverse_sde_velocity(x_pred, d1, sigma_next)
    x_next, *_ = reverse_sde_heun_corrector(x, v0, v1, h, dW, q)
    x_det_pred = x + h * v0
    v1_wrong = reverse_sde_velocity(x_det_pred, 0.25 * x_det_pred, sigma_next)
    x_wrong, *_ = reverse_sde_heun_corrector(x, v0, v1_wrong, h, dW, q)
    assert not torch.allclose(x_next, x_wrong, atol=1e-5)
    expected = x + 0.5 * h * (v0 + v1) + dW
    assert torch.allclose(x_next, expected, atol=1e-6)


def test_heun_skips_second_eval_at_sigma_zero() -> None:
    torch.manual_seed(4)
    x = torch.randn(1, 3, 3)
    denoised = 0.4 * x
    z = torch.randn_like(x)
    calls: list[float] = []

    def _denoise(state: torch.Tensor, sigma: float) -> torch.Tensor:
        calls.append(float(sigma))
        return 0.4 * state

    x_next, *_ = reverse_sde_heun_step(
        x, denoised, 0.8, 0.0, denoise=_denoise, z=z,
    )
    x_pred, v0, dW, h, _q, _ = reverse_sde_heun_predictor(
        x, denoised, 0.8, 0.0, z=z,
    )
    assert calls == []
    assert torch.allclose(x_next, x_pred)
    assert torch.allclose(x_next, x + h * v0 + dW)


def test_gamma_one_small_h_heun_matches_euler() -> None:
    torch.manual_seed(5)
    x = torch.randn(1, 6, 3)
    denoised = 0.5 * x
    sigma, sigma_next = 1.0, 1.0 - 1e-4
    z = torch.randn_like(x)
    x_heun, *_ = reverse_sde_heun_step(
        x,
        denoised,
        sigma,
        sigma_next,
        denoise=lambda state, _s: 0.5 * state,
        z=z,
    )
    x_euler, *_ = reverse_sde_euler_maruyama_step(
        x, denoised, sigma, sigma_next, z=z,
    )
    assert torch.allclose(x_heun, x_euler, atol=5e-4, rtol=0.0)


def test_affine_gamma_update_per_row_gamma_changes_only_row_1() -> None:
    """A (B,) γ vector must match two scalar-γ updates stacked on the batch."""
    torch.manual_seed(11)
    x = torch.randn(2, 5, 3)
    v = torch.randn(2, 5, 3)
    dW = torch.randn(2, 5, 3)
    h, q = -0.4, 0.75
    gammas = torch.tensor([1.0, 0.85])
    x_vec, _d_vec, lin_vec, quad_vec = _affine_gamma_update(
        x, v, h, dW, q, score_scale=gammas, noise_scale=1.0, c_gate=1.0, mask=None,
    )
    for row, gamma in enumerate((1.0, 0.85)):
        x_ref, _d_ref, lin_ref, quad_ref = _affine_gamma_update(
            x[row : row + 1],
            v[row : row + 1],
            h,
            dW[row : row + 1],
            q,
            score_scale=gamma,
            noise_scale=1.0,
            c_gate=1.0,
            mask=None,
        )
        assert torch.allclose(x_vec[row : row + 1], x_ref, atol=1e-6)
        assert torch.allclose(lin_vec[row : row + 1], lin_ref, atol=1e-6)
        assert torch.allclose(quad_vec[row : row + 1], quad_ref, atol=1e-6)
    assert not torch.allclose(x_vec[0], x_vec[1], atol=1e-5)


def test_gamma_tilt_girsanov_matches_lq_on_shared_z() -> None:
    torch.manual_seed(1)
    x = torch.randn(2, 4, 3)
    denoised = 0.3 * x
    sigma, sigma_next = 1.7, 1.2
    gamma = 0.7
    z = torch.randn_like(x)
    x_next, base_eps, d_k, linear, quadratic = reverse_sde_euler_maruyama_step(
        x, denoised, sigma, sigma_next, score_scale=gamma, z=z,
    )
    h = reverse_sde_sigma_increment(sigma, sigma_next)
    q = reverse_sde_step_variance(sigma, sigma_next)
    v0 = reverse_sde_velocity(x, denoised, sigma)
    mu_base = x + h * v0
    residual = x_next - mu_base
    a = (gamma - 1.0) * d_k
    direct = log_rn_increment(a, residual, q)
    via_stats = score_tempering_log_weight_from_stats(linear, quadratic, gamma)
    assert math.isclose(float(direct.sum()), via_stats, rel_tol=1e-6)
    dW = reverse_sde_brownian(x, q, z=z)[0]
    assert torch.allclose(residual, a + dW, atol=1e-6)
    assert torch.allclose(base_eps, math.sqrt(q) * z)


def test_karras_heun_path_unchanged_when_solver_is_heun() -> None:
    """sampling_solver='heun' stays Karras PF-ODE + churn (regression)."""
    device = torch.device("cpu")
    mock = MockDiffusion(device=device)
    atom_mask = torch.ones(1, 4, dtype=torch.float32, device=device)
    core = BoltzSamplerCore(
        mock, atom_mask, {}, multiplicity=1, sampling_solver="heun",
    )
    core.build_schedule(3)
    x0 = core.sample_initial_noise()
    torch.manual_seed(3)
    x_a, eps_a, *_ = core.single_forward_step_deterministic_identity(x0, 0)
    torch.manual_seed(3)
    x_b, eps_b, *_ = core.single_forward_step_deterministic_identity(x0, 0)
    assert torch.allclose(x_a, x_b)
    assert torch.allclose(eps_a, eps_b)
    sch = core.schedule[0]
    h_sde = sch.sigma_tm**2 - sch.sigma_t**2
    assert sch.noise_var != pytest.approx(h_sde, rel=1e-3)


class _RecordingShrink(ShrinkingMockDiffusion):
    def __init__(self) -> None:
        super().__init__()
        self.seen: list[tuple[torch.Tensor, float]] = []

    def preconditioned_network_forward(
        self, noised_atom_coords, sigma, network_condition_kwargs=None,
    ):
        self.seen.append((noised_atom_coords.detach().clone(), float(sigma)))
        return super().preconditioned_network_forward(
            noised_atom_coords, sigma, network_condition_kwargs,
        )


def _make_shrinking_core(solver: str, steps: int = 8) -> BoltzSamplerCore:
    mock = ShrinkingMockDiffusion(device=torch.device("cpu"))
    mock.gamma_0 = 0.0
    atom_mask = torch.ones(1, 5, dtype=torch.float32)
    core = BoltzSamplerCore(
        mock, atom_mask, {}, multiplicity=1, sampling_solver=solver,
    )
    core.build_schedule(steps)
    core._always_record_score_tempering_stats = True
    return core


def test_stochastic_heun_records_lq_and_sde_variance() -> None:
    core = _make_shrinking_core("stochastic_heun", steps=4)
    x0 = torch.randn(1, 5, 3)
    x_next, eps, _r, _t, meta, *_ = core.single_forward_step_deterministic_identity(
        x0, 1, score_scale=0.6, schedule_power=0.0,
    )
    assert torch.isfinite(x_next).all()
    sch = core.schedule[1]
    h = sch.sigma_tm**2 - sch.sigma_t**2
    assert meta["noise_var"] == pytest.approx(h)
    assert "score_linear" in meta
    assert "score_quadratic" in meta
    assert meta["score_quadratic"] > 0.0
    assert eps.shape == x0.shape


def test_core_heun_second_denoise_sees_noisy_predictor() -> None:
    mock = _RecordingShrink()
    mock.gamma_0 = 0.0
    atom_mask = torch.ones(1, 5, dtype=torch.float32)
    core = BoltzSamplerCore(
        mock, atom_mask, {}, multiplicity=1, sampling_solver="stochastic_heun",
    )
    core.build_schedule(4)
    x0 = torch.randn(1, 5, 3)
    torch.manual_seed(11)
    core.single_forward_step_deterministic_identity(
        x0, 1, score_scale=1.0, schedule_power=0.0,
    )
    assert len(mock.seen) == 2
    x_first, sig0 = mock.seen[0]
    x_second, sig1 = mock.seen[1]
    sch = core.schedule[1]
    assert sig0 == pytest.approx(float(sch.sigma_tm))
    assert sig1 == pytest.approx(float(sch.sigma_t))
    v0 = reverse_sde_velocity(x_first, 0.5 * x_first, sig0)
    h = reverse_sde_sigma_increment(sig0, sig1)
    x_det = x_first + h * v0
    assert not torch.allclose(x_second, x_det, atol=1e-4)
    assert (x_second - x_det).norm() > 1e-4


def test_stochastic_heun_terminal_spread_tracks_euler_sde_not_karras() -> None:
    """γ < 1 must move terminals like reverse-SDE Euler, not Karras churn-shift."""
    n_paths = 24
    gamma = 0.5
    steps = 6

    def _terminal_rms(solver: str, score_scale: float) -> float:
        core = _make_shrinking_core(solver, steps=steps)
        norms: list[float] = []
        for i in range(n_paths):
            torch.manual_seed(100 + i)
            x = 2.0 * torch.randn(1, 5, 3)
            for s in range(steps):
                x, *_ = core.single_forward_step_deterministic_identity(
                    x, s, score_scale=score_scale, schedule_power=0.0,
                )
            norms.append(float(x.norm().item()))
        return float(sum(norms) / len(norms))

    sheun_hot = _terminal_rms("stochastic_heun", gamma)
    sheun_cold = _terminal_rms("stochastic_heun", 1.0)
    euler_hot = _terminal_rms("euler_sde", gamma)
    euler_cold = _terminal_rms("euler_sde", 1.0)
    karras_hot = _terminal_rms("heun", gamma)
    karras_cold = _terminal_rms("heun", 1.0)

    sheun_delta = abs(sheun_hot - sheun_cold)
    euler_delta = abs(euler_hot - euler_cold)
    karras_delta = abs(karras_hot - karras_cold)
    assert sheun_delta > 0.05
    assert euler_delta > 0.05
    # Coarse-step Heun and Euler are different discretizations of the same SDE;
    # both must move under γ, and Karras churn-shift must not.
    assert karras_delta < 0.5 * min(sheun_delta, euler_delta)
