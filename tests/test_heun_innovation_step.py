"""Stochastic Heun with the rung tilt inside the Gaussian innovation.

Every rung draws ``eps ~ N(s d + u, c^2 q I)`` and pushes the *same* ``eps``
through predictor and corrector, so the Heun map is rung independent and the
path weight is a ratio of Gaussians in ``eps`` with no Jacobian.
"""

from __future__ import annotations

import math

import pytest
import torch

from tps_cofolding.backends.boltz.stochastic_heun import (
    reverse_sde_heun_innovation_step,
    reverse_sde_heun_step,
    reverse_sde_velocity,
)
from tps_cofolding.physics.tilt import joint_tempering_log_weight_from_stats

GAIN = 0.3
SIGMA, SIGMA_NEXT = 1.7, 1.2
H = SIGMA_NEXT - SIGMA
Q = SIGMA**2 - SIGMA_NEXT**2


def _recording_denoiser() -> tuple[list[torch.Tensor], object]:
    seen: list[torch.Tensor] = []

    def denoise(state: torch.Tensor, sigma: float) -> torch.Tensor:
        del sigma
        seen.append(state.detach().clone())
        return GAIN * state

    return seen, denoise


def _state(seed: int, batch: int = 2) -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(seed)
    x = torch.randn(batch, 5, 3, dtype=torch.float64)
    return x, torch.randn_like(x)


def test_predictor_and_corrector_share_the_tilted_innovation() -> None:
    x, z = _state(1)
    gamma = 0.7
    seen, denoise = _recording_denoiser()
    step = reverse_sde_heun_innovation_step(
        x, GAIN * x, SIGMA, SIGMA_NEXT, denoise=denoise, score_scale=gamma, z=z,
    )
    v0 = reverse_sde_velocity(x, GAIN * x, SIGMA)
    eps = (gamma - 1.0) * H * v0 + math.sqrt(Q) * z
    x_pred = x + H * v0 + eps
    assert len(seen) == 1
    assert torch.allclose(seen[0], x_pred, atol=1e-12)
    v1 = reverse_sde_velocity(x_pred, GAIN * x_pred, SIGMA_NEXT)
    assert torch.allclose(step.x_next, x + 0.5 * H * (v0 + v1) + eps, atol=1e-12)
    assert torch.allclose(step.d_k, H * v0, atol=1e-12)


def test_tilt_can_be_kept_out_of_the_predictor_for_legacy_paths() -> None:
    x, z = _state(2)
    gamma = 0.7
    seen, denoise = _recording_denoiser()
    step = reverse_sde_heun_innovation_step(
        x, GAIN * x, SIGMA, SIGMA_NEXT,
        denoise=denoise, score_scale=gamma, z=z, tilt_in_predictor=False,
    )
    legacy, *_ = reverse_sde_heun_step(
        x, GAIN * x, SIGMA, SIGMA_NEXT,
        denoise=lambda state, _s: GAIN * state, score_scale=gamma, z=z,
    )
    v0 = reverse_sde_velocity(x, GAIN * x, SIGMA)
    assert torch.allclose(seen[0], x + H * v0 + math.sqrt(Q) * z, atol=1e-12)
    assert torch.allclose(step.x_next, legacy, atol=1e-12)


def test_untempered_step_is_the_plain_trapezoid() -> None:
    x, z = _state(3)
    _seen, denoise = _recording_denoiser()
    step = reverse_sde_heun_innovation_step(
        x, GAIN * x, SIGMA, SIGMA_NEXT, denoise=denoise, z=z,
    )
    legacy, *_ = reverse_sde_heun_step(
        x, GAIN * x, SIGMA, SIGMA_NEXT,
        denoise=lambda state, _s: GAIN * state, z=z,
    )
    assert torch.equal(step.x_next, legacy)
    assert torch.all(step.linear == (math.sqrt(Q) * z * step.d_k).sum((-2, -1)) / Q)


def test_stored_draw_is_the_unscaled_base_draw() -> None:
    """Replay rescales by ``c``, so the stored draw must not carry it."""
    x, z = _state(4)
    _seen, denoise = _recording_denoiser()
    step = reverse_sde_heun_innovation_step(
        x, GAIN * x, SIGMA, SIGMA_NEXT,
        denoise=denoise, score_scale=0.8, noise_scale=1.3, z=z,
    )
    assert torch.allclose(step.base_eps, math.sqrt(Q) * z, atol=1e-12)


@pytest.mark.parametrize(("gamma", "c"), [(0.7, 1.0), (0.9, 1.3), (1.0, 1.2)])
def test_stats_reproduce_the_gaussian_innovation_ratio(gamma: float, c: float) -> None:
    x, z = _state(5, batch=1)
    _seen, denoise = _recording_denoiser()
    step = reverse_sde_heun_innovation_step(
        x, GAIN * x, SIGMA, SIGMA_NEXT,
        denoise=denoise, score_scale=gamma, noise_scale=c, z=z,
    )
    shift = c * c * gamma - 1.0
    eps = shift * step.d_k + c * math.sqrt(Q) * z
    dof = float(eps.numel())
    log_base = -0.5 * float((eps**2).sum()) / Q
    log_rung = (
        -0.5 * float(((eps - shift * step.d_k) ** 2).sum()) / (c * c * Q)
        - dof * math.log(c)
    )
    from_stats = joint_tempering_log_weight_from_stats(
        step.eps_quadratic,
        step.linear,
        step.quadratic,
        torch.full_like(step.linear, dof),
        score_scale=gamma,
        noise_scale=c,
    )
    assert from_stats == pytest.approx(log_base - log_rung, rel=1e-9, abs=1e-9)


def test_guide_mean_rides_the_innovation_but_not_the_stats() -> None:
    x, z = _state(6)
    gamma = 0.8
    torch.manual_seed(60)
    guide = 0.1 * torch.randn_like(x)
    seen, denoise = _recording_denoiser()
    guided = reverse_sde_heun_innovation_step(
        x, GAIN * x, SIGMA, SIGMA_NEXT,
        denoise=denoise, score_scale=gamma, z=z, guide_mean=guide,
    )
    _seen, denoise_plain = _recording_denoiser()
    plain = reverse_sde_heun_innovation_step(
        x, GAIN * x, SIGMA, SIGMA_NEXT, denoise=denoise_plain, score_scale=gamma, z=z,
    )
    v0 = reverse_sde_velocity(x, GAIN * x, SIGMA)
    eps = (gamma - 1.0) * H * v0 + guide + math.sqrt(Q) * z
    assert torch.allclose(seen[0], x + H * v0 + eps, atol=1e-12)
    assert torch.allclose(guided.linear, plain.linear, atol=1e-12)
    assert torch.allclose(guided.eps_quadratic, plain.eps_quadratic, atol=1e-12)
    assert not torch.allclose(guided.x_next, plain.x_next, atol=1e-6)


def test_per_row_rungs_match_single_row_steps() -> None:
    x, z = _state(7)
    gammas = torch.tensor([1.0, 0.85], dtype=torch.float64)
    _seen, denoise = _recording_denoiser()
    batched = reverse_sde_heun_innovation_step(
        x, GAIN * x, SIGMA, SIGMA_NEXT, denoise=denoise, score_scale=gammas, z=z,
    )
    for row, gamma in enumerate((1.0, 0.85)):
        _s, denoise_row = _recording_denoiser()
        single = reverse_sde_heun_innovation_step(
            x[row : row + 1], GAIN * x[row : row + 1], SIGMA, SIGMA_NEXT,
            denoise=denoise_row, score_scale=gamma, z=z[row : row + 1],
        )
        assert torch.allclose(batched.x_next[row : row + 1], single.x_next, atol=1e-12)
        assert torch.allclose(batched.linear[row : row + 1], single.linear, atol=1e-12)


def test_final_step_to_zero_noise_is_euler_without_a_second_call() -> None:
    x, z = _state(8)
    gamma = 0.8
    seen, denoise = _recording_denoiser()
    step = reverse_sde_heun_innovation_step(
        x, GAIN * x, 0.8, 0.0, denoise=denoise, score_scale=gamma, z=z,
    )
    v0 = reverse_sde_velocity(x, GAIN * x, 0.8)
    h = -0.8
    assert seen == []
    assert torch.allclose(
        step.x_next, x + h * v0 + (gamma - 1.0) * h * v0 + 0.8 * z, atol=1e-12,
    )


def test_masked_atoms_do_not_move_or_contribute() -> None:
    x, z = _state(9)
    mask = torch.ones(2, 5, dtype=torch.float64)
    mask[:, -1] = 0.0
    x = x * mask.unsqueeze(-1)
    _seen, denoise = _recording_denoiser()
    step = reverse_sde_heun_innovation_step(
        x, GAIN * x, SIGMA, SIGMA_NEXT,
        denoise=denoise, score_scale=0.8, z=z, mask=mask,
    )
    assert torch.all(step.x_next[:, -1] == 0.0)
    assert torch.all(step.d_k[:, -1] == 0.0)
