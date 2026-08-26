"""Unit tests for Brownian-tube (correlated-noise) proposals."""

from __future__ import annotations

import math
import random

import pytest
import torch

from tps_cofolding.evaluation.tps.brownian_tube import (
    AlphaScheduleKind,
    TubeConfig,
    alpha_schedule_for_suffix,
    perturb_step_eps,
    perturb_suffix_step_eps,
    tube_config_from_dict,
)


def test_alpha_schedule_constant() -> None:
    cfg = TubeConfig(schedule=AlphaScheduleKind.CONSTANT, alpha=0.75)
    sigmas = torch.linspace(1.0, 0.03, 33)
    alphas = alpha_schedule_for_suffix(cfg, shoot_index=3, sigmas=sigmas, n_steps=32)
    assert len(alphas) == 29
    assert all(abs(a - 0.75) < 1e-12 for a in alphas)


def test_alpha_schedule_shooting_distance() -> None:
    cfg = TubeConfig(schedule=AlphaScheduleKind.SHOOTING_DISTANCE, K=0.4)
    sigmas = torch.linspace(1.0, 0.03, 33)
    alphas = alpha_schedule_for_suffix(cfg, shoot_index=5, sigmas=sigmas, n_steps=32)
    assert alphas[0] == pytest.approx(0.0)
    assert alphas[1] == pytest.approx(0.4)
    assert alphas[3] == pytest.approx(1.0)


def test_alpha_schedule_sigma_aware_endpoints() -> None:
    cfg = TubeConfig(
        schedule=AlphaScheduleKind.SIGMA_AWARE,
        alpha=0.8,
        sigma_max=1.0,
        sigma_min=0.032,
        schedule_power=2.0,
    )
    sigmas = torch.linspace(1.0, 0.03, 33)
    alphas = alpha_schedule_for_suffix(cfg, shoot_index=0, sigmas=sigmas, n_steps=32)
    assert alphas[0] == pytest.approx(1.0, abs=1e-6)
    assert alphas[-1] < alphas[0]
    assert alphas[-1] >= cfg.alpha - 1e-6


def test_perturb_step_eps_alpha_one_is_identity() -> None:
    dW = torch.randn(2, 5, 3)
    out = perturb_step_eps(dW, alpha=1.0, q=0.05, noise_scale=1.0)
    assert torch.allclose(out, dW)


def test_perturb_step_eps_alpha_zero_preserves_variance() -> None:
    rng = random.Random(0)
    q = 0.12
    c = 0.9
    samples = []
    for _ in range(500):
        dW_old = torch.zeros(1, 4, 3)
        out = perturb_step_eps(dW_old, alpha=0.0, q=q, noise_scale=c, rng=rng)
        samples.append(out.reshape(-1))
    stacked = torch.stack(samples, dim=0)
    var = float(stacked.var(unbiased=True).item())
    expected = (c * c) * q
    assert var == pytest.approx(expected, rel=0.15)


def test_perturb_step_eps_q_zero_returns_zeros() -> None:
    dW = torch.randn(1, 3, 3)
    out = perturb_step_eps(dW, alpha=0.5, q=0.0, noise_scale=1.0)
    assert torch.allclose(out, torch.zeros_like(dW))


def test_perturb_suffix_step_eps_length() -> None:
    L = 8
    step_eps = torch.randn(L, 1, 4, 3)
    step_noise_var = torch.linspace(0.2, 0.01, L)
    cfg = TubeConfig(alpha=0.9)
    sigmas = torch.linspace(1.0, 0.03, L + 1)
    alphas = alpha_schedule_for_suffix(cfg, shoot_index=2, sigmas=sigmas, n_steps=L)
    overrides = perturb_suffix_step_eps(
        step_eps,
        step_noise_var,
        alphas,
        shoot_index=2,
        noise_scale=1.0,
        rng=random.Random(1),
    )
    assert len(overrides) == L - 2


def test_tube_config_from_dict_parses_schedule() -> None:
    cfg = tube_config_from_dict(
        {"schedule": "sigma_aware", "alpha": 0.85, "K": 0.3},
    )
    assert cfg is not None
    assert cfg.schedule is AlphaScheduleKind.SIGMA_AWARE
    assert cfg.alpha == pytest.approx(0.85)


def test_tube_config_from_dict_rejects_unknown_schedule() -> None:
    with pytest.raises(ValueError, match="tube.schedule"):
        tube_config_from_dict({"schedule": "invalid"})


def test_partial_refresh_coefficient() -> None:
    alpha = 0.8
    dW = torch.tensor([1.0])
    rng = random.Random(42)
    out = perturb_step_eps(dW, alpha=alpha, q=1.0, noise_scale=1.0, rng=rng)
    coeff = math.sqrt(1.0 - alpha * alpha)
    # With fixed rng, reconstruct expected value for the single element.
    rng2 = random.Random(42)
    fresh = torch.empty(1)
    seed = int(rng2.getrandbits(63))
    gen = torch.Generator()
    gen.manual_seed(seed)
    fresh.normal_(generator=gen)
    expected = alpha * dW + coeff * fresh
    assert torch.allclose(out, expected)
