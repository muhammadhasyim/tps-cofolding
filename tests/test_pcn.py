"""Unit tests for pCN (global-rho) correlated-noise proposals."""

from __future__ import annotations

import math
import random

import pytest
import torch

from tps_cofolding.evaluation.tps.pcn import (
    is_pcn_move,
    pcn_config_from_dict,
    pcn_refresh_initial,
    pcn_refresh_step,
    pcn_refresh_suffix,
    reject_legacy_tube_keys,
)


def test_pcn_refresh_step_rho_one_is_identity() -> None:
    dW = torch.randn(2, 5, 3)
    out = pcn_refresh_step(dW, rho=1.0, q=0.05)
    assert torch.allclose(out, dW)


def test_pcn_refresh_step_rho_zero_matches_full_redraw_variance() -> None:
    rng = random.Random(0)
    q = 0.12
    samples = []
    for _ in range(800):
        dW_old = torch.zeros(1, 4, 3)
        out = pcn_refresh_step(dW_old, rho=0.0, q=q, rng=rng)
        samples.append(out.reshape(-1))
    stacked = torch.stack(samples, dim=0)
    var = float(stacked.var(unbiased=True).item())
    assert var == pytest.approx(q, rel=0.15)


@pytest.mark.parametrize("noise_scale", [0.6, 1.0, 1.4])
def test_ar1_variance_invariant_across_noise_scale(noise_scale: float) -> None:
    """Refresh must ignore rung c: stored law stays N(0, q)."""
    rng = random.Random(1 + int(10 * noise_scale))
    q = 0.25
    rho = 0.7
    samples = []
    dW = math.sqrt(q) * torch.randn(1, 8, 3)
    for _ in range(600):
        dW = pcn_refresh_step(dW, rho=rho, q=q, rng=rng)
        samples.append(dW.reshape(-1))
    stacked = torch.stack(samples, dim=0)
    var = float(stacked.var(unbiased=True).item())
    assert var == pytest.approx(q, rel=0.20)
    del noise_scale


def test_pcn_refresh_step_q_zero_returns_zeros() -> None:
    dW = torch.randn(1, 3, 3)
    out = pcn_refresh_step(dW, rho=0.5, q=0.0)
    assert torch.allclose(out, torch.zeros_like(dW))


def test_pcn_refresh_suffix_length() -> None:
    L = 8
    step_eps = torch.randn(L, 1, 4, 3)
    step_noise_var = torch.linspace(0.2, 0.01, L)
    overrides = pcn_refresh_suffix(
        step_eps,
        step_noise_var,
        0.9,
        shoot_index=2,
        rng=random.Random(1),
    )
    assert len(overrides) == L - 2


def test_pcn_config_from_dict_parses_rho() -> None:
    cfg = pcn_config_from_dict({"rho": 0.85})
    assert cfg is not None
    assert cfg.rho == pytest.approx(0.85)


def test_pcn_config_from_dict_rejects_legacy_keys() -> None:
    with pytest.raises(ValueError, match="legacy"):
        pcn_config_from_dict({"alpha": 0.8})
    with pytest.raises(ValueError, match="legacy"):
        pcn_config_from_dict({"schedule": "sigma_aware", "rho": 0.8})


def test_reject_legacy_tube_study_keys() -> None:
    with pytest.raises(ValueError, match="pcn_prob"):
        reject_legacy_tube_keys({"tube_prob": 0.2})
    with pytest.raises(ValueError, match="study.pcn"):
        reject_legacy_tube_keys({"tube": {"rho": 0.8}})


def test_is_pcn_move_accepts_journal_legacy() -> None:
    assert is_pcn_move("pcn")
    assert is_pcn_move("tube")
    assert not is_pcn_move("shoot")


def test_pcn_refresh_initial_rho_one_is_identity() -> None:
    x0 = torch.randn(1, 4, 3)
    out = pcn_refresh_initial(x0, rho=1.0, sigma_init=2.0)
    assert torch.allclose(out, x0)


def test_partial_refresh_coefficient() -> None:
    rho = 0.8
    dW = torch.tensor([1.0])
    rng = random.Random(42)
    out = pcn_refresh_step(dW, rho=rho, q=1.0, rng=rng)
    coeff = math.sqrt(1.0 - rho * rho)
    rng2 = random.Random(42)
    fresh = torch.empty(1)
    seed = int(rng2.getrandbits(63))
    gen = torch.Generator()
    gen.manual_seed(seed)
    fresh.normal_(generator=gen)
    expected = rho * dW + coeff * fresh
    assert torch.allclose(out, expected)
