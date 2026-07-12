"""Tests for torch-native OPES_EXPANDED / ECV_MULTITHERMAL."""

from __future__ import annotations

import math

import pytest
import torch

from tps_cofolding.physics.bias.factory import build_bias
from tps_cofolding.physics.bias.opes_expanded_gpu import (
    TorchOPESExpanded,
    estimate_num_steps,
)


def _initialize_bias(
    bias: TorchOPESExpanded,
    energies: list[float],
    *,
    pace: int | None = None,
) -> None:
    pace = int(pace if pace is not None else bias.pace)
    bias.observation_steps = len(energies)
    step = 0
    if bias.observation_steps != 1:
        step += pace
        bias.update(0.0, step)
    for u in energies:
        step += pace
        bias.update(u, step)


def test_torch_opes_expanded_zero_bias_before_init() -> None:
    bias = TorchOPESExpanded(kbt=2.4943398, temp_max=600.0, pace=1, device="cpu")
    u = torch.tensor(-100.0, dtype=torch.float64)
    assert bias.evaluate(u) == 0.0
    assert float(bias.compute_acceptance_factor(u, u).item()) == pytest.approx(1.0)


def test_torch_opes_expanded_bias_is_finite_after_init() -> None:
    bias = TorchOPESExpanded(
        kbt=2.4943398,
        temp_max=600.0,
        pace=1,
        observation_steps=3,
        temp_steps=5,
        device="cpu",
    )
    _initialize_bias(bias, [-120.0, -118.0, -119.0])
    assert bias.initialized
    u = torch.tensor(-100.0, dtype=torch.float64)
    v = bias.evaluate(u)
    assert v == pytest.approx(float(v))
    assert abs(v) < 1e6


def test_torch_opes_expanded_acceptance_deterministic() -> None:
    bias = TorchOPESExpanded(
        kbt=2.0,
        temp_max=400.0,
        pace=5,
        observation_steps=2,
        temp_steps=4,
        device="cpu",
    )
    _initialize_bias(bias, [-55.0, -52.0], pace=5)
    e_old = torch.tensor(-50.0, dtype=torch.float64)
    e_new = torch.tensor(-48.0, dtype=torch.float64)
    f1 = bias.compute_acceptance_factor(e_old, e_new)
    f2 = bias.compute_acceptance_factor(e_old, e_new)
    assert float(f1.item()) == pytest.approx(float(f2.item()))


def test_torch_opes_expanded_temp_max_below_t0_raises() -> None:
    kbt = 2.4943398
    t0 = kbt / 0.00831446261815324
    with pytest.raises(ValueError, match="temp_max"):
        TorchOPESExpanded(kbt=kbt, temp_max=t0 - 10.0, device="cpu")


def test_torch_opes_expanded_first_update_skipped_when_obs_gt_one() -> None:
    bias = TorchOPESExpanded(
        kbt=2.0,
        temp_max=400.0,
        pace=1,
        observation_steps=3,
        temp_steps=3,
        device="cpu",
    )
    bias.update(-50.0, 1)
    assert not bias.initialized
    assert bias._obs_counter == 0


def test_torch_opes_expanded_temp_set_all() -> None:
    temps = [300.0, 400.0, 500.0, 600.0]
    bias = TorchOPESExpanded(
        kbt=2.4943398,
        temp_max=600.0,
        temp_set_all=temps,
        observation_steps=1,
        device="cpu",
    )
    assert bias.n_lambdas == len(temps)
    _initialize_bias(bias, [-100.0])
    assert bias.initialized


def test_torch_opes_expanded_linear_beta_spacing() -> None:
    bias = TorchOPESExpanded(
        kbt=2.4943398,
        temp_max=600.0,
        temp_steps=5,
        geom_spacing=False,
        device="cpu",
    )
    der = bias.der_ecv.detach().cpu().tolist()
    assert len(der) == 5
    spacing = [der[i + 1] - der[i] for i in range(len(der) - 1)]
    assert spacing[0] == pytest.approx(spacing[1], rel=1e-9)


def test_estimate_num_steps_returns_at_least_two() -> None:
    obs = [-100.0 + 0.5 * math.sin(i) for i in range(20)]
    steps = estimate_num_steps(-0.05, 0.15, obs)
    assert steps >= 2


def test_factory_builds_torch_multithermal() -> None:
    bias = build_bias(
        ("ene",),
        engine="torch",
        method="opes_multithermal",
        kbt=2.4943398,
        pace=100,
        params={"temp_max": 350.0, "temp_steps": 4},
        device="cpu",
    )
    assert isinstance(bias, TorchOPESExpanded)
    assert bias.n_lambdas == 4
    assert bias.temp_steps == 0 or bias.n_lambdas >= 2


def test_factory_passes_observation_and_spacing_params() -> None:
    bias = build_bias(
        ("ene",),
        engine="torch",
        method="opes_multithermal",
        kbt=2.4943398,
        params={
            "temp_max": 350.0,
            "observation_steps": 50,
            "no_geom_spacing": True,
            "temp_min": 300.0,
        },
        device="cpu",
    )
    assert isinstance(bias, TorchOPESExpanded)
    assert bias.observation_steps == 50
    assert bias.geom_spacing is False
    assert bias.temp_min_resolved == pytest.approx(300.0)
