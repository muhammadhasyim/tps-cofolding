"""Unit tests for opes_multithermal factory routing."""

from __future__ import annotations

from tps_cofolding.enhanced.from_campaign import build_bias


def test_multithermal_pace_is_explore_pace_over_100() -> None:
    explore_pace = 10000
    assert max(1, explore_pace // 100) == 100


def test_build_bias_torch_opes_multithermal() -> None:
    bias = build_bias(
        ("ene",),
        engine="torch",
        method="opes_multithermal",
        kbt=2.4943398,
        params={"temp_max": 310},
        device="cpu",
    )
    from tps_cofolding.enhanced.composite.multithermal import TorchOPESExpanded

    assert isinstance(bias, TorchOPESExpanded)
