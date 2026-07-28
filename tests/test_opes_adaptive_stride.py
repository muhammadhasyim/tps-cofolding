"""Tests for ADAPTIVE_SIGMA_STRIDE exposure in TorchOPESBias."""

from __future__ import annotations

import pytest
import torch

from tps_cofolding.physics.bias.factory import build_bias
from tps_cofolding.physics.bias.opes_gpu import TorchOPESBias


def test_default_adaptive_sigma_stride_is_ten_times_pace() -> None:
    bias = TorchOPESBias(
        ndim=1,
        kbt=2.4943398,
        barrier=5.0,
        biasfactor=8.0,
        pace=50,
        adaptive_sigma=True,
    )
    assert bias.adaptive_sigma_stride == 500


def test_adaptive_sigma_stride_override() -> None:
    bias = TorchOPESBias(
        ndim=1,
        kbt=2.4943398,
        barrier=5.0,
        biasfactor=8.0,
        pace=50,
        adaptive_sigma=True,
        adaptive_sigma_stride=200,
    )
    assert bias.adaptive_sigma_stride == 200


def test_adaptive_sigma_stride_must_be_at_least_pace() -> None:
    with pytest.raises(ValueError, match="adaptive_sigma_stride"):
        TorchOPESBias(
            ndim=1,
            kbt=2.4943398,
            barrier=5.0,
            biasfactor=8.0,
            pace=50,
            adaptive_sigma=True,
            adaptive_sigma_stride=25,
        )


def test_warmup_blocks_deposit_until_stride_reached() -> None:
    bias = TorchOPESBias(
        ndim=1,
        kbt=2.4943398,
        barrier=5.0,
        biasfactor=8.0,
        pace=1,
        adaptive_sigma=True,
        adaptive_sigma_stride=5,
    )
    cv = torch.tensor([0.1], dtype=torch.float64)
    for step in range(1, 6):
        bias.update(cv, step)
        assert bias._adaptive_warmup_blocks_deposit()
        assert bias.n_kernels == 0
    bias.update(cv, 6)
    assert not bias._adaptive_warmup_blocks_deposit()
    assert bias.n_kernels == 1


def test_adaptive_sigma_stride_roundtrips_in_state_dict() -> None:
    bias = TorchOPESBias(
        ndim=2,
        kbt=2.4943398,
        barrier=5.0,
        biasfactor=8.0,
        pace=10,
        adaptive_sigma=True,
        adaptive_sigma_stride=150,
    )
    bias.update(torch.tensor([0.1, 0.2], dtype=torch.float64), 2)
    state = bias.state_dict()
    assert state["adaptive_sigma_stride"] == 150
    restored = TorchOPESBias.from_state_dict(state)
    assert restored.adaptive_sigma_stride == 150


def test_factory_wires_adaptive_sigma_stride_alias() -> None:
    bias = build_bias(
        ["cv0"],
        engine="torch",
        method="opes_explore",
        kbt=2.4943398,
        pace=20,
        params={
            "sigma": "ADAPTIVE",
            "barrier": 40.0,
            "biasfactor": 8.0,
            "ADAPTIVE_SIGMA_STRIDE": 300,
        },
        device="cpu",
    )
    assert isinstance(bias, TorchOPESBias)
    assert bias.adaptive_sigma_stride == 300


def test_factory_rejects_stride_with_fixed_sigma() -> None:
    with pytest.raises(ValueError, match="ADAPTIVE_SIGMA_STRIDE"):
        build_bias(
            ["cv0"],
            engine="torch",
            method="opes_explore",
            kbt=2.4943398,
            pace=20,
            params={
                "sigma": 0.1,
                "barrier": 40.0,
                "biasfactor": 8.0,
                "adaptive_sigma_stride": 300,
            },
            device="cpu",
        )
