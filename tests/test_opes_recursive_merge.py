"""Tests for RECURSIVE_MERGE_OFF in TorchOPESBias."""

from __future__ import annotations

import torch

from tps_cofolding.physics.bias.factory import build_bias
from tps_cofolding.physics.bias.opes_gpu import TorchOPESBias


def _bias_with_recursive_merge(recursive_merge: bool) -> TorchOPESBias:
    return TorchOPESBias(
        ndim=1,
        kbt=2.4943398,
        barrier=5.0,
        biasfactor=8.0,
        pace=1,
        fixed_sigma=0.05,
        explore=True,
        recursive_merge=recursive_merge,
        compression_threshold=2.0,
    )


def test_recursive_merge_collapses_three_kernel_cluster() -> None:
    bias = _bias_with_recursive_merge(True)
    for center in (0.0, 0.11, 0.05):
        bias._add_kernel(
            torch.tensor([center], dtype=torch.float64),
            torch.tensor([0.05], dtype=torch.float64),
            1.0,
        )
    assert bias.n_kernels == 1


def test_recursive_merge_off_leaves_multiple_kernels() -> None:
    bias = _bias_with_recursive_merge(False)
    for center in (0.0, 0.11, 0.05):
        bias._add_kernel(
            torch.tensor([center], dtype=torch.float64),
            torch.tensor([0.05], dtype=torch.float64),
            1.0,
        )
    assert bias.n_kernels == 2


def test_recursive_merge_roundtrips_in_state_dict() -> None:
    bias = _bias_with_recursive_merge(False)
    state = bias.state_dict()
    assert state["recursive_merge"] is False
    restored = TorchOPESBias.from_state_dict(state)
    assert restored.recursive_merge is False


def test_factory_wires_recursive_merge_off() -> None:
    bias = build_bias(
        ["cv0"],
        engine="torch",
        method="opes_explore",
        kbt=2.4943398,
        pace=1,
        params={
            "sigma": 0.1,
            "barrier": 40.0,
            "biasfactor": 8.0,
            "recursive_merge_off": True,
        },
        device="cpu",
    )
    assert isinstance(bias, TorchOPESBias)
    assert bias.recursive_merge is False
