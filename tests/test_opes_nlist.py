"""Tests for NLIST kernel neighbor list in TorchOPESBias."""

from __future__ import annotations

import pytest
import torch

from tps_cofolding.physics.bias.factory import build_bias
from tps_cofolding.physics.bias.opes_gpu import TorchOPESBias


def _planted_bias(*, nlist: bool, nlist_param: tuple[float, float] = (3.0, 0.5)) -> TorchOPESBias:
    bias = TorchOPESBias(
        ndim=1,
        kbt=2.4943398,
        barrier=5.0,
        biasfactor=8.0,
        pace=1,
        fixed_sigma=0.08,
        explore=True,
        nlist=nlist,
        nlist_param=nlist_param,
    )
    for center in (0.1, 0.5, 1.2, 2.0):
        bias._add_kernel(
            torch.tensor([center], dtype=torch.float64),
            torch.tensor([0.08], dtype=torch.float64),
            1.0,
        )
    return bias


def test_nlist_matches_full_sum_with_large_reach() -> None:
    full = _planted_bias(nlist=False)
    listed = _planted_bias(nlist=True, nlist_param=(1.0e6, 0.5))
    grid = torch.linspace(0.0, 2.5, 50, dtype=torch.float64)
    for cv in grid:
        v_full = float(full.evaluate(cv.unsqueeze(0)).item())
        v_list = float(listed.evaluate(cv.unsqueeze(0)).item())
        assert v_full == pytest.approx(v_list, rel=1e-9, abs=1e-12)


def test_nlist_rebuilds_on_cv_drift() -> None:
    bias = _planted_bias(nlist=True, nlist_param=(3.0, 0.01))
    cv0 = torch.tensor([0.1], dtype=torch.float64)
    bias.evaluate(cv0)
    first_index = bias._nlist_index.clone() if bias._nlist_index is not None else None
    cv_far = torch.tensor([2.0], dtype=torch.float64)
    bias.evaluate(cv_far)
    assert bias.nlsteps == 0
    if first_index is not None and bias._nlist_index is not None:
        assert not torch.equal(first_index, bias._nlist_index)


def test_nlist_distance_enables_nlist_back_compat() -> None:
    bias = TorchOPESBias(
        ndim=1,
        kbt=2.4943398,
        barrier=5.0,
        biasfactor=8.0,
        fixed_sigma=0.1,
        explore=True,
        nlist_distance=3.0,
    )
    assert bias.nlist is True


def test_factory_wires_nlist_parameters() -> None:
    bias = build_bias(
        ["cv0"],
        engine="torch",
        method="opes_explore",
        kbt=2.4943398,
        pace=10,
        params={
            "sigma": 0.1,
            "barrier": 40.0,
            "biasfactor": 8.0,
            "nlist": True,
            "nlist_parameters": [4.0, 0.4],
            "nlist_pace_reset": True,
        },
        device="cpu",
    )
    assert isinstance(bias, TorchOPESBias)
    assert bias.nlist is True
    assert bias.nlist_param == (4.0, 0.4)
    assert bias.nlist_pace_reset is True


def test_nlist_state_roundtrip() -> None:
    bias = _planted_bias(nlist=True)
    bias.evaluate(torch.tensor([0.2], dtype=torch.float64))
    state = bias.state_dict()
    assert state["nlist"] is True
    assert state["nlist_param"] == [3.0, 0.5]
    restored = TorchOPESBias.from_state_dict(state)
    assert restored.nlist is True
    assert restored.nlist_param == (3.0, 0.5)
