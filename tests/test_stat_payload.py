"""Singleton-batch statistics stay on device until _stack_meta_stat stacks them."""

from __future__ import annotations

import torch

from tps_cofolding.backends.boltz.gpu_core import _stat_payload


def test_singleton_batch_stays_on_device() -> None:
    x = torch.tensor([2.5], device="cpu")
    out = _stat_payload(x)
    assert isinstance(out, torch.Tensor)
    assert out.shape == (1,)
    assert out.device.type == "cpu"


def test_multi_batch_returns_flat_tensor() -> None:
    x = torch.tensor([1.0, 2.0, 3.0])
    out = _stat_payload(x)
    assert isinstance(out, torch.Tensor)
    assert out.shape == (3,)


def test_scalar_float_passthrough() -> None:
    assert _stat_payload(1.25) == 1.25


def test_stack_meta_stat_accepts_singleton_tensor() -> None:
    from tps_cofolding.backends.base import _stack_meta_stat

    traj = torch.randn(2, 1, 4, 3)
    meta = [{"score_linear": _stat_payload(torch.tensor([0.5]))} for _ in range(2)]
    stacked = _stack_meta_stat(meta, "score_linear", traj)
    assert stacked.shape == (2,)
    torch.testing.assert_close(stacked, torch.tensor([0.5, 0.5], dtype=torch.float64))
