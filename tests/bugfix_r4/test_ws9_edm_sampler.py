"""Round 4 WS9: edm_sampler velocity helpers."""

from __future__ import annotations

import pytest
import torch

from tps_cofolding.backends.boltz.edm_sampler import boltz_denoised_velocity


def test_boltz_denoised_velocity_supports_per_batch_sigma_tensor() -> None:
    """Bug: batched sigma tensors crashed with reshape-to-scalar error."""
    x = torch.tensor([[[4.0, 0.0, 0.0]], [[8.0, 0.0, 0.0]]], dtype=torch.float32)
    d = torch.tensor([[[1.0, 0.0, 0.0]], [[0.0, 0.0, 0.0]]], dtype=torch.float32)
    sigma = torch.tensor([1.0, 4.0], dtype=torch.float32)
    v = boltz_denoised_velocity(x, d, sigma)
    expected = (x - d) / sigma.view(2, 1, 1)
    torch.testing.assert_close(v, expected)


def test_boltz_denoised_velocity_clamps_zero_sigma_per_batch() -> None:
    sigma = torch.tensor([0.0, 2.0], dtype=torch.float32)
    x = torch.ones(2, 1, 3)
    d = torch.zeros(2, 1, 3)
    v = boltz_denoised_velocity(x, d, sigma)
    assert torch.isfinite(v).all()
    torch.testing.assert_close(v[1], x[1] / 2.0)
