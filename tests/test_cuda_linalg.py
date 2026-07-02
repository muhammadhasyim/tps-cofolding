"""Tests for CUDA-safe batched symmetric eigen-decomposition."""

from __future__ import annotations

import pytest
import torch

from tps_cofolding.utils.cuda_linalg import batched_symmetric_eigh, configure_cuda_linalg_backend


def _random_spd(batch: int, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    x = torch.randn(batch, 3, 3, device=device, dtype=dtype)
    return x @ x.transpose(-1, -2)


@pytest.mark.parametrize("batch", [1, 7, 32, 80])
@pytest.mark.parametrize("chunk_size", [1, 8, 32])
def test_batched_symmetric_eigh_matches_unchunked(batch: int, chunk_size: int) -> None:
    cov = _random_spd(batch, device=torch.device("cpu"), dtype=torch.float64)
    evals_ref, evecs_ref = torch.linalg.eigh(cov)
    evals, evecs = batched_symmetric_eigh(cov, chunk_size=chunk_size)
    assert evals.shape == evals_ref.shape
    assert evecs.shape == evecs_ref.shape
    assert torch.allclose(evals, evals_ref, rtol=1e-10, atol=1e-10)
    recon = evecs @ torch.diag_embed(evals) @ evecs.transpose(-1, -2)
    recon_ref = evecs_ref @ torch.diag_embed(evals_ref) @ evecs_ref.transpose(-1, -2)
    assert torch.allclose(recon, recon_ref, rtol=1e-9, atol=1e-9)


def test_batched_symmetric_eigh_leading_batch_dims() -> None:
    cov = _random_spd(12, device=torch.device("cpu"), dtype=torch.float64).view(3, 4, 3, 3)
    evals, evecs = batched_symmetric_eigh(cov, chunk_size=5)
    assert evals.shape == (3, 4, 3)
    assert evecs.shape == (3, 4, 3, 3)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_batched_symmetric_eigh_large_batch_on_cuda() -> None:
    """Regression for cusolver batched syev failures at B>=64."""
    cov = _random_spd(80, device=torch.device("cuda"), dtype=torch.float32)
    evals, evecs = batched_symmetric_eigh(cov, chunk_size=32)
    assert evals.is_cuda and evecs.is_cuda
    assert evals.shape[0] == 80


def test_configure_cuda_linalg_backend_noop_without_cuda() -> None:
    if torch.cuda.is_available():
        pytest.skip("CUDA present; use test_configure_cuda_linalg_backend_with_cuda")
    assert configure_cuda_linalg_backend("magma") is False


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_configure_cuda_linalg_backend_with_cuda() -> None:
    assert configure_cuda_linalg_backend("magma") is True
