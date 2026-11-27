"""CUDA-marked RNG snapshot tests."""

from __future__ import annotations

import random

import pytest
import torch

from tps_cofolding.io.checkpoint.rng_state import capture_rng, restore_rng

pytestmark = pytest.mark.cuda


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_rng_roundtrip() -> None:
    torch.cuda.manual_seed_all(123)
    driver = random.Random(456)
    before = [float(torch.randn(1, device="cuda").item()) for _ in range(3)]

    snap = capture_rng(driver)
    during = [float(torch.randn(1, device="cuda").item()) for _ in range(3)]

    restore_rng(snap, driver)
    after = [float(torch.randn(1, device="cuda").item()) for _ in range(3)]

    assert during == after
    assert before != after


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_device_count_mismatch_raises() -> None:
    snap = capture_rng(random.Random(0))
    snap.torch_cuda_states = snap.torch_cuda_states + [snap.torch_cuda_states[0].clone()]
    with pytest.raises(ValueError, match="CUDA device count mismatch"):
        restore_rng(snap, random.Random(0))
