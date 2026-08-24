"""Tests for deterministic per-row Brownian noise."""

from __future__ import annotations

import os

import torch

from tps_cofolding.evaluation.tps.row_rng import (
    deterministic_row_rng_enabled,
    fill_standard_normal,
    row_rng_context,
)
from tps_cofolding.utils.random_seeds import derive_row_seed


def test_derive_row_seed_stable() -> None:
    a = derive_row_seed(42, 7, 3)
    b = derive_row_seed(42, 7, 3)
    c = derive_row_seed(42, 7, 4)
    assert a == b
    assert a != c


def test_fill_standard_normal_deterministic_per_row(monkeypatch) -> None:
    monkeypatch.setenv("TPS_DETERMINISTIC_ROW_RNG", "1")
    assert deterministic_row_rng_enabled()
    z = torch.empty(4, 3)
    with row_rng_context(99, mc_step=5, global_row_offset=10):
        fill_standard_normal(z)
    z2 = torch.empty(4, 3)
    with row_rng_context(99, mc_step=5, global_row_offset=10):
        fill_standard_normal(z2)
    torch.testing.assert_close(z, z2)
    z3 = torch.empty(4, 3)
    with row_rng_context(99, mc_step=6, global_row_offset=10):
        fill_standard_normal(z3)
    assert not torch.allclose(z, z3)


def test_fill_standard_normal_global_when_disabled(monkeypatch) -> None:
    monkeypatch.delenv("TPS_DETERMINISTIC_ROW_RNG", raising=False)
    torch.manual_seed(0)
    z = torch.empty(2, 2)
    fill_standard_normal(z)
    assert torch.isfinite(z).all()


def test_row_offset_shifts_stream(monkeypatch) -> None:
    monkeypatch.setenv("TPS_DETERMINISTIC_ROW_RNG", "1")
    a = torch.empty(1, 2)
    b = torch.empty(1, 2)
    with row_rng_context(1, 1, global_row_offset=0):
        fill_standard_normal(a)
    with row_rng_context(1, 1, global_row_offset=1):
        fill_standard_normal(b)
    assert not torch.allclose(a, b)
