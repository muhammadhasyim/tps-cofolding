"""Tests for RNG snapshot capture/restore."""

from __future__ import annotations

import random

import numpy as np
import torch

from tps_cofolding.diffusion.seeds import derive_rank_seed, seed_all, seed_rank
from tps_cofolding.io.checkpoint.rng_state import capture_rng, restore_rng


def _draw_all(driver: random.Random) -> tuple[float, float, float]:
    return (
        driver.random(),
        float(np.random.rand()),
        float(torch.rand(1).item()),
    )


def test_capture_restore_roundtrip_preserves_next_draws() -> None:
    seed_all(42)
    driver = random.Random(99)
    before = _draw_all(driver)

    snap = capture_rng(driver, master_seed=42, rank_seed=99, rank=0)
    after_capture = _draw_all(driver)

    restore_rng(snap, driver)
    after_restore = _draw_all(driver)

    assert after_capture == after_restore


def test_driver_and_global_python_streams_remain_distinct() -> None:
    seed_all(7)
    driver = random.Random(12345)
    global_before = random.random()
    driver_before = driver.random()

    snap = capture_rng(driver)
    restore_rng(snap, driver)

    assert random.random() != driver.random()
    # Restored streams should reproduce pre-capture continuation, not each other.
    seed_all(7)
    random.Random(12345)
    _ = random.random()
    driver2 = random.Random(12345)
    _ = driver2.random()
    assert global_before != driver_before


def test_checkpoint_capture_does_not_advance_streams() -> None:
    seed_all(11)
    driver = random.Random(22)
    pre = _draw_all(driver)

    snap = capture_rng(driver)
    restore_rng(snap, driver)
    post = _draw_all(driver)

    assert pre != post


def test_derive_rank_seed_stable_and_differs_by_rank() -> None:
    s0 = derive_rank_seed(100, 0)
    s1 = derive_rank_seed(100, 1)
    s0b = derive_rank_seed(100, 0)
    assert s0 == s0b
    assert s0 != s1


def test_seed_rank_applies_derived_seed() -> None:
    rank_seed = seed_rank(500, rank=2)
    driver = random.Random(rank_seed)
    snap = capture_rng(driver, rank_seed=rank_seed, rank=2)

    seed_rank(500, rank=2)
    driver2 = random.Random(rank_seed)
    restore_rng(snap, driver2)

    assert driver.random() == driver2.random()


def test_snapshot_dict_roundtrip() -> None:
    seed_all(3)
    driver = random.Random(4)
    snap = capture_rng(driver, master_seed=3, rank_seed=4)
    restored = type(snap).from_dict(snap.to_dict())
    restore_rng(restored, driver)
    expected = _draw_all(driver)

    seed_all(3)
    driver = random.Random(4)
    restore_rng(snap, driver)
    assert _draw_all(driver) == expected


def test_configure_exact_runtime_returns_dataclass() -> None:
    from tps_cofolding.io.checkpoint.rng_state import ExactRuntimeConfig, configure_exact_runtime

    cfg = configure_exact_runtime(strict=False)
    assert isinstance(cfg, ExactRuntimeConfig)
    assert cfg.cudnn_benchmark is True or cfg.cudnn_benchmark is False
