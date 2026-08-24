"""Unit tests for distributed shoot helpers (single-process fallback)."""

from __future__ import annotations

import torch

from tps_cofolding.evaluation.tps.distributed_shoot import (
    ddp_shoot_enabled,
    replica_shard_indices,
    shard_shoot_inputs,
    world_size,
)


def test_world_size_defaults_to_one() -> None:
    assert world_size() >= 1


def test_replica_shard_indices_single_rank() -> None:
    idx = replica_shard_indices(58)
    assert idx == list(range(58))


def test_shard_shoot_inputs_full_batch() -> None:
    x = torch.randn(4, 2, 3)
    score = torch.ones(4)
    noise = torch.full((4,), 0.5)
    shard = shard_shoot_inputs(x, score, noise)
    assert shard is not None
    assert shard.indices == [0, 1, 2, 3]
    assert shard.x_k.shape == (4, 2, 3)


def test_ddp_shoot_disabled_without_multi_world(monkeypatch) -> None:
    monkeypatch.setenv("WORLD_SIZE", "1")
    assert not ddp_shoot_enabled()
