"""Unit tests for distributed shoot helpers (single-process fallback)."""

from __future__ import annotations

import torch

from tps_cofolding.evaluation.tps.distributed_shoot import (
    ddp_shoot_enabled,
    replica_shard_indices,
    shard_shoot_inputs,
    suffix_ddp_active,
    suffix_ddp_requested,
    world_size,
)
from tps_cofolding.evaluation.tps.distributed_torch import finalize_distributed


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


def test_two_gpu_shards_split_a_148_rung_ladder(monkeypatch) -> None:
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("RANK", "0")
    even = replica_shard_indices(148)
    monkeypatch.setenv("RANK", "1")
    odd = replica_shard_indices(148)
    assert even == list(range(0, 148, 2))
    assert odd == list(range(1, 148, 2))
    assert len(even) == len(odd) == 74
    assert sorted(even + odd) == list(range(148))


def test_tube_round_can_disable_ddp_suffix(monkeypatch) -> None:
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("TPS_DDP_SHOOT", "1")
    assert suffix_ddp_requested() is True
    with suffix_ddp_active(False):
        assert suffix_ddp_requested() is False
    assert suffix_ddp_requested() is True


def test_finalize_distributed_is_a_noop_without_process_group() -> None:
    finalize_distributed()
