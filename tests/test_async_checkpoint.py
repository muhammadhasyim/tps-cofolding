"""Async checkpoint hooks keep the driver unblocked between rounds."""

from __future__ import annotations

import random
from unittest.mock import patch

import torch

from tps_cofolding.io.checkpoint.hooks import CheckpointRoundHooks
from tps_cofolding.tps.state import OneOPESProgress, OneOPESRunState
from tps_cofolding.io.checkpoint.manager import CheckpointRuntime, OneOPESCheckpointManager
from tps_cofolding.io.checkpoint.compatibility import CompatibilitySpec
from tps_cofolding.campaign.replicas import ReplicaConfig
from tps_cofolding.tps.state import ReplicaState
from tps_cofolding.tps.path import TPSPath


def _minimal_state() -> OneOPESRunState:
    path = TPSPath(
        trajectory=torch.zeros(2, 1, 3, 3),
        sigmas=torch.tensor([1.0, 0.5]),
    )
    rep = ReplicaState(
        config=ReplicaConfig(kbt=1.0),
        path=path,
    )
    return OneOPESRunState(
        replicas=[rep],
        completed_round=1,
        exchange_round=0,
        replica0_terminals=[],
        replica0_samples=[],
        all_replica_samples=[],
        progress=OneOPESProgress(
            n_shoot=0,
            n_shoot_accepted=0,
            n_exchange=0,
            n_exchange_accepted=0,
            per_replica=[],
        ),
    )


def test_async_checkpoint_submits_background_save(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("TPS_ASYNC_CHECKPOINT", "1")
    spec = CompatibilitySpec(
        oneopes_mode="oneopes",
        n_replicas=1,
        replica_configs=({"kbt": 1.0},),
        exchange_interval=1,
        n_walkers_per_replica=1,
        master_seed=1,
        world_size=1,
    )
    manager = OneOPESCheckpointManager(tmp_path, compatibility=spec)
    runtime = CheckpointRuntime(driver_rng=random.Random(0), target_rounds=10)
    hooks = CheckpointRoundHooks(
        manager,
        runtime,
        interval_rounds=1,
        target_rounds=10,
    )
    state = _minimal_state()
    rng = random.Random(0)
    saves: list[int] = []

    def _track_save(st: OneOPESRunState, r: random.Random, *, completed: int, is_final: bool) -> None:
        saves.append(int(completed))

    with patch.object(hooks, "_save_sync", side_effect=_track_save):
        hooks.before_round(2, is_final=False)
        hooks.after_round(state, rng)
        hooks.before_round(3, is_final=False)
        hooks._wait_for_pending_save()
    assert saves == [1]


def test_close_waits_for_the_final_async_save(tmp_path, monkeypatch) -> None:
    """The final round's save runs on the checkpoint thread; ``close`` must not
    return before it does, or the end-of-run export runs beside it."""
    import threading

    monkeypatch.setenv("TPS_ASYNC_CHECKPOINT", "1")
    spec = CompatibilitySpec(
        oneopes_mode="oneopes",
        n_replicas=1,
        replica_configs=({"kbt": 1.0},),
        exchange_interval=1,
        n_walkers_per_replica=1,
        master_seed=1,
        world_size=1,
    )
    manager = OneOPESCheckpointManager(tmp_path, compatibility=spec)
    runtime = CheckpointRuntime(driver_rng=random.Random(0), target_rounds=1)
    hooks = CheckpointRoundHooks(manager, runtime, interval_rounds=1, target_rounds=1)
    release = threading.Event()
    finished: list[int] = []

    def _slow_save(st: OneOPESRunState, r: random.Random, *, completed: int, is_final: bool) -> None:
        release.wait(5.0)
        finished.append(int(completed))

    with patch.object(hooks, "_save_sync", side_effect=_slow_save):
        hooks.before_round(1, is_final=True)
        hooks.after_round(_minimal_state(), random.Random(0))
        assert finished == []  # submitted, still running
        threading.Timer(0.2, release.set).start()
        hooks.close()
        assert finished == [1]
    assert hooks._executor is None
    hooks.close()  # idempotent
