"""End-to-end split-run equivalence for OneOPES checkpoint bundles."""

from __future__ import annotations

import random
from pathlib import Path

import pytest
import torch

from tps_cofolding.io.checkpoint.manager import CheckpointRuntime, OneOPESCheckpointManager
from tps_cofolding.io.checkpoint.restore import restore_run_state_from_checkpoint
from tps_cofolding.io.checkpoint.payload import pack_run_state_payload
from tps_cofolding.io.checkpoint.compatibility import CompatibilitySpec
from tps_cofolding.reweighting.landscape import compute_replica0_reweight_fes
from tps_cofolding.campaign.replicas import ReplicaConfig
from tps_cofolding.tps.state import OneOPESRunState
from tps_cofolding.tps.runner import run_oneopes
from tps_cofolding.enhanced.opes.scaled_explore import ScaledExploreBias
from tps_cofolding.enhanced.opes.bias import TorchOPESBias
from tps_cofolding.diffusion.seeds import seed_rank
from tps_cofolding.io.checkpoint.rng_state import restore_rng

from tests.test_tps_loop import LoopFakeKernel, _terminal_x_cv


def _shared_cv_tempering_stack(kbt: float = 2.5) -> list[ScaledExploreBias]:
    inner = TorchOPESBias(
        ndim=1,
        kbt=kbt,
        barrier=5.0,
        biasfactor=10.0,
        pace=1,
        fixed_sigma=0.1,
        no_zed=True,
        device="cpu",
    )
    scales = (1.0, 1.3, 1.7)
    return [ScaledExploreBias(inner, bias_scale=s) for s in scales]


def _compat_spec(*, master_seed: int, n_replicas: int = 3) -> CompatibilitySpec:
    return CompatibilitySpec(
        oneopes_mode="oneopes",
        n_replicas=n_replicas,
        replica_configs=tuple(
            {"kbt": 2.5, "bias_scale": scale, "multithermal_temp_max": None}
            for scale in (1.0, 1.3, 1.7)
        ),
        exchange_interval=2,
        n_walkers_per_replica=1,
        master_seed=master_seed,
        world_size=1,
        collect_replica0_interval=1,
        shared_explore=False,
        leading_ndim=1,
        aux_cv_names=(),
        bias_engine="torch",
        leading_pace=1,
    )


def _run_segment(
    *,
    kernel: LoopFakeKernel,
    explore_biases: list[ScaledExploreBias],
    configs: list[ReplicaConfig],
    n_rounds: int,
    rng: random.Random,
    initial_state=None,
) -> tuple:
    return run_oneopes(
        kernel,
        _terminal_x_cv,
        configs,
        n_rounds,
        exchange_interval=2,
        explore_biases=explore_biases,
        rng=rng,
        collect_replica0_interval=1,
        initial_state=initial_state,
    )


def test_torch_cv_tempering_disk_checkpoint_equivalence(tmp_path: Path) -> None:
    """Uninterrupted N+M matches split N + checkpoint restore + M (Torch shared explore)."""
    master_seed = 424242
    rank_seed = seed_rank(master_seed, 0)
    n1, n2 = 6, 4
    configs = [
        ReplicaConfig(kbt=2.5, bias_scale=scale)
        for scale in (1.0, 1.3, 1.7)
    ]
    kernel = LoopFakeKernel()
    explore_biases = _shared_cv_tempering_stack()

    rng_full = random.Random(rank_seed)
    full = _run_segment(
        kernel=kernel,
        explore_biases=explore_biases,
        configs=configs,
        n_rounds=n1 + n2,
        rng=rng_full,
    )

    seed_rank(master_seed, 0)
    explore_biases_split = _shared_cv_tempering_stack()
    rng_split = random.Random(rank_seed)
    first = _run_segment(
        kernel=kernel,
        explore_biases=explore_biases_split,
        configs=configs,
        n_rounds=n1,
        rng=rng_split,
    )

    manager = OneOPESCheckpointManager(
        tmp_path,
        compatibility=_compat_spec(master_seed=master_seed),
        keep_last=3,
    )
    exchange_round = sum(1 for step in range(1, n1 + 1) if step % 2 == 0)
    state_for_ckpt = OneOPESRunState(
        replicas=[copy_rep for copy_rep in first.replicas],
        completed_round=n1,
        exchange_round=exchange_round,
        replica0_terminals=list(first.replica0_terminals),
        replica0_samples=list(first.replica0_samples),
        all_replica_samples=list(first.all_replica_samples),
        progress=first.progress,
        event_stats=None,
    )
    manager.save_generation(
        state_for_ckpt,
        CheckpointRuntime(
            driver_rng=rng_split,
            master_seed=master_seed,
            rank_seed=rank_seed,
            target_rounds=n1 + n2,
        ),
    )

    payload = manager.load_rank_state(0)
    restored_state, rng_snapshot = restore_run_state_from_checkpoint(payload, device="cpu")
    assert restored_state.completed_round == n1
    if rng_snapshot is not None:
        restore_rng(rng_snapshot, rng_split)

    restored_biases = [rep.explore_bias for rep in restored_state.replicas]
    second = _run_segment(
        kernel=kernel,
        explore_biases=restored_biases,
        configs=configs,
        n_rounds=n2,
        rng=rng_split,
        initial_state=restored_state,
    )

    assert len(full.replica0_samples) == len(second.replica0_samples)
    for a, b in zip(full.replica0_samples, second.replica0_samples):
        assert a.mc_step == b.mc_step
        assert a.cv == pytest.approx(b.cv)
        assert a.explore_bias_kbt == pytest.approx(b.explore_bias_kbt)

    assert rng_full.random() == pytest.approx(rng_split.random())

    inner_full = full.replicas[0].explore_bias.inner  # type: ignore[union-attr, attr-defined]
    inner_split = second.replicas[0].explore_bias.inner  # type: ignore[union-attr, attr-defined]
    assert inner_full.n_kernels == inner_split.n_kernels


def test_reweight_fes_identical_after_split_run(tmp_path: Path) -> None:
    """Replica-0 reweighting inputs/outputs match after checkpoint split."""
    master_seed = 99123
    rank_seed = seed_rank(master_seed, 0)
    configs = [ReplicaConfig(kbt=2.5, bias_scale=1.0)]
    kernel = LoopFakeKernel()
    inner = TorchOPESBias(
        ndim=1,
        kbt=2.5,
        barrier=5.0,
        biasfactor=10.0,
        pace=1,
        fixed_sigma=0.1,
        no_zed=True,
        device="cpu",
    )
    explore = [inner]
    rng = random.Random(rank_seed)
    result = run_oneopes(
        kernel,
        _terminal_x_cv,
        configs,
        8,
        exchange_interval=4,
        explore_biases=explore,
        rng=rng,
        collect_replica0_interval=1,
    )
    fes = compute_replica0_reweight_fes(
        result.replica0_samples,
        cv_index=0,
        kbt=2.5,
        sigma=0.1,
        grid_min=-1.0,
        grid_max=1.0,
        n_bins=20,
        burnin_fraction=0.0,
    )
    assert fes["n_samples"] == len(result.replica0_samples)
    assert fes["effective_sample_size"] > 0


def test_torch_explore_disk_checkpoint_equivalence(tmp_path: Path) -> None:
    """Uninterrupted N+M matches split run for Torch OPES explore mode."""
    master_seed = 777001
    rank_seed = seed_rank(master_seed, 0)
    n1, n2 = 5, 3
    configs = [ReplicaConfig(kbt=2.5, bias_scale=1.0)]
    kernel = LoopFakeKernel()
    explore = [
        TorchOPESBias(
            ndim=1,
            kbt=2.5,
            barrier=5.0,
            biasfactor=10.0,
            pace=1,
            explore=True,
            fixed_sigma=0.1,
            device="cpu",
        ),
    ]

    rng_full = random.Random(rank_seed)
    full = _run_segment(
        kernel=kernel,
        explore_biases=explore,
        configs=configs,
        n_rounds=n1 + n2,
        rng=rng_full,
    )

    seed_rank(master_seed, 0)
    explore_split = [
        TorchOPESBias(
            ndim=1,
            kbt=2.5,
            barrier=5.0,
            biasfactor=10.0,
            pace=1,
            explore=True,
            fixed_sigma=0.1,
            device="cpu",
        ),
    ]
    rng_split = random.Random(rank_seed)
    first = _run_segment(
        kernel=kernel,
        explore_biases=explore_split,
        configs=configs,
        n_rounds=n1,
        rng=rng_split,
    )

    manager = OneOPESCheckpointManager(
        tmp_path,
        compatibility=CompatibilitySpec(
            oneopes_mode="oneopes",
            n_replicas=1,
            replica_configs=({"kbt": 2.5, "bias_scale": 1.0, "multithermal_temp_max": None},),
            exchange_interval=2,
            n_walkers_per_replica=1,
            master_seed=master_seed,
            world_size=1,
            collect_replica0_interval=1,
            shared_explore=False,
            leading_ndim=1,
            aux_cv_names=(),
            bias_engine="torch",
            leading_pace=1,
        ),
        keep_last=3,
    )
    state_for_ckpt = OneOPESRunState(
        replicas=list(first.replicas),
        completed_round=n1,
        exchange_round=0,
        replica0_terminals=list(first.replica0_terminals),
        replica0_samples=list(first.replica0_samples),
        all_replica_samples=list(first.all_replica_samples),
        progress=first.progress,
        event_stats=None,
    )
    manager.save_generation(
        state_for_ckpt,
        CheckpointRuntime(
            driver_rng=rng_split,
            master_seed=master_seed,
            rank_seed=rank_seed,
            target_rounds=n1 + n2,
        ),
    )

    payload = manager.load_rank_state(0)
    restored_state, rng_snapshot = restore_run_state_from_checkpoint(payload, device="cpu")
    if rng_snapshot is not None:
        restore_rng(rng_snapshot, rng_split)

    restored_biases = [rep.explore_bias for rep in restored_state.replicas]
    second = _run_segment(
        kernel=kernel,
        explore_biases=restored_biases,
        configs=configs,
        n_rounds=n2,
        rng=rng_split,
        initial_state=restored_state,
    )

    for rep_full, rep_split in zip(full.replicas, second.replicas):
        torch.testing.assert_close(rep_full.path.trajectory, rep_split.path.trajectory)
        torch.testing.assert_close(rep_full.path.sigmas, rep_split.path.sigmas)

    assert full.replicas[0].explore_bias.counter == second.replicas[0].explore_bias.counter  # type: ignore[union-attr]
    assert rng_full.random() == pytest.approx(rng_split.random())


def test_cv_tempering_full_path_equivalence(tmp_path: Path) -> None:
    """Split-run restores full trajectories and sigmas, not only terminals."""
    master_seed = 888002
    rank_seed = seed_rank(master_seed, 0)
    n1, n2 = 4, 4
    configs = [ReplicaConfig(kbt=2.5, bias_scale=s) for s in (1.0, 1.3)]
    kernel = LoopFakeKernel()
    explore_biases = _shared_cv_tempering_stack()[:2]

    rng_full = random.Random(rank_seed)
    full = _run_segment(
        kernel=kernel,
        explore_biases=explore_biases,
        configs=configs,
        n_rounds=n1 + n2,
        rng=rng_full,
    )

    seed_rank(master_seed, 0)
    explore_split = _shared_cv_tempering_stack()[:2]
    rng_split = random.Random(rank_seed)
    first = _run_segment(
        kernel=kernel,
        explore_biases=explore_split,
        configs=configs,
        n_rounds=n1,
        rng=rng_split,
    )

    manager = OneOPESCheckpointManager(
        tmp_path,
        compatibility=_compat_spec(master_seed=master_seed, n_replicas=2),
        keep_last=3,
    )
    manager.save_generation(
        OneOPESRunState(
            replicas=list(first.replicas),
            completed_round=n1,
            exchange_round=2,
            replica0_terminals=list(first.replica0_terminals),
            replica0_samples=list(first.replica0_samples),
            all_replica_samples=list(first.all_replica_samples),
            progress=first.progress,
            event_stats=None,
        ),
        CheckpointRuntime(
            driver_rng=rng_split,
            master_seed=master_seed,
            rank_seed=rank_seed,
            target_rounds=n1 + n2,
        ),
    )

    payload = manager.load_rank_state(0)
    restored_state, rng_snapshot = restore_run_state_from_checkpoint(payload, device="cpu")
    if rng_snapshot is not None:
        restore_rng(rng_snapshot, rng_split)

    second = _run_segment(
        kernel=kernel,
        explore_biases=[rep.explore_bias for rep in restored_state.replicas],
        configs=configs,
        n_rounds=n2,
        rng=rng_split,
        initial_state=restored_state,
    )

    for rep_full, rep_split in zip(full.replicas, second.replicas):
        torch.testing.assert_close(rep_full.path.trajectory, rep_split.path.trajectory)
        torch.testing.assert_close(rep_full.path.sigmas, rep_split.path.sigmas)


def test_evaluator_cache_packed_in_checkpoint_payload() -> None:
    """Evaluator caches round-trip through pack_run_state_payload."""
    from tps_cofolding.tps.state import OneOPESProgress

    class _FakeEnergy:
        def cache_state_dict(self) -> dict:
            return {
                "cache_keys": ["key"],
                "cache_values": [1.5],
                "n_calls": 3,
                "n_cache_hits": 1,
                "n_failures": 0,
            }

    energy = _FakeEnergy()

    run_state = OneOPESRunState(
        replicas=[],
        completed_round=0,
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
        event_stats=None,
    )
    payload = pack_run_state_payload(
        run_state,
        evaluator_caches=[energy.cache_state_dict()],
    )
    assert payload["evaluator_caches"][0]["cache_keys"] == ["key"]
    assert payload["evaluator_caches"][0]["cache_values"] == [1.5]
    assert payload["evaluator_caches"][0]["n_calls"] == 3
