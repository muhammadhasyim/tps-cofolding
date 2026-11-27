"""Unit tests for OneOPESCheckpointManager (no MPI)."""

from __future__ import annotations

import dataclasses
import json
import random
from pathlib import Path
from unittest import mock

import pytest
import torch

from tps_cofolding.tps.path import TPSPath
from tps_cofolding.io.checkpoint.compatibility import CheckpointError, CompatibilitySpec, validate_resume_target
from tps_cofolding.io.checkpoint.manager import CheckpointRuntime, OneOPESCheckpointManager
from tps_cofolding.tps.state import OneOPESProgress, OneOPESRunState
from tps_cofolding.io.checkpoint.restore import restore_run_state_from_checkpoint
from tps_cofolding.io.checkpoint.payload import pack_run_state_payload, unpack_run_state_payload
from tps_cofolding.tps.samples import Replica0Sample, ReplicaCVSample
from tps_cofolding.campaign.replicas import ReplicaConfig
from tps_cofolding.tps.state import ReplicaState


def _make_path(seed: int = 0) -> TPSPath:
    g = torch.Generator().manual_seed(seed)
    traj = torch.randn(4, 1, 2, 3, generator=g)
    sigmas = torch.linspace(1.0, 0.1, 4)
    return TPSPath(trajectory=traj, sigmas=sigmas)


def _make_run_state(*, completed_round: int = 10) -> OneOPESRunState:
    replicas = [
        ReplicaState(
            config=ReplicaConfig(kbt=2.5, bias_scale=1.0),
            path=_make_path(seed=idx),
            cv_committed=torch.tensor([float(idx)], dtype=torch.float64),
        )
        for idx in range(2)
    ]
    return OneOPESRunState(
        replicas=replicas,
        completed_round=completed_round,
        exchange_round=1,
        replica0_terminals=[replicas[0].path.terminal.detach().clone()],
        replica0_samples=[
            Replica0Sample(mc_step=completed_round, cv=(0.5,), explore_bias_kbt=0.1),
        ],
        all_replica_samples=[
            ReplicaCVSample(
                replica_idx=0,
                mc_step=completed_round,
                cv=(0.5,),
                explore_bias_kbt=0.1,
            ),
            ReplicaCVSample(
                replica_idx=1,
                mc_step=completed_round,
                cv=(1.5,),
                explore_bias_kbt=0.2,
            ),
        ],
        progress=OneOPESProgress(
            n_shoot=20,
            n_shoot_accepted=8,
            n_exchange=2,
            n_exchange_accepted=1,
            per_replica=[{"shoot": 10, "accepted": 4}, {"shoot": 10, "accepted": 4}],
        ),
    )


def _make_spec(
    *,
    master_seed: int = 42,
    kbt: float = 2.5,
    world_size: int = 1,
    score_scale: float = 1.0,
    replica_tempering_mode: str | None = None,
    kernel_integrator: str | None = None,
) -> CompatibilitySpec:
    return CompatibilitySpec(
        oneopes_mode="torch",
        n_replicas=2,
        replica_configs=(
            {
                "kbt": kbt,
                "bias_scale": 1.0,
                "multithermal_temp_max": None,
                "score_scale": score_scale,
                "noise_scale": 1.0,
            },
            {
                "kbt": kbt,
                "bias_scale": 1.0,
                "multithermal_temp_max": None,
                "score_scale": score_scale * 0.95,
                "noise_scale": 1.0,
            },
        ),
        exchange_interval=1,
        n_walkers_per_replica=1,
        master_seed=master_seed,
        world_size=world_size,
        collect_replica0_interval=1,
        path_shape=(4, 1, 2, 3),
        replica_tempering_mode=replica_tempering_mode,
        kernel_integrator=kernel_integrator,
        schedule_power=2.0,
        sigma_min_stop=0.032,
        sigma_tempering_max=1.0,
    )


def _manager(tmp_path: Path, spec: CompatibilitySpec | None = None) -> OneOPESCheckpointManager:
    return OneOPESCheckpointManager(
        tmp_path,
        compatibility=spec or _make_spec(),
        rank=0,
        world_size=1,
        keep_last=3,
    )


def _save(
    manager: OneOPESCheckpointManager,
    run_state: OneOPESRunState,
    *,
    master_seed: int = 42,
) -> Path:
    runtime = CheckpointRuntime(
        driver_rng=random.Random(master_seed),
        rank=0,
        world_size=1,
        master_seed=master_seed,
        rank_seed=master_seed,
        target_rounds=100,
    )
    return manager.save_generation(run_state, runtime)


def test_pack_unpack_roundtrip() -> None:
    run_state = _make_run_state(completed_round=7)
    payload = pack_run_state_payload(run_state)
    restored, _bias = unpack_run_state_payload(payload)
    assert restored.completed_round == 7
    assert restored.exchange_round == 1
    assert len(restored.replicas) == 2
    assert restored.replica0_samples[0].explore_bias_kbt == pytest.approx(0.1)
    assert len(restored.all_replica_samples) == 2
    assert restored.all_replica_samples[1].replica_idx == 1
    torch.testing.assert_close(
        restored.replicas[0].path.trajectory,
        run_state.replicas[0].path.trajectory,
    )


def test_pack_unpack_roundtrip_move_schedule_and_exchange_prob() -> None:
    run_state = dataclasses.replace(
        _make_run_state(completed_round=7),
        move_schedule="mixture",
        exchange_prob=0.3,
    )
    payload = pack_run_state_payload(run_state)
    assert payload["move_schedule"] == "mixture"
    assert payload["exchange_prob"] == pytest.approx(0.3)
    restored, _bias = unpack_run_state_payload(payload)
    assert restored.move_schedule == "mixture"
    assert restored.exchange_prob == pytest.approx(0.3)


def test_pack_omits_default_move_schedule_and_exchange_prob() -> None:
    """Old-checkpoint byte-compatibility: defaults must not grow the payload."""
    run_state = _make_run_state(completed_round=7)
    payload = pack_run_state_payload(run_state)
    assert "move_schedule" not in payload
    assert "exchange_prob" not in payload
    restored, _bias = unpack_run_state_payload(payload)
    assert restored.move_schedule == "composed"
    assert restored.exchange_prob == pytest.approx(0.5)


def test_pack_unpack_roundtrip_deposit_timing() -> None:
    run_state = dataclasses.replace(
        _make_run_state(completed_round=7),
        deposit_timing="end_of_round",
    )
    payload = pack_run_state_payload(run_state)
    assert payload["deposit_timing"] == "end_of_round"
    restored, _bias = unpack_run_state_payload(payload)
    assert restored.deposit_timing == "end_of_round"


def test_pack_omits_default_deposit_timing() -> None:
    """Old-checkpoint byte-compatibility: the default must not grow the payload."""
    run_state = _make_run_state(completed_round=7)
    payload = pack_run_state_payload(run_state)
    assert "deposit_timing" not in payload
    restored, _bias = unpack_run_state_payload(payload)
    assert restored.deposit_timing == "inline"


def test_pack_unpack_roundtrip_round_level_move_counters() -> None:
    run_state = _make_run_state(completed_round=7)
    run_state.progress.n_local_rounds = 5
    run_state.progress.n_exchange_rounds = 2
    payload = pack_run_state_payload(run_state)
    assert payload["progress"]["n_local_rounds"] == 5
    assert payload["progress"]["n_exchange_rounds"] == 2
    restored, _bias = unpack_run_state_payload(payload)
    assert restored.progress.n_local_rounds == 5
    assert restored.progress.n_exchange_rounds == 2


def test_unpack_old_style_progress_payload_defaults_round_counters_to_zero() -> None:
    """Checkpoints written before this field existed must still load."""
    run_state = _make_run_state(completed_round=7)
    payload = pack_run_state_payload(run_state)
    payload["progress"].pop("n_local_rounds", None)
    payload["progress"].pop("n_exchange_rounds", None)
    restored, _bias = unpack_run_state_payload(payload)
    assert restored.progress.n_local_rounds == 0
    assert restored.progress.n_exchange_rounds == 0


def test_staging_failure_leaves_previous_generation_loadable(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    gen1 = _save(manager, _make_run_state(completed_round=5))
    assert gen1.is_dir()
    assert manager.discover_latest() == gen1

    original_torch_save = torch.save

    def failing_save(*args: object, **kwargs: object) -> None:
        raise OSError("simulated staging write failure")

    with mock.patch("tps_cofolding.io.checkpoint.manager.torch.save", failing_save):
        with pytest.raises(OSError, match="simulated staging write failure"):
            _save(manager, _make_run_state(completed_round=10))

    latest = manager.discover_latest()
    assert latest == gen1
    payload = manager.load_rank_state(0, generation=gen1)
    restored, _ = unpack_run_state_payload(payload)
    assert restored.completed_round == 5


def test_checksum_rejection(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    gen_dir = _save(manager, _make_run_state(completed_round=3))
    state_path = gen_dir / "rank_000" / "state.pt"
    state_path.write_bytes(b"corrupted")

    with pytest.raises(CheckpointError, match="mismatch"):
        manager.validate_manifest(gen_dir)

    with pytest.raises(CheckpointError, match="mismatch"):
        manager.load_rank_state(0, generation=gen_dir)


def test_weights_only_loading(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    gen_dir = _save(manager, _make_run_state(completed_round=12))
    payload = manager.load_rank_state(0, generation=gen_dir)
    assert isinstance(payload, dict)
    assert payload["schema_version"] == 2
    assert isinstance(payload["replicas"][0]["trajectory"], torch.Tensor)
    restored, _ = unpack_run_state_payload(payload)
    assert restored.completed_round == 12


@pytest.mark.parametrize(
    ("field", "mutator"),
    [
        ("kbt", lambda spec: _make_spec(kbt=3.0)),
        ("seed", lambda spec: _make_spec(master_seed=99)),
        ("world_size", lambda spec: _make_spec(world_size=2)),
        ("score_scale", lambda spec: _make_spec(score_scale=0.9)),
        ("tempering_mode", lambda spec: _make_spec(replica_tempering_mode="noise_tempering_edm")),
        ("integrator", lambda spec: _make_spec(kernel_integrator="edm_heun")),
    ],
)
def test_compatibility_rejection(
    tmp_path: Path,
    field: str,
    mutator: object,
) -> None:
    saved_spec = _make_spec()
    manager = _manager(tmp_path, spec=saved_spec)
    gen_dir = _save(manager, _make_run_state(completed_round=4))

    runtime_spec = mutator(saved_spec)  # type: ignore[operator, call-arg]
    manager_mismatch = _manager(tmp_path, spec=runtime_spec)

    with pytest.raises(CheckpointError, match="compatibility mismatch"):
        manager_mismatch.load_rank_state(0, generation=gen_dir)


@pytest.mark.parametrize(
    ("field", "stored", "runtime"),
    [
        ("shoot_index_mode", "uniform", "edm"),
        ("pcn_rho", 0.8, 0.5),
        ("pcn_full_seed", False, True),
        ("move_schedule", "composed", "mixture"),
        ("denoiser_matmul_precision", "highest", "high"),
        ("sucos_bundle_sha256", "a" * 64, "b" * 64),
        ("xtal_reference_sha256", "a" * 64, "b" * 64),
    ],
)
def test_recorded_move_and_precision_fields_block_a_changed_resume(
    field: str, stored: object, runtime: object,
) -> None:
    """Once recorded, the shooting law, pCN kernel and TF32 are dynamics."""
    saved = dataclasses.replace(_make_spec(), **{field: stored})
    changed = dataclasses.replace(_make_spec(), **{field: runtime})
    with pytest.raises(CheckpointError, match=field):
        saved.validate_against(changed)
    saved.validate_against(dataclasses.replace(_make_spec(), **{field: stored}))


@pytest.mark.parametrize(
    "field",
    ["shoot_index_mode", "pcn_rho", "pcn_full_seed", "move_schedule",
     "denoiser_matmul_precision", "sucos_bundle_sha256", "xtal_reference_sha256"],
)
def test_older_checkpoints_without_the_new_fields_still_resume(field: str) -> None:
    """Running Boltz cells were checkpointed before these keys existed."""
    legacy = CompatibilitySpec.from_canonical_dict(
        {k: v for k, v in _make_spec().canonical_dict().items() if k != field},
    )
    assert getattr(legacy, field) is None
    runtime = dataclasses.replace(
        _make_spec(),
        **{field: {"shoot_index_mode": "edm", "pcn_rho": 0.8, "pcn_full_seed": False,
                   "move_schedule": "composed",
                   "denoiser_matmul_precision": "high",
                   "sucos_bundle_sha256": "c" * 64,
                   "xtal_reference_sha256": "d" * 64}[field]},
    )
    legacy.validate_against(runtime)


def test_cached_conditioning_is_provenance_not_dynamics() -> None:
    """The cache reproduces the uncached call to float32 rounding."""
    saved = dataclasses.replace(_make_spec(), denoiser_cached_conditioning=False)
    runtime = dataclasses.replace(_make_spec(), denoiser_cached_conditioning=True)
    saved.validate_against(runtime)
    roundtrip = CompatibilitySpec.from_canonical_dict(runtime.canonical_dict())
    assert roundtrip.denoiser_cached_conditioning is True


def test_target_below_completed_round_fails() -> None:
    with pytest.raises(CheckpointError, match="target_rounds=5 < completed_round=10"):
        validate_resume_target(completed_round=10, target_rounds=5)


def test_target_equal_completed_round_ok() -> None:
    validate_resume_target(completed_round=10, target_rounds=10)


def test_discover_latest_fallback_when_latest_corrupt(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    gen1 = _save(manager, _make_run_state(completed_round=2))
    gen2 = _save(manager, _make_run_state(completed_round=8))

    manager.latest_path.write_text("nonexistent_generation\n", encoding="utf-8")
    discovered = manager.discover_latest()
    assert discovered == gen2
    assert discovered != gen1
    assert manager.latest_path.read_text(encoding="utf-8").strip() == gen2.name


def test_discover_latest_prefers_newer_generation_over_stale_pointer(tmp_path: Path) -> None:
    """A valid but older LATEST must not hide a newer published generation.

    Publishing can succeed and the LATEST rewrite can still fail (disk quota).
    Resume has to continue from the newer generation and repair the pointer.
    """
    manager = _manager(tmp_path)
    older = _save(manager, _make_run_state(completed_round=2))
    newer = _save(manager, _make_run_state(completed_round=8))
    manager.latest_path.write_text(older.name + "\n", encoding="utf-8")

    discovered = manager.discover_latest()

    assert discovered == newer
    assert manager.latest_path.read_text(encoding="utf-8").strip() == newer.name


def test_keep_last_one_retains_only_the_newest_generation(tmp_path: Path) -> None:
    manager = OneOPESCheckpointManager(
        tmp_path,
        compatibility=_make_spec(),
        keep_last=1,
    )
    first = _save(manager, _make_run_state(completed_round=1))
    second = _save(manager, _make_run_state(completed_round=2))

    remaining = [
        p.name
        for p in (tmp_path / "checkpoints").iterdir()
        if p.is_dir() and not p.name.startswith(".staging-")
    ]
    assert remaining == [second.name]
    assert not first.exists()
    assert manager.latest_path.read_text(encoding="utf-8").strip() == second.name


def test_prune_old_generations(tmp_path: Path) -> None:
    manager = OneOPESCheckpointManager(
        tmp_path,
        compatibility=_make_spec(),
        keep_last=2,
    )
    _save(manager, _make_run_state(completed_round=1))
    _save(manager, _make_run_state(completed_round=2))
    gen3 = _save(manager, _make_run_state(completed_round=3))

    remaining = [
        p.name
        for p in (tmp_path / "checkpoints").iterdir()
        if p.is_dir() and not p.name.startswith(".staging-")
    ]
    assert len(remaining) == 2
    assert gen3.name in remaining


def test_manifest_schema_and_fingerprint(tmp_path: Path) -> None:
    spec = _make_spec(replica_tempering_mode="score_tempering", kernel_integrator="reverse_sde_euler")
    manager = _manager(tmp_path, spec=spec)
    gen_dir = _save(manager, _make_run_state(completed_round=15))
    manifest = json.loads((gen_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["format_id"] == "oneopes_checkpoint_v1"
    assert manifest["schema_version"] == 2
    assert manifest["compatibility_fingerprint"] == spec.fingerprint()
    assert manifest["completed_round"] == 15
    canonical = spec.canonical_dict()
    assert canonical["replica_tempering_mode"] == "score_tempering"
    assert canonical["kernel_integrator"] == "reverse_sde_euler"
    assert canonical["replica_configs"][0]["score_scale"] == 1.0
    assert canonical["sigma_tempering_max"] == 1.0


def test_signal_flags_set_by_handlers() -> None:
    OneOPESCheckpointManager.reset_signal_flags()
    OneOPESCheckpointManager.install_signal_handlers()
    OneOPESCheckpointManager.request_checkpoint = False
    OneOPESCheckpointManager.request_exit = False

    import signal as signal_mod

    signal_mod.raise_signal(signal_mod.SIGUSR1)
    assert OneOPESCheckpointManager.request_checkpoint is True
    assert OneOPESCheckpointManager.request_exit is False

    OneOPESCheckpointManager.reset_signal_flags()
    signal_mod.raise_signal(signal_mod.SIGTERM)
    assert OneOPESCheckpointManager.request_checkpoint is True
    assert OneOPESCheckpointManager.request_exit is True
    OneOPESCheckpointManager.reset_signal_flags()


class _FakeMPIComm:
    """Minimal MPI mock for multi-rank checkpoint publish tests."""

    _bcast_value: str = ""
    _gathered_by_rank: dict[int, list[dict[str, object]]] = {}

    def __init__(self, rank: int, size: int) -> None:
        self._rank = rank
        self._size = size

    def Get_rank(self) -> int:
        return self._rank

    def Get_size(self) -> int:
        return self._size

    def bcast(self, value: str | None, root: int = 0) -> str:
        del root
        if self._rank == 0:
            _FakeMPIComm._bcast_value = value or ""
        return _FakeMPIComm._bcast_value

    def allgather(self, local: list[dict[str, object]]) -> list[list[dict[str, object]]]:
        _FakeMPIComm._gathered_by_rank[self._rank] = local
        if len(_FakeMPIComm._gathered_by_rank) < self._size:
            return [local]
        merged: list[dict[str, object]] = []
        for rank in range(self._size):
            merged.extend(_FakeMPIComm._gathered_by_rank.get(rank, []))
        return [merged]

    def Barrier(self) -> None:
        return

    def Get_op(self, name: str) -> str:
        return name

    def Allreduce(self, src: object, dst: object, op: object = None) -> None:
        del op
        import numpy as np

        dst[:] = np.asarray(src)

    @classmethod
    def reset(cls) -> None:
        cls._bcast_value = ""
        cls._gathered_by_rank = {}


def test_mpi_save_generation_merges_rank_shards(tmp_path: Path) -> None:
    """Rank 0 manifest lists all rank shards after allgather."""
    _FakeMPIComm.reset()
    spec = _make_spec(world_size=2)
    comm0 = _FakeMPIComm(0, 2)
    comm1 = _FakeMPIComm(1, 2)

    manager0 = OneOPESCheckpointManager(
        tmp_path,
        compatibility=spec,
        rank=0,
        world_size=2,
        keep_last=3,
    )
    manager1 = OneOPESCheckpointManager(
        tmp_path,
        compatibility=spec,
        rank=1,
        world_size=2,
        keep_last=3,
    )
    run_state = _make_run_state(completed_round=6)
    runtime = CheckpointRuntime(
        driver_rng=random.Random(42),
        rank=0,
        world_size=2,
        master_seed=42,
        rank_seed=42,
        target_rounds=100,
    )

    with mock.patch(
        "tps_cofolding.io.checkpoint.manager._get_mpi_comm",
        side_effect=[comm1, comm0],
    ):
        runtime1 = CheckpointRuntime(
            driver_rng=random.Random(43),
            rank=1,
            world_size=2,
            master_seed=42,
            rank_seed=43,
            target_rounds=100,
        )
        manager1.save_generation(run_state, runtime1)
        gen0 = manager0.save_generation(run_state, runtime)

    manifest = json.loads((gen0 / "manifest.json").read_text(encoding="utf-8"))
    rank_paths = {entry["path"] for entry in manifest["files"]}
    assert "rank_000/state.pt" in rank_paths
    assert "rank_001/state.pt" in rank_paths


def test_reduce_checkpoint_signal_flags_or_across_ranks() -> None:
    from tps_cofolding.io.checkpoint.manager import reduce_checkpoint_signal_flags

    OneOPESCheckpointManager.reset_signal_flags()
    OneOPESCheckpointManager.request_checkpoint = True
    OneOPESCheckpointManager.request_exit = False

    comm = _FakeMPIComm(0, 2)
    with mock.patch(
        "tps_cofolding.io.checkpoint.manager._get_mpi_comm",
        return_value=comm,
    ):
        ckpt, exit_req = reduce_checkpoint_signal_flags(world_size=2)

    assert ckpt is True
    assert exit_req is False
    OneOPESCheckpointManager.reset_signal_flags()


def test_checkpoint_with_plumed_sessions_is_refused() -> None:
    """A checkpoint of the PLUMED engine names the torch-only release instead of failing later."""
    payload = {"plumed": [{"session_id": "replica_0_replica_0", "replay_log": []}]}
    with pytest.raises(ValueError, match="torch engine only"):
        restore_run_state_from_checkpoint(payload)


def test_plumed_bias_graph_node_is_refused() -> None:
    from tps_cofolding.io.checkpoint.bias_graph import (
        BiasGraphCheckpoint,
        BiasNodeRecord,
        restore_bias_graph_checkpoint,
    )

    graph = BiasGraphCheckpoint(
        nodes={
            "wrap": BiasNodeRecord(node_id="wrap", node_type="ScaledExploreBias", inner_id="inner", bias_scale=1.0),
            "inner": BiasNodeRecord(node_id="inner", node_type="PlumedCompositeBias", state={"replica_index": 0}),
        },
        replica_slots=[{"explore": "wrap"}],
    )
    with pytest.raises(ValueError, match="torch engine only"):
        restore_bias_graph_checkpoint(graph)
