"""Group-aware ITRE bias history reconstructed from generation checkpoints.

Exercises the whole retroactive path a real run without a dedicated
``bias_epochs`` archive has to go through: write a few generation
checkpoints by hand (mimicking ``CheckpointManager.save_generation``'s
on-disk layout), then rebuild a causally ordered, per-group bias history from
them and feed it straight into :mod:`tps_cofolding.evaluation.tps.itre`.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from tps_cofolding.evaluation.tps.itre import apply_itre_time_correction, group_bias_kbt_fn
from tps_cofolding.evaluation.tps.itre_checkpoint_history import (
    assign_sample_epochs_from_history,
    build_generation_bias_history,
    discover_generation_checkpoints,
    peek_rung_groups,
)
from tps_cofolding.evaluation.tps.kernel import TPSPath
from tps_cofolding.evaluation.tps.oneopes_checkpoint import pack_run_state_payload
from tps_cofolding.evaluation.tps.oneopes_fes import ReplicaCVSample
from tps_cofolding.evaluation.tps.replica_config import ReplicaConfig
from tps_cofolding.evaluation.tps.replica_exchange import (
    OneOPESProgress,
    OneOPESRunState,
    ReplicaState,
    ScaledExploreBias,
)
from tps_cofolding.physics.bias.checkpoint import build_bias_graph_checkpoint
from tps_cofolding.physics.bias.opes_gpu import TorchOPESBias


def _path() -> TPSPath:
    return TPSPath(trajectory=torch.zeros(3, 1, 2, 3), sigmas=torch.ones(3))


def _progress() -> OneOPESProgress:
    return OneOPESProgress(
        n_shoot=0, n_shoot_accepted=0, n_exchange=0, n_exchange_accepted=0, per_replica=[],
    )


def _write_generation(
    root: Path,
    *,
    mc_step: int,
    replicas: list[ReplicaState],
) -> None:
    """Write one generation directory in the same layout the real writer uses."""
    run_state = OneOPESRunState(
        replicas=replicas,
        completed_round=mc_step,
        exchange_round=mc_step,
        replica0_terminals=[],
        replica0_samples=[],
        all_replica_samples=[],
        progress=_progress(),
    )
    bias_graph = build_bias_graph_checkpoint(replicas)
    payload = pack_run_state_payload(run_state, bias_graph=bias_graph)

    gen_dir = root / "checkpoints" / f"step_{mc_step:012d}-deadbeef"
    (gen_dir / "rank_000").mkdir(parents=True)
    torch.save(payload, gen_dir / "rank_000" / "state.pt")
    (gen_dir / "manifest.json").write_text(json.dumps({"completed_round": mc_step}))


def _per_group_replicas(kappa_g0: float, kappa_g1: float) -> list[ReplicaState]:
    """Two independent-bias rungs (group 0 and group 1), one walker each.

    A bias's very first ``update()`` call only records the reference CV and
    deposits no kernel (matching PLUMED's OPES semantics), so at least two
    calls are needed before ``batch_evaluate`` actually varies with the CV.
    """
    bias0 = TorchOPESBias(ndim=1, kbt=1.0, barrier=5.0, explore=True, pace=1, device="cpu")
    bias1 = TorchOPESBias(ndim=1, kbt=1.0, barrier=5.0, explore=True, pace=1, device="cpu")
    for step in (1, 2):
        bias0.update(torch.tensor([kappa_g0], dtype=torch.float64), mc_step=step)
        bias1.update(torch.tensor([kappa_g1], dtype=torch.float64), mc_step=step)
    return [
        ReplicaState(config=ReplicaConfig(kbt=1.0), path=_path(), explore_bias=bias0, group_idx=0),
        ReplicaState(config=ReplicaConfig(kbt=1.0), path=_path(), explore_bias=bias1, group_idx=1),
    ]


def test_discover_generation_checkpoints_orders_by_completed_round(tmp_path: Path) -> None:
    _write_generation(tmp_path, mc_step=100, replicas=_per_group_replicas(0.0, 0.0))
    _write_generation(tmp_path, mc_step=0, replicas=_per_group_replicas(0.0, 0.0))
    _write_generation(tmp_path, mc_step=50, replicas=_per_group_replicas(0.0, 0.0))

    refs = discover_generation_checkpoints(tmp_path)
    assert [ref.mc_step for ref in refs] == [0, 50, 100]


def test_discover_generation_checkpoints_skips_incomplete_dirs(tmp_path: Path) -> None:
    _write_generation(tmp_path, mc_step=0, replicas=_per_group_replicas(0.0, 0.0))
    staging = tmp_path / "checkpoints" / "step_000000000050-staging"
    staging.mkdir(parents=True)

    refs = discover_generation_checkpoints(tmp_path)
    assert [ref.mc_step for ref in refs] == [0]


def test_build_generation_bias_history_empty_when_no_checkpoints(tmp_path: Path) -> None:
    history = build_generation_bias_history(tmp_path)
    assert history.n_epochs == 0
    assert history.bias_by_group == ()
    assert history.group_of_replica == {}


def test_build_generation_bias_history_reduces_mw_walkers_to_their_rung(tmp_path: Path) -> None:
    """Regression pin: group_of_replica must be rung-indexed, not slot-indexed.

    Three walkers share rung 0's bias; a fourth walker is rung 1's sole
    walker with its own independent bias. ``ReplicaCVSample.replica_idx`` is
    the rung, never the flattened walker/slot position, so
    ``history.group_of_replica`` must have exactly 2 entries (rungs 0 and 1),
    not 4 (one per walker slot).
    """
    shared = TorchOPESBias(ndim=1, kbt=1.0, barrier=5.0, explore=True, device="cpu")
    other = TorchOPESBias(ndim=1, kbt=1.0, barrier=5.0, explore=True, device="cpu")
    replicas = [
        ReplicaState(
            config=ReplicaConfig(kbt=1.0), path=_path(),
            explore_bias=ScaledExploreBias(shared, bias_scale=1.0),
            group_idx=0, walker_idx=w,
        )
        for w in range(3)
    ] + [
        ReplicaState(
            config=ReplicaConfig(kbt=1.0), path=_path(),
            explore_bias=other, group_idx=1, walker_idx=0,
        ),
    ]
    _write_generation(tmp_path, mc_step=0, replicas=replicas)

    history = build_generation_bias_history(tmp_path)
    assert set(history.group_of_replica) == {0, 1}
    assert history.group_of_replica[0] != history.group_of_replica[1]
    assert len(history.bias_by_group[0]) == 2


def test_build_generation_bias_history_keeps_groups_independent(tmp_path: Path) -> None:
    """Per-group topology: group 0 and group 1 must stay distinct bias objects."""
    _write_generation(tmp_path, mc_step=0, replicas=_per_group_replicas(-1.0, 1.0))
    _write_generation(tmp_path, mc_step=50, replicas=_per_group_replicas(-1.0, 1.0))

    history = build_generation_bias_history(tmp_path)
    assert history.n_epochs == 2
    assert history.epoch_mc_steps == (0, 50)
    assert history.group_of_replica[0] != history.group_of_replica[1]

    g0 = history.group_of_replica[0]
    g1 = history.group_of_replica[1]
    cv = np.array([-1.0, 0.0, 1.0])
    fn = group_bias_kbt_fn(list(history.bias_by_group))
    assert not np.allclose(fn(g0, 0, cv), fn(g1, 0, cv))


def test_build_generation_bias_history_rejects_topology_change(tmp_path: Path) -> None:
    """A shared bias at step 0 becoming two independent ones is a real error."""
    shared = TorchOPESBias(ndim=1, kbt=1.0, barrier=5.0, explore=True, device="cpu")
    shared_replicas = [
        ReplicaState(
            config=ReplicaConfig(kbt=1.0), path=_path(),
            explore_bias=ScaledExploreBias(shared, bias_scale=1.0), group_idx=0,
        ),
        ReplicaState(
            config=ReplicaConfig(kbt=1.0), path=_path(),
            explore_bias=ScaledExploreBias(shared, bias_scale=1.0), group_idx=1,
        ),
    ]
    _write_generation(tmp_path, mc_step=0, replicas=shared_replicas)
    _write_generation(tmp_path, mc_step=50, replicas=_per_group_replicas(0.0, 0.0))

    try:
        build_generation_bias_history(tmp_path)
    except Exception as exc:  # noqa: BLE001 -- assert the specific message below
        assert "topology changed" in str(exc)
    else:
        raise AssertionError("expected a topology-change error")


def test_end_to_end_itre_correction_from_checkpoint_history(tmp_path: Path) -> None:
    """Full path: checkpoints -> history -> group_of_replica -> ITRE correction."""
    _write_generation(tmp_path, mc_step=0, replicas=_per_group_replicas(-1.0, 1.0))
    _write_generation(tmp_path, mc_step=50, replicas=_per_group_replicas(-1.0, 1.0))
    history = build_generation_bias_history(tmp_path)

    rows = [
        ReplicaCVSample(
            replica_idx=r, mc_step=step, cv=(0.2 * r,), explore_bias_kbt=0.3 + 0.1 * r,
            tempering_mode="mw",
        )
        for r in (0, 1)
        for step in (10, 60)
    ]
    epochs = assign_sample_epochs_from_history(rows, history)
    np.testing.assert_array_equal(epochs, [0, 1, 0, 1])

    corrected, diagnostics = apply_itre_time_correction(
        rows,
        group_of_replica=history.group_of_replica,
        epoch_of_sample=epochs,
        cross_bias_fn=group_bias_kbt_fn(list(history.bias_by_group)),
        n_epochs=history.n_epochs,
    )
    assert len(corrected) == 4
    assert set(diagnostics) == {str(g) for g in history.group_of_replica.values()}


def test_keep_groups_restores_only_requested_banks(tmp_path: Path) -> None:
    _write_generation(tmp_path, mc_step=0, replicas=_per_group_replicas(-1.0, 1.0))
    _write_generation(tmp_path, mc_step=50, replicas=_per_group_replicas(-1.0, 1.0))
    full = build_generation_bias_history(tmp_path)
    r0_group = full.group_of_replica[0]
    other = next(g for g in full.group_of_replica.values() if g != r0_group)
    subset = build_generation_bias_history(tmp_path, keep_groups=(r0_group,))
    assert subset.group_of_replica == full.group_of_replica
    for by_group in subset.bias_by_group:
        assert set(by_group) == {r0_group}
        assert other not in by_group
    assert peek_rung_groups(tmp_path) == full.group_of_replica
