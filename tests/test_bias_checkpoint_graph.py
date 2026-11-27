"""Bias graph checkpoint tests."""

from __future__ import annotations

import torch

from tps_cofolding.campaign.replicas import ReplicaConfig
from tps_cofolding.tps.state import ReplicaState
from tps_cofolding.enhanced.opes.scaled_explore import ScaledExploreBias
from tps_cofolding.tps.path import TPSPath
from tps_cofolding.io.checkpoint.bias_graph import (
    attach_bias_graph_to_replicas,
    build_bias_graph_checkpoint,
    group_of_replica_from_bias_graph,
    restore_bias_graph_checkpoint,
)
from tps_cofolding.enhanced.composite.expanded_ladder import TorchOPESExpandedScorePT
from tps_cofolding.enhanced.opes.bias import TorchOPESBias
from tps_cofolding.enhanced.tempering.path_weight import PathStatSums


def _make_path() -> TPSPath:
    traj = torch.zeros(3, 1, 2, 3)
    sigmas = torch.ones(3)
    return TPSPath(trajectory=traj, sigmas=sigmas)


def test_shared_cv_tempering_inner_deduplicated() -> None:
    shared = TorchOPESBias(ndim=1, kbt=2.5, barrier=5.0, explore=True, device="cpu")
    rep0 = ReplicaState(
        config=ReplicaConfig(kbt=2.5, bias_scale=0.5),
        path=_make_path(),
        explore_bias=ScaledExploreBias(shared, bias_scale=0.5),
    )
    rep1 = ReplicaState(
        config=ReplicaConfig(kbt=2.5, bias_scale=1.5),
        path=_make_path(),
        explore_bias=ScaledExploreBias(shared, bias_scale=1.5),
    )

    ckpt = build_bias_graph_checkpoint([rep0, rep1])
    torch_nodes = [n for n in ckpt.nodes.values() if n.node_type == "TorchOPESBias"]
    assert len(torch_nodes) == 1

    built = restore_bias_graph_checkpoint(ckpt, device="cpu")
    replicas = [
        ReplicaState(config=rep0.config, path=rep0.path),
        ReplicaState(config=rep1.config, path=rep1.path),
    ]
    attach_bias_graph_to_replicas(replicas, ckpt, built)

    inner0 = replicas[0].explore_bias.inner  # type: ignore[attr-defined]
    inner1 = replicas[1].explore_bias.inner  # type: ignore[attr-defined]
    assert inner0 is inner1


def test_group_of_replica_from_bias_graph_shares_a_group_for_shared_inner() -> None:
    """Two rungs sharing one live bias object -- global sharing -- are one group."""
    shared = TorchOPESBias(ndim=1, kbt=2.5, barrier=5.0, explore=True, device="cpu")
    rep0 = ReplicaState(
        config=ReplicaConfig(kbt=2.5, bias_scale=0.5),
        path=_make_path(),
        explore_bias=ScaledExploreBias(shared, bias_scale=0.5),
    )
    rep1 = ReplicaState(
        config=ReplicaConfig(kbt=2.5, bias_scale=1.5),
        path=_make_path(),
        explore_bias=ScaledExploreBias(shared, bias_scale=1.5),
    )
    ckpt = build_bias_graph_checkpoint([rep0, rep1])
    groups = group_of_replica_from_bias_graph(ckpt)
    assert groups[0] == groups[1]


def test_group_of_replica_from_bias_graph_splits_independent_biases() -> None:
    """Two rungs with their own independent bias -- per_group sharing -- differ."""
    rep0 = ReplicaState(
        config=ReplicaConfig(kbt=2.5, bias_scale=1.0),
        path=_make_path(),
        explore_bias=TorchOPESBias(ndim=1, kbt=2.5, barrier=5.0, explore=True, device="cpu"),
    )
    rep1 = ReplicaState(
        config=ReplicaConfig(kbt=2.5, bias_scale=1.0),
        path=_make_path(),
        explore_bias=TorchOPESBias(ndim=1, kbt=2.5, barrier=5.0, explore=True, device="cpu"),
    )
    ckpt = build_bias_graph_checkpoint([rep0, rep1])
    groups = group_of_replica_from_bias_graph(ckpt)
    assert groups[0] != groups[1]


def test_group_of_replica_from_bias_graph_gives_singleton_group_with_no_bias() -> None:
    rep0 = ReplicaState(config=ReplicaConfig(kbt=2.5, bias_scale=1.0), path=_make_path())
    rep1 = ReplicaState(config=ReplicaConfig(kbt=2.5, bias_scale=1.0), path=_make_path())
    ckpt = build_bias_graph_checkpoint([rep0, rep1])
    groups = group_of_replica_from_bias_graph(ckpt)
    assert groups[0] != groups[1]
    assert groups[0] < 0 and groups[1] < 0


def test_expanded_score_pt_bias_shared_across_ladder_roundtrips() -> None:
    """The score-PT expanded bias is not wrapped in ScaledExploreBias (its
    campaigns require bias_scale=1.0), so every rung's slot resolves the
    identical leaf node directly."""
    shared = TorchOPESExpandedScorePT(
        kbt=2.5, score_scales=[1.0, 0.9], noise_scales=[1.0, 1.0], observation_steps=1,
    )
    shared.update_from_path_sums(
        PathStatSums(eps_quadratic=0.0, linear=1.0, quadratic=2.0, noise_dof=0.0),
        mc_step=1,
    )
    rep0 = ReplicaState(config=ReplicaConfig(kbt=2.5), path=_make_path(), explore_bias=shared)
    rep1 = ReplicaState(config=ReplicaConfig(kbt=2.5), path=_make_path(), explore_bias=shared)

    ckpt = build_bias_graph_checkpoint([rep0, rep1])
    nodes = [n for n in ckpt.nodes.values() if n.node_type == "TorchOPESExpandedScorePT"]
    assert len(nodes) == 1

    built = restore_bias_graph_checkpoint(ckpt, device="cpu")
    replicas = [
        ReplicaState(config=rep0.config, path=rep0.path),
        ReplicaState(config=rep1.config, path=rep1.path),
    ]
    attach_bias_graph_to_replicas(replicas, ckpt, built)

    restored = replicas[0].explore_bias
    assert restored is replicas[1].explore_bias
    assert isinstance(restored, TorchOPESExpandedScorePT)
    assert restored.initialized
    assert torch.equal(restored.delta_f, shared.delta_f)


def test_opes_is_first_step_roundtrip() -> None:
    bias = TorchOPESBias(ndim=1, kbt=2.5, barrier=5.0, explore=True, device="cpu")
    bias._is_first_step = False
    bias._last_committed_cv = torch.tensor([1.2], dtype=torch.float64)
    state = bias.state_dict()
    restored = TorchOPESBias.from_state_dict(state, device="cpu")
    assert restored._is_first_step is False
    assert restored._last_committed_cv is not None
    assert float(restored._last_committed_cv.item()) == 1.2
