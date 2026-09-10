"""Checkpoint and introspection for :class:`CompositeOneOPESBias`."""

from __future__ import annotations

import torch

from tps_cofolding.physics.bias.composite_kernel_expanded import CompositeOneOPESBias
from tps_cofolding.physics.bias.introspection import (
    as_composite_kernel_expanded_bias,
    as_composite_oneopes_bias,
    as_expanded_score_pt_bias,
    as_torch_opes_bias,
)
from tps_cofolding.physics.bias.opes_expanded_gpu import TorchOPESExpanded
from tps_cofolding.physics.bias.opes_gpu import TorchOPESBias

_KBT = 2.4943398


def _kernel(*, explore: bool = True) -> TorchOPESBias:
    return TorchOPESBias(
        ndim=2,
        kbt=_KBT,
        barrier=50.0,
        biasfactor=50.0 if explore else 10.0,
        pace=1,
        explore=explore,
        fixed_sigma=[0.05, 0.02],
        device="cpu",
    )


def _composite(*, explore: bool = True) -> CompositeOneOPESBias:
    mt = TorchOPESExpanded(
        kbt=_KBT,
        temp_max=400.0,
        pace=1,
        observation_steps=1,
        device="cpu",
    )
    mt.update(2.0, 1)
    return CompositeOneOPESBias(
        kernel=_kernel(explore=explore),
        multithermal=mt,
        cv_names=("ligand_rmsd", "ligand_pocket_dist"),
        score_scale=0.7,
        noise_scale=1.0,
    )


def test_introspection_unwraps_composite() -> None:
    comp = _composite()
    assert as_composite_oneopes_bias(comp) is comp
    assert as_composite_kernel_expanded_bias(comp) is comp
    assert as_expanded_score_pt_bias(comp) is None
    assert as_torch_opes_bias(comp) is comp.kernel


def test_state_dict_round_trip() -> None:
    comp = _composite()
    restored = CompositeOneOPESBias.from_state_dict(comp.state_dict(), device="cpu")
    assert restored.score_scale == comp.score_scale
    assert restored.multithermal is not None
    assert restored.kernel.n_kernels == comp.kernel.n_kernels


def test_bias_graph_checkpoint_dedups_composite_leaves() -> None:
    from tps_cofolding.evaluation.tps.kernel import TPSPath
    from tps_cofolding.evaluation.tps.replica_exchange import ReplicaState
    from tps_cofolding.evaluation.tps.replica_config import ReplicaConfig
    from tps_cofolding.physics.bias.checkpoint import (
        attach_bias_graph_to_replicas,
        build_bias_graph_checkpoint,
        restore_bias_graph_checkpoint,
    )

    path = TPSPath(
        trajectory=torch.zeros(3, 1, 1, 3),
        sigmas=torch.ones(3),
    )
    comp = _composite()
    replicas = [
        ReplicaState(config=ReplicaConfig(kbt=_KBT), path=path, explore_bias=comp),
        ReplicaState(config=ReplicaConfig(kbt=_KBT), path=path, explore_bias=comp),
    ]
    ckpt = build_bias_graph_checkpoint(replicas)
    node_types = {rec.node_type for rec in ckpt.nodes.values()}
    assert "CompositeOpesBias" in node_types
    assert "TorchOPESBias" in node_types
    assert "TorchOPESExpanded" in node_types
    built = restore_bias_graph_checkpoint(ckpt, device="cpu")
    attach_bias_graph_to_replicas(replicas, ckpt, built)
    assert replicas[0].explore_bias is replicas[1].explore_bias
