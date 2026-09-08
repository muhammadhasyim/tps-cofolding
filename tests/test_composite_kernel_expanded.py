"""Unit tests for :class:`CompositeKernelExpandedScorePT`."""

from __future__ import annotations

import pytest
import torch

from tps_cofolding.physics.bias.composite_kernel_expanded import (
    CompositeKernelExpandedScorePT,
)
from tps_cofolding.physics.bias.introspection import (
    as_composite_kernel_expanded_bias,
    as_expanded_score_pt_bias,
    as_torch_opes_bias,
)
from tps_cofolding.physics.bias.opes_expanded_score_pt import TorchOPESExpandedScorePT
from tps_cofolding.physics.bias.opes_gpu import TorchOPESBias
from tps_cofolding.physics.tilt import PathStatSums

_KBT = 2.4943398


def _sums(eps: float = 1.0, linear: float = 0.1, quad: float = 0.2, dof: float = 10.0) -> PathStatSums:
    return PathStatSums(
        eps_quadratic=eps,
        linear=linear,
        quadratic=quad,
        noise_dof=dof,
    )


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


def _expanded(*, n: int = 4) -> TorchOPESExpandedScorePT:
    gammas = [1.0 - 0.03 * i for i in range(n)]
    return TorchOPESExpandedScorePT(
        kbt=_KBT,
        score_scales=gammas,
        noise_scales=[1.0] * n,
        pace=1,
        observation_steps=1,
        device="cpu",
    )


def _composite(*, explore: bool = True) -> CompositeKernelExpandedScorePT:
    return CompositeKernelExpandedScorePT(
        kernel=_kernel(explore=explore),
        expanded=_expanded(),
        cv_names=("ligand_rmsd", "ligand_pocket_dist"),
    )


def test_batch_acceptance_slices_dump_cv_extras() -> None:
    """Batched shoot may pass dump extras; kernel half uses leading ndim only."""
    comp = _composite()
    cv_old = torch.randn(4, 6, dtype=torch.float64)
    cv_new = torch.randn(4, 6, dtype=torch.float64)
    cv_old[:, :2] = torch.tensor([[0.5, 0.1], [0.6, 0.12], [0.55, 0.11], [0.52, 0.09]])
    cv_new[:, :2] = torch.tensor([[0.51, 0.11], [0.59, 0.13], [0.54, 0.10], [0.53, 0.08]])
    sums_old = [_sums(), _sums(), _sums(), _sums()]
    sums_new = [_sums(linear=0.2), _sums(linear=0.3), _sums(linear=0.25), _sums(linear=0.15)]
    f_batch = comp.compute_acceptance_factor_from_path_sums_batch(
        cv_old, cv_new, sums_old, sums_new,
    )
    f_scalar = torch.stack(
        [
            comp.compute_acceptance_factor(
                cv_old[i, :2], cv_new[i, :2], sums_old=sums_old[i], sums_new=sums_new[i],
            )
            for i in range(4)
        ],
    )
    assert f_batch.shape == (4,)
    assert torch.allclose(f_batch, f_scalar)


def test_acceptance_is_product_of_halves() -> None:
    comp = _composite()
    cv_old = torch.tensor([0.5, 0.1], dtype=torch.float64)
    cv_new = torch.tensor([0.6, 0.12], dtype=torch.float64)
    sums_old = _sums()
    sums_new = _sums(linear=0.2)

    f_k = comp.kernel.compute_acceptance_factor(cv_old, cv_new)
    f_e = comp.expanded.compute_acceptance_factor_from_path_sums(sums_old, sums_new)
    f_tot = comp.compute_acceptance_factor(
        cv_old, cv_new, sums_old=sums_old, sums_new=sums_new,
    )
    assert float(f_tot.item()) == pytest.approx(float(f_k.item()) * float(f_e.item()))


def test_dual_update_calls_both_halves() -> None:
    comp = _composite()
    cv = torch.tensor([0.55, 0.11], dtype=torch.float64)
    sums = _sums()
    n_k_before = comp.kernel.n_kernels
    comp.update(cv, mc_step=1, sums_committed=sums)
    comp.update(cv, mc_step=2, sums_committed=sums)
    assert comp.kernel.n_kernels >= n_k_before
    assert comp.expanded._mc_step == 2


def test_update_batch_dual_path() -> None:
    comp = _composite()
    cv_batch = torch.stack(
        [
            torch.tensor([0.5, 0.1], dtype=torch.float64),
            torch.tensor([0.6, 0.12], dtype=torch.float64),
        ],
    )
    sums_batch = [_sums(), _sums(linear=0.3)]
    comp.update_batch(cv_batch, mc_step=2, sums_batch=sums_batch)
    assert comp.kernel.counter >= 1
    assert comp.expanded._mc_step >= 1


def test_state_dict_round_trip() -> None:
    comp = _composite()
    cv = torch.tensor([0.5, 0.1], dtype=torch.float64)
    comp.update(cv, mc_step=1, sums_committed=_sums())
    state = comp.state_dict()
    restored = CompositeKernelExpandedScorePT.from_state_dict(
        state,
        cv_names=comp.cv_names,
        device="cpu",
    )
    assert restored.kernel.n_kernels == comp.kernel.n_kernels
    assert restored.expanded.counter == comp.expanded.counter


def test_introspection_unwraps_composite() -> None:
    comp = _composite()
    assert as_composite_kernel_expanded_bias(comp) is comp
    assert as_expanded_score_pt_bias(comp) is comp.expanded
    assert as_torch_opes_bias(comp) is comp.kernel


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
    assert "CompositeKernelExpandedScorePT" in node_types
    assert "TorchOPESBias" in node_types
    assert "TorchOPESExpandedScorePT" in node_types
    built = restore_bias_graph_checkpoint(ckpt, device="cpu")
    attach_bias_graph_to_replicas(replicas, ckpt, built)
    assert replicas[0].explore_bias is replicas[1].explore_bias
