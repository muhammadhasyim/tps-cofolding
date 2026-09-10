"""Unit tests for paper-faithful :class:`CompositeOneOPESBias`."""

from __future__ import annotations

import pytest
import torch

from tps_cofolding.physics.bias.composite_kernel_expanded import CompositeOneOPESBias
from tps_cofolding.physics.bias.factory import build_bias
from tps_cofolding.physics.bias.introspection import (
    as_composite_oneopes_bias,
    as_torch_opes_bias,
)
from tps_cofolding.physics.bias.opes_expanded_gpu import TorchOPESExpanded
from tps_cofolding.physics.bias.opes_gpu import TorchOPESBias
from tps_cofolding.physics.tilt import PathStatSums, joint_tempering_log_weight_from_sums

_KBT = 2.4943398


def _sums(
    eps: float = 1.0,
    linear: float = 0.1,
    quad: float = 0.2,
    dof: float = 10.0,
) -> PathStatSums:
    return PathStatSums(
        eps_quadratic=eps,
        linear=linear,
        quadratic=quad,
        noise_dof=dof,
    )


def _kernel() -> TorchOPESBias:
    return TorchOPESBias(
        ndim=2,
        kbt=_KBT,
        barrier=50.0,
        biasfactor=50.0,
        pace=1,
        explore=True,
        fixed_sigma=[0.05, 0.02],
        device="cpu",
    )


def _multithermal(*, observation_steps: int = 1) -> TorchOPESExpanded:
    return TorchOPESExpanded(
        kbt=_KBT,
        temp_max=400.0,
        pace=1,
        observation_steps=observation_steps,
        device="cpu",
    )


def _composite(
    *,
    multithermal: TorchOPESExpanded | None = None,
    score_scale: float = 0.7,
    noise_scale: float = 1.0,
) -> CompositeOneOPESBias:
    return CompositeOneOPESBias(
        kernel=_kernel(),
        multithermal=multithermal,
        cv_names=("ligand_rmsd", "ligand_pocket_dist"),
        score_scale=score_scale,
        noise_scale=noise_scale,
    )


def _surrogate(sums: PathStatSums, *, score_scale: float, noise_scale: float) -> float:
    return -float(
        joint_tempering_log_weight_from_sums(
            sums,
            score_scale=score_scale,
            noise_scale=noise_scale,
        ),
    )


def test_cold_replica_acceptance_is_kernel_only() -> None:
    bias = _composite(multithermal=None)
    cv_old = torch.tensor([0.5, 0.1], dtype=torch.float64)
    cv_new = torch.tensor([0.6, 0.12], dtype=torch.float64)
    sums_old = _sums()
    sums_new = _sums(linear=0.4)
    f_k = bias.kernel.compute_acceptance_factor(cv_old, cv_new)
    f_tot = bias.compute_acceptance_factor(
        cv_old, cv_new, sums_old=sums_old, sums_new=sums_new,
    )
    assert float(f_tot.item()) == pytest.approx(float(f_k.item()))


def test_uninitialized_multithermal_acceptance_is_kernel_only() -> None:
    mt = _multithermal(observation_steps=8)
    bias = _composite(multithermal=mt)
    assert not mt.initialized
    cv_old = torch.tensor([0.5, 0.1], dtype=torch.float64)
    cv_new = torch.tensor([0.6, 0.12], dtype=torch.float64)
    f_k = bias.kernel.compute_acceptance_factor(cv_old, cv_new)
    f_tot = bias.compute_acceptance_factor(
        cv_old, cv_new, sums_old=_sums(), sums_new=_sums(linear=0.4),
    )
    assert float(f_tot.item()) == pytest.approx(float(f_k.item()))


def test_initialized_acceptance_is_product_of_kernel_and_multithermal() -> None:
    mt = _multithermal(observation_steps=1)
    bias = _composite(multithermal=mt, score_scale=0.6)
    sums_init = _sums()
    bias.update(
        torch.tensor([0.5, 0.1], dtype=torch.float64),
        1,
        sums_committed=sums_init,
    )
    assert mt.initialized
    cv_old = torch.tensor([0.5, 0.1], dtype=torch.float64)
    cv_new = torch.tensor([0.62, 0.14], dtype=torch.float64)
    sums_old = _sums()
    sums_new = _sums(linear=0.45)
    f_k = bias.kernel.compute_acceptance_factor(cv_old, cv_new)
    u_old = _surrogate(sums_old, score_scale=0.6, noise_scale=1.0)
    u_new = _surrogate(sums_new, score_scale=0.6, noise_scale=1.0)
    f_mt = mt.compute_acceptance_factor(u_old, u_new)
    f_tot = bias.compute_acceptance_factor(
        cv_old, cv_new, sums_old=sums_old, sums_new=sums_new,
    )
    assert float(f_tot.item()) == pytest.approx(float(f_k.item()) * float(f_mt.item()))


def test_evaluate_adds_multithermal_on_path_weight_surrogate() -> None:
    mt = _multithermal(observation_steps=1)
    bias = _composite(multithermal=mt, score_scale=0.55)
    cv = torch.tensor([0.48, 0.09], dtype=torch.float64)
    sums = _sums(linear=0.3)
    bias.update(cv, 1, sums_committed=sums)
    v_k = float(bias.kernel.evaluate(cv).item())
    u = _surrogate(sums, score_scale=0.55, noise_scale=1.0)
    v_mt = float(mt.evaluate(u))
    assert bias.evaluate(cv, sums=sums) == pytest.approx(v_k + v_mt)


def test_update_deposits_kernel_and_multithermal() -> None:
    mt = _multithermal(observation_steps=1)
    bias = _composite(multithermal=mt)
    cv = torch.tensor([0.51, 0.11], dtype=torch.float64)
    n_k_before = bias.kernel.n_kernels
    bias.update(cv, 1, sums_committed=_sums())
    bias.update(cv, 2, sums_committed=_sums(linear=0.2))
    assert bias.kernel.n_kernels >= n_k_before
    assert mt.initialized
    assert mt._mc_step == 2


def test_state_dict_round_trip_keeps_multithermal() -> None:
    mt = _multithermal(observation_steps=1)
    bias = _composite(multithermal=mt, score_scale=0.8)
    cv = torch.tensor([0.5, 0.1], dtype=torch.float64)
    bias.update(cv, 1, sums_committed=_sums())
    restored = CompositeOneOPESBias.from_state_dict(
        bias.state_dict(),
        cv_names=bias.cv_names,
        device="cpu",
    )
    assert restored.kernel.n_kernels == bias.kernel.n_kernels
    assert restored.multithermal is not None
    assert restored.multithermal.initialized
    assert restored.score_scale == pytest.approx(0.8)


def test_factory_builds_composite_without_score_ladder() -> None:
    bias = build_bias(
        ("ligand_rmsd", "ligand_pocket_dist"),
        engine="torch",
        method="opes_composite_score_pt",
        kbt=_KBT,
        pace=1,
        params={
            "kernel_method": "opes_explore",
            "barrier": 50.0,
            "biasfactor": 50.0,
            "sigma": [0.05, 0.02],
            "multithermal_temp_max": 400.0,
            "observation_steps": 1,
            "score_scale": 0.7,
            "noise_scale": 1.0,
        },
        device="cpu",
    )
    inner = as_composite_oneopes_bias(bias)
    assert inner is not None
    assert inner.multithermal is not None
    assert inner.score_scale == pytest.approx(0.7)
    assert as_torch_opes_bias(bias) is inner.kernel


def test_bias_graph_checkpoint_stores_local_multithermal() -> None:
    from tps_cofolding.evaluation.tps.kernel import TPSPath
    from tps_cofolding.evaluation.tps.replica_config import ReplicaConfig
    from tps_cofolding.evaluation.tps.replica_exchange import ReplicaState
    from tps_cofolding.physics.bias.checkpoint import (
        attach_bias_graph_to_replicas,
        build_bias_graph_checkpoint,
        restore_bias_graph_checkpoint,
    )

    path = TPSPath(
        trajectory=torch.zeros(3, 1, 1, 3),
        sigmas=torch.ones(3),
    )
    cold = _composite(multithermal=None)
    hot = _composite(multithermal=_multithermal(observation_steps=1), score_scale=0.6)
    replicas = [
        ReplicaState(config=ReplicaConfig(kbt=_KBT), path=path, explore_bias=cold),
        ReplicaState(config=ReplicaConfig(kbt=_KBT), path=path, explore_bias=hot),
    ]
    ckpt = build_bias_graph_checkpoint(replicas)
    node_types = {rec.node_type for rec in ckpt.nodes.values()}
    assert "CompositeOpesBias" in node_types
    assert "TorchOPESExpanded" in node_types
    built = restore_bias_graph_checkpoint(ckpt, device="cpu")
    attach_bias_graph_to_replicas(replicas, ckpt, built)
    restored_cold = as_composite_oneopes_bias(replicas[0].explore_bias)
    restored_hot = as_composite_oneopes_bias(replicas[1].explore_bias)
    assert restored_cold is not None and restored_cold.multithermal is None
    assert restored_hot is not None and restored_hot.multithermal is not None
    assert restored_cold is not restored_hot
