"""Deposit wiring for :class:`CompositeOneOPESBias`."""

from __future__ import annotations

from types import SimpleNamespace

import torch

from tps_cofolding.evaluation.tps.deposit_journal import (
    DepositRecord,
    MultithermalObservationRecord,
)
from tps_cofolding.evaluation.tps.replica_config import ReplicaConfig
from tps_cofolding.evaluation.tps.replica_exchange import (
    ReplicaState,
    _deposit_by_bias_group,
    _deposit_one_bucket,
)
from tps_cofolding.physics.bias.composite_kernel_expanded import CompositeOneOPESBias
from tps_cofolding.physics.bias.opes_expanded_gpu import TorchOPESExpanded
from tps_cofolding.physics.bias.opes_gpu import TorchOPESBias
from tps_cofolding.physics.tilt import PathStatSums

_KBT = 2.4943398


def _sums(*, linear: float = 0.1, quad: float = 0.2) -> PathStatSums:
    return PathStatSums(eps_quadratic=1.0, linear=linear, quadratic=quad, noise_dof=10.0)


def _composite(*, score_scale: float = 0.5) -> CompositeOneOPESBias:
    kernel = TorchOPESBias(
        ndim=2,
        kbt=_KBT,
        barrier=50.0,
        biasfactor=50.0,
        pace=1,
        explore=True,
        fixed_sigma=[0.05, 0.02],
        compression_threshold=0.0,
        device="cpu",
        num_walkers=2,
    )
    mt = TorchOPESExpanded(
        kbt=_KBT,
        temp_max=400.0,
        pace=1,
        observation_steps=1,
        device="cpu",
    )
    return CompositeOneOPESBias(
        kernel=kernel,
        multithermal=mt,
        cv_names=("ligand_rmsd", "ligand_pocket_dist"),
        score_scale=score_scale,
        noise_scale=1.0,
    )


def _replica(
    *,
    slot: int,
    bias: CompositeOneOPESBias,
    cv: tuple[float, float],
    sums: PathStatSums,
    score_scale: float,
) -> ReplicaState:
    cv_t = torch.tensor(cv, dtype=torch.float64)
    return ReplicaState(
        config=ReplicaConfig(kbt=_KBT, score_scale=score_scale),
        path=SimpleNamespace(stat_sums=lambda s=sums: s),
        explore_bias=bias,
        cv_committed=cv_t,
        group_idx=slot,
    )


def test_deposit_one_bucket_journals_both_halves() -> None:
    comp = _composite()
    cold = _sums()
    hot = _sums(linear=0.3, quad=0.4)
    replicas = [
        _replica(slot=0, bias=comp, cv=(0.5, 0.1), sums=cold, score_scale=0.5),
        _replica(slot=1, bias=comp, cv=(0.6, 0.12), sums=hot, score_scale=0.5),
    ]
    deposit_journal: list[DepositRecord] = []
    mt_journal: list[MultithermalObservationRecord] = []

    branch = _deposit_one_bucket(
        replicas,
        (0, 1),
        mc_step=2,
        leading_ndim=2,
        deposit_journal=deposit_journal,
        multithermal_journal=mt_journal,
    )

    assert branch == "vanilla"
    assert len(deposit_journal) == 2
    assert len(mt_journal) == 2
    assert deposit_journal[0].deposit_weight_branch == "vanilla"
    assert comp.kernel.counter >= 1
    assert mt_journal[0].u_surrogate != 0.0 or mt_journal[1].u_surrogate != 0.0


def test_path_weight_scales_kernel_only() -> None:
    comp = _composite()
    replicas = [
        _replica(slot=0, bias=comp, cv=(0.5, 0.1), sums=_sums(), score_scale=0.5),
        _replica(slot=1, bias=comp, cv=(0.6, 0.12), sums=_sums(linear=0.3), score_scale=0.5),
    ]
    deposit_journal: list[DepositRecord] = []

    _deposit_one_bucket(
        replicas,
        (0, 1),
        mc_step=2,
        leading_ndim=2,
        deposit_weight_mode="path_weight",
        deposit_journal=deposit_journal,
        multithermal_journal=[],
    )

    assert any(rec.height_scale_live is not None for rec in deposit_journal)
    assert any(rec.deposit_weight_branch == "path_weight" for rec in deposit_journal)


def test_deposit_by_bias_group_shared_composite() -> None:
    comp = _composite()
    replicas = [
        _replica(slot=0, bias=comp, cv=(0.5, 0.1), sums=_sums(), score_scale=0.5),
        _replica(slot=1, bias=comp, cv=(0.6, 0.12), sums=_sums(linear=0.3), score_scale=0.5),
    ]
    mt_journal: list[MultithermalObservationRecord] = []

    branch = _deposit_by_bias_group(
        replicas,
        mc_step=2,
        leading_ndim=2,
        multithermal_journal=mt_journal,
    )

    assert branch == "vanilla"
    assert len(mt_journal) == 2
