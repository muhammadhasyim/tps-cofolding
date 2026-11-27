"""Composite OPES MultiCV: MW invariant, progressive schedule, stacks."""

from __future__ import annotations

import pytest

from tps_cofolding.campaign.replicas import MW_MODE, ReplicaConfig, ReplicaExchangeConfig
from tps_cofolding.tps.local_moves import can_batch_cross_replica_shoots
from tps_cofolding.tps.runner import init_oneopes_state
from tps_cofolding.campaign.bias_stacks import multicv_aux_count_for_replica
from tps_cofolding.campaign.schema import resolve_aux_cv_indices
from tps_cofolding.campaign.validation import validate_composite_multicv_groups
from tests.test_replica_exchange import MockBias
from tests.test_tps_loop import LoopFakeKernel, _terminal_x_cv


def test_schedule_r0_zero_hot_rungs_full() -> None:
    assert multicv_aux_count_for_replica(0, 3) == 0
    assert multicv_aux_count_for_replica(1, 3) == 1
    assert multicv_aux_count_for_replica(2, 3) == 2
    assert multicv_aux_count_for_replica(3, 3) == 3
    assert multicv_aux_count_for_replica(138, 3) == 3


def test_mw_r0_with_aux_cvs_is_legal() -> None:
    cfg = ReplicaExchangeConfig(
        mode=MW_MODE,
        bias_sharing="per_group",
        replicas=(
            ReplicaConfig(kbt=2.5, score_scale=1.0, n_walkers=10),
            ReplicaConfig(kbt=2.5, score_scale=0.99, n_walkers=1),
            ReplicaConfig(kbt=2.5, score_scale=0.98, n_walkers=1),
            ReplicaConfig(kbt=2.5, score_scale=0.97, n_walkers=1),
        ),
    )
    validate_composite_multicv_groups(
        cfg,
        aux_cvs=("ligand_theta", "ligand_phi", "ligand_contacts"),
    )


def test_mw_group_with_walkers_and_aux_is_illegal() -> None:
    cfg = ReplicaExchangeConfig(
        mode=MW_MODE,
        bias_sharing="per_group",
        replicas=(
            ReplicaConfig(kbt=2.5, score_scale=1.0, n_walkers=10),
            ReplicaConfig(kbt=2.5, score_scale=0.99, n_walkers=4),
        ),
    )
    with pytest.raises(ValueError, match="n_walkers > 1"):
        validate_composite_multicv_groups(cfg, aux_cvs=("ligand_theta",))


def test_empty_aux_cvs_is_noop() -> None:
    cfg = ReplicaExchangeConfig(
        mode=MW_MODE,
        bias_sharing="per_group",
        replicas=(ReplicaConfig(kbt=2.5, score_scale=1.0, n_walkers=10),),
    )
    validate_composite_multicv_groups(cfg, aux_cvs=())


def test_resolve_aux_cv_indices_uses_dump_order() -> None:
    stored = (
        "ligand_rmsd",
        "ligand_pocket_dist",
        "ligand_contacts",
        "rmsd_to_bound",
        "ligand_theta",
        "ligand_phi",
    )
    assert resolve_aux_cv_indices(
        ("ligand_theta", "ligand_phi", "ligand_contacts"),
        stored,
    ) == (4, 5, 2)


class _ConstAux:
    kbt = 2.0

    def __init__(self) -> None:
        self.updates: list[tuple[object, int]] = []

    def evaluate(self, cv: object) -> float:
        del cv
        return 4.0

    def update(self, cv: object, mc_step: int) -> None:
        self.updates.append((cv, int(mc_step)))


def test_cross_replica_batch_allows_hot_aux() -> None:
    kernel = LoopFakeKernel()
    state = init_oneopes_state(
        kernel,
        _terminal_x_cv,
        (ReplicaConfig(kbt=1.0), ReplicaConfig(kbt=1.0)),
        explore_biases=(MockBias(scale=0.1), MockBias(scale=0.2)),
    )
    state.replicas[1].auxiliary_biases = (MockBias(scale=0.0),)
    assert can_batch_cross_replica_shoots(state) is True


