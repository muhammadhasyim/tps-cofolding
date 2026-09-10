"""Composite OPES MultiCV: MW invariant, progressive schedule, stacks."""

from __future__ import annotations

import pytest
import torch

from tps_cofolding.evaluation.tps.particle_gibbs import _v_kbt_rows
from tps_cofolding.evaluation.tps.replica_config import ReplicaConfig, ReplicaExchangeConfig
from tps_cofolding.evaluation.tps.replica_exchange import (
    _deposit_after_csmc_cohorts,
    can_batch_cross_replica_shoots,
    init_oneopes_state,
)
from tps_cofolding.evaluation.tps.studies.oneopes import (
    MW_MODE,
    resolve_aux_cv_indices,
    validate_composite_multicv_groups,
)
from tps_cofolding.physics.bias.composite_kernel_expanded import CompositeOpesBias
from tps_cofolding.physics.bias.opes_gpu import TorchOPESBias
from tps_cofolding.physics.bias.plumed_composite import multicv_aux_count_for_replica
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


def test_csmc_log_g_includes_aux_delta_v() -> None:
    def _cv_fn(coords: torch.Tensor) -> torch.Tensor:
        n = int(coords.shape[0])
        return torch.zeros(n, 6)

    out = _v_kbt_rows(
        [None],
        torch.zeros(2, 1, 3),
        _cv_fn,
        n_particles=2,
        auxiliary_biases=[[_ConstAux()]],
    )
    assert torch.allclose(out, torch.full((2,), 2.0, dtype=torch.float64))


def test_v_kbt_slices_wide_dump_cv_to_leading_kernel() -> None:
    """cSMC V after the first deposits: dump CV is 6-D, leading OPES is 2-D.

    Empty banks skip KDE (rounds 1–2). A populated 2-D bank plus the full
    dump vector is the MultiCV crash: ``(P, 6) - (K, 2)``.
    """
    kernel = TorchOPESBias(
        ndim=2,
        kbt=1.0,
        barrier=5.0,
        biasfactor=10.0,
        fixed_sigma=0.4,
        device="cpu",
        pace=1,
    )
    for i in range(5):
        center = torch.tensor([0.15 * i, 0.1], dtype=torch.float64)
        kernel._add_kernel(center, torch.full((2,), 0.4, dtype=torch.float64), 1.0)
    kernel._sync_has_kernels()
    assert kernel.n_kernels > 0
    bias = CompositeOpesBias(
        kernel=kernel,
        multithermal=None,
        cv_names=("a", "b"),
        score_scale=1.0,
        noise_scale=1.0,
    )

    def _wide_cv(coords: torch.Tensor) -> torch.Tensor:
        n = int(coords.shape[0])
        out = torch.zeros(n, 6, dtype=torch.float64)
        out[:, 0] = 0.3
        out[:, 1] = 0.1
        return out

    out = _v_kbt_rows(
        [bias],
        torch.zeros(2, 1, 3),
        _wide_cv,
        n_particles=2,
    )
    assert tuple(out.shape) == (2,)
    assert bool(torch.isfinite(out).all())


def test_deposit_after_csmc_updates_aux() -> None:
    kernel = LoopFakeKernel()
    aux = _ConstAux()
    state = init_oneopes_state(
        kernel,
        _terminal_x_cv,
        (ReplicaConfig(kbt=1.0), ReplicaConfig(kbt=1.0)),
        explore_biases=(MockBias(scale=0.1), MockBias(scale=0.2)),
    )
    committed = torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    state.replicas[1].auxiliary_biases = (aux,)
    state.replicas[1].cv_committed = committed
    _deposit_after_csmc_cohorts(
        state,
        shooting_biases=[rep.explore_bias for rep in state.replicas],
        batched_slots=set(range(len(state.replicas))),
        mc_step=7,
        leading_ndim=2,
        cv_fn=_terminal_x_cv,
    )
    assert len(aux.updates) == 1
    got_cv, got_step = aux.updates[0]
    assert got_step == 7
    assert torch.equal(torch.as_tensor(got_cv), committed)
