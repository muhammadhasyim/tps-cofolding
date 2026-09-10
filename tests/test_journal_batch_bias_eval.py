"""``append_deposit_records`` must read ``V(s)/kBT`` with one batched call.

The per-walker loop used to call ``_explore_bias_kbt`` -> ``evaluate_bias_kbt``
-> ``TorchOPESBias.evaluate(cv).item()`` once per row, and index
``height_scales[i].item()`` once per row. Both are host syncs / GPU launches
that scale with the number of walkers in a deposit group (``R`` on the MW
ladder). ``evaluate_bias_kbt_batch`` already has a genuinely batched fast
path for :class:`TorchOPESBias` (``batch_evaluate``); these tests pin down
that ``append_deposit_records`` uses it once per call instead of looping.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from tps_cofolding.evaluation.tps.deposit_journal import (
    DepositRecord,
    _explore_bias_kbt,
    append_deposit_records,
)
from tps_cofolding.evaluation.tps.replica_config import ReplicaConfig
from tps_cofolding.evaluation.tps.replica_exchange import ReplicaState
from tps_cofolding.physics.bias.opes_gpu import TorchOPESBias


def _bias() -> TorchOPESBias:
    return TorchOPESBias(
        ndim=2,
        kbt=2.4943398,
        barrier=250.0,
        biasfactor=50.0,
        pace=1,
        fixed_sigma=[0.05, 0.02],
        explore=True,
        recursive_merge=False,
        deposit_weight_mode="path_weight",
        device="cpu",
        dtype=torch.float64,
    )


def _walkers(bias: TorchOPESBias, n: int) -> list[ReplicaState]:
    reps = []
    for i in range(n):
        cv = torch.tensor([0.05 * i, 0.02 * i], dtype=torch.float64)
        reps.append(
            ReplicaState(
                config=ReplicaConfig(kbt=2.5, score_scale=1.0, noise_scale=1.0),
                path=SimpleNamespace(stat_sums=lambda: None),
                cv_committed=cv,
                explore_bias=bias,
                group_idx=i,
                walker_idx=0,
            ),
        )
    return reps


def test_append_deposit_records_explore_bias_kbt_matches_stacked_scalar_evals() -> None:
    """A batched read must match the old per-row ``evaluate_bias_kbt`` loop."""
    bias = _bias()
    # Deposit a handful of kernels first so the bank is non-trivial.
    for i in range(5):
        bias.update(torch.tensor([0.1 * i, 0.05 * i], dtype=torch.float64), mc_step=i)

    reps = _walkers(bias, 8)
    expected = [_explore_bias_kbt(rep, leading_ndim=2) for rep in reps]

    journal: list[DepositRecord] = []
    append_deposit_records(
        journal,
        kept=reps,
        slots=list(range(len(reps))),
        mc_step=99,
        height_scales=None,
        leading_ndim=2,
        inner=bias,
    )
    assert len(journal) == 8
    got = [rec.explore_bias_kbt for rec in journal]
    assert got == pytest.approx(expected, rel=1e-10)


def test_append_deposit_records_calls_batch_evaluate_once_not_per_row() -> None:
    """``append_deposit_records`` must issue one ``batch_evaluate`` call for
    an ``R``-walker group, not ``R`` scalar ``evaluate`` calls."""
    bias = _bias()
    for i in range(3):
        bias.update(torch.tensor([0.1 * i, 0.05 * i], dtype=torch.float64), mc_step=i)

    reps = _walkers(bias, 6)

    batch_calls = 0
    scalar_calls = 0
    original_batch_evaluate = TorchOPESBias.batch_evaluate
    original_evaluate = TorchOPESBias.evaluate

    def counting_batch_evaluate(self: TorchOPESBias, cv_batch: torch.Tensor) -> torch.Tensor:
        nonlocal batch_calls
        batch_calls += 1
        return original_batch_evaluate(self, cv_batch)

    def counting_evaluate(self: TorchOPESBias, cv: object) -> torch.Tensor:
        nonlocal scalar_calls
        scalar_calls += 1
        return original_evaluate(self, cv)

    TorchOPESBias.batch_evaluate = counting_batch_evaluate  # type: ignore[method-assign]
    TorchOPESBias.evaluate = counting_evaluate  # type: ignore[method-assign]
    try:
        journal: list[DepositRecord] = []
        append_deposit_records(
            journal,
            kept=reps,
            slots=list(range(len(reps))),
            mc_step=99,
            height_scales=torch.rand(6, dtype=torch.float64),
            leading_ndim=2,
            inner=bias,
        )
    finally:
        TorchOPESBias.batch_evaluate = original_batch_evaluate  # type: ignore[method-assign]
        TorchOPESBias.evaluate = original_evaluate  # type: ignore[method-assign]

    assert len(journal) == 6
    assert batch_calls == 1
    assert scalar_calls == 0


def test_append_deposit_records_handles_missing_committed_cv() -> None:
    """A walker with ``cv_committed=None`` must record ``0.0`` without
    breaking the batch for the rest of the group."""
    bias = _bias()
    bias.update(torch.tensor([0.1, 0.05], dtype=torch.float64), mc_step=0)

    reps = _walkers(bias, 3)
    reps[1] = ReplicaState(
        config=ReplicaConfig(kbt=2.5, score_scale=1.0, noise_scale=1.0),
        path=SimpleNamespace(stat_sums=lambda: None),
        cv_committed=None,
        explore_bias=bias,
        group_idx=1,
        walker_idx=0,
    )
    expected = [_explore_bias_kbt(rep, leading_ndim=2) for rep in reps]

    journal: list[DepositRecord] = []
    append_deposit_records(
        journal,
        kept=reps,
        slots=list(range(len(reps))),
        mc_step=1,
        height_scales=None,
        leading_ndim=2,
        inner=bias,
    )
    got = [rec.explore_bias_kbt for rec in journal]
    assert got == pytest.approx(expected, rel=1e-10)
    assert got[1] == 0.0
