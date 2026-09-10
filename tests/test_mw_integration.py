"""Estimator, deposit, stationarity, and resume behaviour of ``replicas.mode: mw``.

The detailed-balance algebra lives in ``test_mw_detailed_balance``. What is
checked here is everything that has to agree with it downstream: that a
multi-walker rung is one MBAR state rather than several identical ones, that a
rung's walkers deposit into their shared bias exactly once per round, that a
swap-only chain on a toy target really is stationary, and that a resume refuses
a changed walker layout.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from tps_cofolding.evaluation.tps.kernel import TPSPath
from tps_cofolding.evaluation.tps.mbar_states import build_reduced_potential_matrix
from tps_cofolding.evaluation.tps.oneopes_checkpoint import (
    CheckpointError,
    CheckpointRuntime,
    CompatibilitySpec,
    OneOPESCheckpointManager,
    restore_run_state_from_checkpoint,
)
from tps_cofolding.evaluation.tps.oneopes_fes import ReplicaCVSample
from tps_cofolding.evaluation.tps.replica_config import (
    MW_MODE,
    ReplicaConfig,
    expand_mw_slots,
    mw_group_sizes,
    mw_slot_group_indices,
    replica_configs_from_campaign,
    resolved_replica_ladder,
    validate_mw_config,
)
from tps_cofolding.evaluation.tps.replica_exchange import (
    OneOPESRunState,
    ReplicaState,
    _deposit_by_bias_group,
    advance_oneopes_round,
    attempt_replica_swaps_batched,
    batched_deposit_slots,
    deposit_bias_buckets,
    init_oneopes_state,
    run_oneopes,
)
from tps_cofolding.paths import repo_root
from tps_cofolding.physics.bias.opes_gpu import TorchOPESBias
from tps_cofolding.utils.random_seeds import seed_rank
from tps_cofolding.utils.rng_state import restore_rng

from scripts.generate_stochastic_heun_dense_yamls import (
    derive_mw_campaign,
    derive_tube_mw_exchange_test_campaign,
    load_dense_campaign,
)
from tests.test_replica_exchange import MockBias
from tests.test_tps_loop import LoopFakeKernel, _always_reactive, _terminal_x_cv

KBT = 2.5


def _mw_block(
    group_sizes: tuple[int, ...],
    *,
    gammas: tuple[float, ...],
    bias_sharing: str | None = None,
) -> dict[str, object]:
    block: dict[str, object] = {
        "mode": MW_MODE,
        "exchange_interval": 1,
        "configs": [
            {"kbt": KBT, "score_scale": g, "n_walkers": n}
            for g, n in zip(gammas, group_sizes, strict=True)
        ],
    }
    if bias_sharing is not None:
        block["bias_sharing"] = bias_sharing
    return block


# --- config schema --------------------------------------------------------


def test_mw_yaml_block_parses_group_sizes_and_sharing() -> None:
    cfg = replica_configs_from_campaign(
        {"replicas": _mw_block((10, 1, 1), gammas=(1.0, 0.97, 0.94), bias_sharing="per_group")},
    )
    assert cfg.is_mw is True
    assert cfg.bias_sharing == "per_group"
    assert mw_group_sizes(cfg.replicas) == (10, 1, 1)
    assert cfg.n_slots == 12
    validate_mw_config(cfg)


def test_multi_walker_rungs_work_with_score_preset() -> None:
    cfg = replica_configs_from_campaign(
        {
            "replicas": {
                "mode": "score_tempering",
                "configs": [
                    {"kbt": KBT, "score_scale": 1.0, "n_walkers": 4},
                    {"kbt": KBT, "score_scale": 0.9},
                ],
            },
        },
    )
    assert cfg.preset == "score"
    assert cfg.has_multi_walkers
    assert cfg.is_mw
    assert cfg.n_slots == 5


def test_bias_sharing_works_with_score_preset() -> None:
    cfg = replica_configs_from_campaign(
        {
            "replicas": {
                "mode": "score_tempering",
                "bias_sharing": "global",
                "configs": [
                    {"kbt": KBT, "score_scale": 1.0},
                    {"kbt": KBT, "score_scale": 0.9},
                ],
            },
        },
    )
    assert cfg.preset == "score"
    assert cfg.bias_sharing == "global"


def test_mw_requires_an_untempered_group_zero() -> None:
    cfg = replica_configs_from_campaign(
        {"replicas": _mw_block((2, 1), gammas=(0.95, 1.0))},
    )
    with pytest.raises(ValueError, match="group 0 to be the untempered base"):
        validate_mw_config(cfg)


def test_bare_multiple_walker_opes_is_a_legal_mw_ladder() -> None:
    """One untempered group with many walkers is plain MW OPES, which mw subsumes."""
    cfg = replica_configs_from_campaign({"replicas": _mw_block((8,), gammas=(1.0,))})
    validate_mw_config(cfg)
    assert cfg.n_slots == 8


# --- shipped cell and its generator ---------------------------------------


def test_shipped_cryptic_mw_yaml_is_the_requested_10_plus_57_layout() -> None:
    campaign = yaml.safe_load(
        (
            repo_root() / "data" / "campaigns" / "studies" / "oneopes_cryptic_mw_r0x10.yaml"
        ).read_text(encoding="utf-8"),
    )
    cfg = replica_configs_from_campaign(campaign)
    validate_mw_config(cfg)
    assert mw_group_sizes(cfg.replicas) == (10,) + (1,) * 57
    assert cfg.n_slots == 67
    assert cfg.bias_sharing == "per_group"
    # Regrow pairs index slots, so MW rejects the block outright; the cell must
    # not carry one.
    assert cfg.regrow_exchange is None
    assert campaign["bias"]["params"]["deposit_weight_mode"] == "path_weight"
    assert "local_explore" not in campaign["bias"]["params"]
    assert campaign["study"]["fes"]["model_fes"]["tempering_mode"] == MW_MODE


def test_generator_keeps_staggered_regrow_on_mw_conversion() -> None:
    dense = {
        "name": "oneopes_cryptic_stochastic_heun_dense",
        "bias": {"params": {"local_explore": True}},
        "study": {"fes": {"model_fes": {"tempering_mode": "score_tempering"}}},
        "replicas": {
            "mode": "score_tempering",
            "exchange_interval": 1,
            "configs": [
                {"kbt": KBT, "score_scale": 1.0, "bias_scale": 1.0},
                {"kbt": KBT, "score_scale": 0.97, "bias_scale": 1.0},
            ],
            "regrow_exchange": {
                "mode": "guided",
                "interval": 1,
                "pair_schedule": "staggered_neighbor",
            },
        },
    }
    out = derive_mw_campaign(dense, system="cryptic", base_walkers=4)
    cfg = replica_configs_from_campaign(out)
    validate_mw_config(cfg)
    assert cfg.regrow_exchange is not None
    assert cfg.regrow_exchange.pair_schedule == "staggered_neighbor"


def test_generator_converts_a_score_ladder_into_walker_groups() -> None:
    dense = {
        "name": "oneopes_cryptic_stochastic_heun_dense",
        "bias": {"params": {"local_explore": True}},
        "study": {"fes": {"model_fes": {"tempering_mode": "score_tempering"}}},
        "replicas": {
            "mode": "score_tempering",
            "exchange_interval": 1,
            "configs": [
                {"kbt": KBT, "score_scale": 1.0, "bias_scale": 1.0},
                {"kbt": KBT, "score_scale": 0.97, "bias_scale": 1.0},
            ],
            "regrow_exchange": {
                "mode": "guided",
                "interval": 1,
                "pair_schedule": "fixed",
                "pairs": [[0, -1]],
            },
        },
    }
    out = derive_mw_campaign(dense, system="cryptic", base_walkers=4)
    cfg = replica_configs_from_campaign(out)
    validate_mw_config(cfg)
    assert mw_group_sizes(cfg.replicas) == (4, 1)
    assert cfg.regrow_exchange is None
    assert "local_explore" not in out["bias"]["params"]
    assert out["name"] == "oneopes_cryptic_mw_r0x4"
    # The γ ladder itself must survive the conversion untouched.
    assert [c["score_scale"] for c in out["replicas"]["configs"]] == [1.0, 0.97]


def test_tube_mw_generator_defaults_to_per_group_sharing() -> None:
    dense = load_dense_campaign(root=repo_root(), system="mek1")
    out = derive_tube_mw_exchange_test_campaign(dense, system="mek1", base_walkers=10)
    cfg = replica_configs_from_campaign(out)
    validate_mw_config(cfg)
    assert cfg.bias_sharing == "per_group"
    sizes = mw_group_sizes(cfg.replicas)
    assert sizes[0] == 10
    assert all(n == 1 for n in sizes[1:])


def test_generator_rejects_an_unknown_bias_sharing() -> None:
    dense = {
        "replicas": {
            "mode": "score_tempering",
            "configs": [{"kbt": KBT, "score_scale": 1.0}],
        },
    }
    with pytest.raises(ValueError, match="bias_sharing"):
        derive_mw_campaign(dense, system="cryptic", bias_sharing="per_walker")


# --- MBAR state bookkeeping ----------------------------------------------


def test_resolved_ladder_has_one_entry_per_group_not_per_walker() -> None:
    """The requested 10 + 57 layout is 58 MBAR states, not 67."""
    gammas = (1.0,) + tuple(round(1.0 - 0.0026 * i, 6) for i in range(1, 58))
    sizes = (10,) + (1,) * 57
    cfg = replica_configs_from_campaign({"replicas": _mw_block(sizes, gammas=gammas)})
    validate_mw_config(cfg)
    assert cfg.n_slots == 67

    ladder = resolved_replica_ladder(cfg.replicas, mode=MW_MODE)
    assert len(ladder) == 58
    assert [int(e["replica_idx"]) for e in ladder] == list(range(58))
    assert int(ladder[0]["n_walkers"]) == 10
    assert {int(e["n_walkers"]) for e in ladder[1:]} == {1}
    # A slot-level ladder would be the degenerate reading the group one avoids.
    assert len(resolved_replica_ladder(expand_mw_slots(cfg.replicas), mode=MW_MODE)) == 67


def _sample(replica_idx: int, walker_idx: int, step: int, seed: int) -> ReplicaCVSample:
    rng = np.random.default_rng(seed)
    return ReplicaCVSample(
        replica_idx=replica_idx,
        walker_idx=walker_idx,
        mc_step=step,
        cv=(float(rng.normal()),),
        explore_bias_kbt=0.0,
        path_eps_quadratic=float(rng.normal()),
        path_score_linear=float(rng.normal()),
        path_score_quadratic=abs(float(rng.normal())),
        path_noise_dof=6.0,
        tempering_mode=MW_MODE,
    )


def _rung(replica_idx: int, gamma: float) -> dict[str, float]:
    return {
        "replica_idx": replica_idx,
        "gamma": gamma,
        "c": 1.0,
        "bias_scale": 1.0,
    }


def test_group_walkers_accumulate_into_one_mbar_state() -> None:
    n_steps, n_base_walkers = 25, 3
    rows: list[ReplicaCVSample] = []
    seed = 0
    for step in range(n_steps):
        for w in range(n_base_walkers):
            rows.append(_sample(0, w, step, seed))
            seed += 1
        for g in (1, 2):
            rows.append(_sample(g, 0, step, seed))
            seed += 1

    states = build_reduced_potential_matrix(
        rows, ladder=[_rung(0, 1.0), _rung(1, 0.95), _rung(2, 0.9)],
    )
    assert states.u_kn.shape == (3, len(rows))
    assert states.replica_of_state == (0, 1, 2)
    np.testing.assert_array_equal(
        states.n_k, [n_steps * n_base_walkers, n_steps, n_steps],
    )
    assert int(states.n_k[0]) == n_base_walkers * int(states.n_k[1])


def _n_distinct_rows(u_kn: np.ndarray) -> int:
    return len({tuple(row) for row in np.asarray(u_kn)})


def test_labelling_walkers_as_states_would_duplicate_rows() -> None:
    """Why replica_idx must stay a rung, not a walker.

    Two states with identical reduced potentials enter the MBAR objective only
    through their pooled weight, so their free energies are not separately
    identified and the solve is singular along that direction. Pooling them onto
    the one rung they really are removes the redundancy without discarding a
    single sample.
    """
    rows: list[ReplicaCVSample] = []
    for g in (0, 1, 2):
        rows += [_sample(g, 0, step, 100 * g + step) for step in range(6)]

    # Rungs 1 and 2 carry the same target, which is what splitting one
    # multi-walker rung into per-walker states produces.
    degenerate = build_reduced_potential_matrix(
        rows, ladder=[_rung(0, 1.0), _rung(1, 0.9), _rung(2, 0.9)],
    )
    np.testing.assert_allclose(degenerate.u_kn[1], degenerate.u_kn[2], atol=0.0)
    assert degenerate.u_kn.shape[0] == 3
    assert _n_distinct_rows(degenerate.u_kn) == 2

    pooled_rows = [
        ReplicaCVSample(**{**row.__dict__, "replica_idx": min(row.replica_idx, 1)})
        for row in rows
    ]
    pooled = build_reduced_potential_matrix(
        pooled_rows, ladder=[_rung(0, 1.0), _rung(1, 0.9)],
    )
    assert pooled.u_kn.shape[0] == 2
    assert _n_distinct_rows(pooled.u_kn) == 2
    np.testing.assert_array_equal(pooled.n_k, [6, 12])


# --- deposit grouping ----------------------------------------------------


def _slot_path(x: float) -> TPSPath:
    traj = torch.zeros(3, 1, 1, 3)
    traj[-1, 0, 0, 0] = float(x)
    return TPSPath(trajectory=traj, sigmas=torch.linspace(1.0, 0.1, 3))


def _bucketed_replicas(
    group_sizes: tuple[int, ...],
) -> tuple[list[ReplicaState], list[MockBias]]:
    biases = [MockBias(scale=0.1 * (g + 1)) for g in range(len(group_sizes))]
    replicas: list[ReplicaState] = []
    slot = 0
    for g, n in enumerate(group_sizes):
        for w in range(n):
            replicas.append(
                ReplicaState(
                    config=ReplicaConfig(kbt=KBT, tempering_mode=MW_MODE),
                    path=_slot_path(0.2 * slot),
                    cv_committed=torch.tensor([0.2 * slot]),
                    explore_bias=biases[g],
                    group_idx=g,
                    walker_idx=w,
                ),
            )
            slot += 1
    return replicas, biases


def test_deposit_buckets_follow_the_bias_object_not_the_rung() -> None:
    replicas, _ = _bucketed_replicas((10, 1, 1))
    assert deposit_bias_buckets(replicas) == (tuple(range(10)), (10,), (11,))
    assert batched_deposit_slots(replicas) == frozenset(range(10))


def test_base_group_deposits_once_with_every_walker_hot_rungs_untouched() -> None:
    replicas, biases = _bucketed_replicas((10, 1, 1))
    _deposit_by_bias_group(replicas, mc_step=7, leading_ndim=1)
    assert len(biases[0].batch_updates or []) == 1
    rows, step = biases[0].batch_updates[0]
    assert rows.shape[0] == 10
    assert step == 7
    # Single-slot buckets stay on the caller's per-slot update.
    assert not biases[1].batch_updates
    assert not biases[2].batch_updates


def test_globally_shared_bias_is_one_bucket_across_every_rung() -> None:
    shared = MockBias(scale=0.3)
    replicas, _ = _bucketed_replicas((3, 1, 1))
    for rep in replicas:
        rep.explore_bias = shared
    assert deposit_bias_buckets(replicas) == (tuple(range(5)),)
    _deposit_by_bias_group(replicas, mc_step=1, leading_ndim=1)
    assert len(shared.batch_updates or []) == 1
    assert shared.batch_updates[0][0].shape[0] == 5


def test_round_deposits_each_bias_exactly_once() -> None:
    """End to end: no walker deposits twice, and no hot rung is skipped."""
    kernel = LoopFakeKernel()
    biases = [MockBias(scale=0.1 * (g + 1)) for g in range(3)]
    slot_biases = [biases[0]] * 4 + [biases[1], biases[2]]
    state = init_oneopes_state(
        kernel,
        _terminal_x_cv,
        expand_mw_slots(
            (
                ReplicaConfig(kbt=KBT, tempering_mode=MW_MODE, n_walkers=4),
                ReplicaConfig(kbt=KBT, score_scale=0.95, tempering_mode=MW_MODE),
                ReplicaConfig(kbt=KBT, score_scale=0.9, tempering_mode=MW_MODE),
            ),
        ),
        explore_biases=slot_biases,
        slot_groups=(0, 0, 0, 0, 1, 2),
    )
    assert [rep.group_idx for rep in state.replicas] == [0, 0, 0, 0, 1, 2]
    assert [rep.walker_idx for rep in state.replicas] == [0, 1, 2, 3, 0, 0]

    n_rounds = 3
    for mc_step in range(1, n_rounds + 1):
        advance_oneopes_round(
            state,
            mc_step=mc_step,
            kernel=kernel,
            cv_fn=_terminal_x_cv,
            exchange_interval=0,
            reactivity_fn=_always_reactive,
            rng=random.Random(mc_step),
            collect_replica0_interval=1,
            evaluate_fn=lambda b, cv: b.evaluate(cv),
            tempering_mode=MW_MODE,
        )
    assert len(biases[0].batch_updates or []) == n_rounds
    assert all(rows.shape[0] == 4 for rows, _ in biases[0].batch_updates)
    assert len(biases[0].updates or []) == n_rounds * 4
    for hot in biases[1:]:
        assert not hot.batch_updates
        assert len(hot.updates or []) == n_rounds


def test_base_group_walkers_all_reach_the_replica0_stream() -> None:
    kernel = LoopFakeKernel()
    shared = MockBias(scale=0.1)
    state = init_oneopes_state(
        kernel,
        _terminal_x_cv,
        expand_mw_slots(
            (
                ReplicaConfig(kbt=KBT, tempering_mode=MW_MODE, n_walkers=3),
                ReplicaConfig(kbt=KBT, score_scale=0.9, tempering_mode=MW_MODE),
            ),
        ),
        explore_biases=[shared] * 3 + [MockBias(scale=0.2)],
        slot_groups=(0, 0, 0, 1),
    )
    for mc_step in (1, 2):
        advance_oneopes_round(
            state,
            mc_step=mc_step,
            kernel=kernel,
            cv_fn=_terminal_x_cv,
            exchange_interval=0,
            reactivity_fn=_always_reactive,
            rng=random.Random(mc_step),
            collect_replica0_interval=1,
            evaluate_fn=lambda b, cv: b.evaluate(cv),
            tempering_mode=MW_MODE,
        )
    assert len(state.replica0_samples) == 2 * 3
    assert [s.walker_idx for s in state.replica0_samples] == [0, 1, 2, 0, 1, 2]
    assert len(state.replica0_terminals) == 2 * 3
    # replica_idx on the all-rung stream is the rung, so it tops out at 1 not 3.
    assert {s.replica_idx for s in state.all_replica_samples} == {0, 1}
    assert sum(1 for s in state.all_replica_samples if s.replica_idx == 0) == 2 * 3


# --- toy stationarity ----------------------------------------------------


@dataclass
class _QuadraticBias:
    """``V(x) = kappa x^2 / 2``, so the rung's target is a centred Gaussian."""

    kappa: float

    def evaluate(self, cv: torch.Tensor | float) -> float:
        x = float(cv.reshape(-1)[0]) if isinstance(cv, torch.Tensor) else float(cv)
        return 0.5 * self.kappa * x * x


def _local_metropolis(
    replica: ReplicaState,
    rng: random.Random,
    *,
    step: float,
) -> None:
    """Random-walk Metropolis on the slot's own target. Correct in isolation."""
    bias = replica.explore_bias
    assert bias is not None
    x_old = float(replica.path.trajectory[-1, 0, 0, 0])
    x_new = x_old + rng.gauss(0.0, step)
    d_log = -(bias.evaluate(x_new) - bias.evaluate(x_old)) / KBT
    if d_log >= 0.0 or math.log(rng.random()) < d_log:
        replica.path = _slot_path(x_new)
        replica.cv_committed = torch.tensor([x_new])


def test_two_group_swap_sweep_leaves_the_base_marginal_analytic() -> None:
    """Local moves alone would give the right marginal; the swaps must not spoil it.

    Base rung target is ``N(0, kBT / kappa_0)`` with three exchangeable walkers,
    hot rung is the wider ``N(0, kBT / kappa_1)``. If the cross-rung swap were
    mis-normalised, hot-rung configurations would leak into the base marginal and
    inflate its variance.
    """
    kappa_base, kappa_hot = 1.0, 0.25
    n_base = 3
    biases = [_QuadraticBias(kappa_base), _QuadraticBias(kappa_hot)]
    replicas = [
        ReplicaState(
            config=ReplicaConfig(kbt=KBT, tempering_mode=MW_MODE),
            path=_slot_path(0.0),
            cv_committed=torch.tensor([0.0]),
            explore_bias=biases[0 if slot < n_base else 1],
            group_idx=0 if slot < n_base else 1,
            walker_idx=slot if slot < n_base else 0,
        )
        for slot in range(n_base + 1)
    ]

    rng = random.Random(20260823)
    base_samples: list[float] = []
    n_sweeps = 24000
    n_burn = 2000
    for sweep in range(n_sweeps):
        for replica in replicas:
            _local_metropolis(replica, rng, step=1.6)
        attempt_replica_swaps_batched(
            replicas,
            exchange_round=0,
            explore_bias=None,
            cv_fn=_terminal_x_cv,
            evaluate_fn=lambda b, cv: b.evaluate(cv),
            rng=rng,
        )
        if sweep >= n_burn:
            base_samples.extend(
                float(replicas[slot].path.trajectory[-1, 0, 0, 0])
                for slot in range(n_base)
            )

    arr = np.asarray(base_samples)
    assert float(arr.mean()) == pytest.approx(0.0, abs=0.06)
    assert float(arr.var()) == pytest.approx(KBT / kappa_base, rel=0.05)


def test_swaps_do_move_configurations_in_the_toy_chain() -> None:
    """Guard the stationarity test against passing because nothing ever swapped."""
    biases = [_QuadraticBias(1.0), _QuadraticBias(0.25)]
    replicas = [
        ReplicaState(
            config=ReplicaConfig(kbt=KBT, tempering_mode=MW_MODE),
            path=_slot_path(0.4 * slot),
            cv_committed=torch.tensor([0.4 * slot]),
            explore_bias=biases[0 if slot < 3 else 1],
            group_idx=0 if slot < 3 else 1,
            walker_idx=slot if slot < 3 else 0,
        )
        for slot in range(4)
    ]
    rng = random.Random(5)
    accepted = 0
    attempts = 0
    for _ in range(400):
        for replica in replicas:
            _local_metropolis(replica, rng, step=1.6)
        for _, acc, _ in attempt_replica_swaps_batched(
            replicas,
            exchange_round=0,
            explore_bias=None,
            cv_fn=_terminal_x_cv,
            evaluate_fn=lambda b, cv: b.evaluate(cv),
            rng=rng,
        ):
            attempts += 1
            accepted += int(acc)
    assert attempts == 400
    assert 0.2 < accepted / attempts < 1.0


# --- checkpoint resume ---------------------------------------------------


def _mw_compat(
    *,
    master_seed: int,
    mw_layout: tuple[int, ...],
    bias_sharing: str = "per_group",
) -> CompatibilitySpec:
    return CompatibilitySpec(
        oneopes_mode="oneopes",
        n_replicas=len(mw_layout),
        replica_configs=tuple(
            {"kbt": KBT, "bias_scale": 1.0, "n_walkers": n} for n in mw_layout
        ),
        exchange_interval=2,
        n_walkers_per_replica=1,
        master_seed=master_seed,
        world_size=1,
        collect_replica0_interval=1,
        shared_explore=False,
        leading_ndim=1,
        aux_cv_names=(),
        bias_engine="torch",
        leading_pace=1,
        replica_tempering_mode=MW_MODE,
        mw_layout=mw_layout,
        mw_bias_sharing=bias_sharing,
    )


def test_resume_refuses_a_changed_walker_layout() -> None:
    checkpoint = _mw_compat(master_seed=1, mw_layout=(3, 1, 1))
    runtime = _mw_compat(master_seed=1, mw_layout=(4, 1, 1))
    with pytest.raises(CheckpointError, match="mw_layout"):
        checkpoint.validate_against(runtime)


def test_resume_refuses_a_changed_bias_sharing() -> None:
    checkpoint = _mw_compat(master_seed=1, mw_layout=(3, 1, 1), bias_sharing="per_group")
    runtime = _mw_compat(master_seed=1, mw_layout=(3, 1, 1), bias_sharing="global")
    with pytest.raises(CheckpointError, match="mw_bias_sharing"):
        checkpoint.validate_against(runtime)


def test_mw_layout_round_trips_through_the_canonical_dict() -> None:
    spec = _mw_compat(master_seed=7, mw_layout=(10, 1, 1))
    restored = CompatibilitySpec.from_canonical_dict(spec.canonical_dict())
    assert restored.mw_layout == (10, 1, 1)
    assert restored.mw_bias_sharing == "per_group"
    restored.validate_against(spec)


def test_single_walker_modes_keep_an_absent_mw_layout() -> None:
    """An old checkpoint has no mw_layout key; a non-MW runtime must still match."""
    spec = CompatibilitySpec(
        oneopes_mode="oneopes",
        n_replicas=2,
        replica_configs=({"kbt": KBT}, {"kbt": KBT}),
        exchange_interval=1,
        n_walkers_per_replica=1,
        master_seed=3,
        world_size=1,
    )
    legacy = dict(spec.canonical_dict())
    legacy.pop("mw_layout")
    legacy.pop("mw_bias_sharing")
    legacy["replica_configs"] = [
        {k: v for k, v in cfg.items() if k != "n_walkers"}
        for cfg in legacy["replica_configs"]
    ]
    CompatibilitySpec.from_canonical_dict(legacy).validate_against(spec)


@dataclass
class _StatsFakeKernel:
    """Deterministic kernel that records the ``(L, Q)`` a score ladder swap needs.

    Row-dependent terminals matter: a kernel that put every replica at the same
    point would make the four-term bias expression vanish identically and the
    swap test vacuous.
    """

    n_steps: int = 4

    @property
    def device(self) -> torch.device:
        return torch.device("cpu")

    @staticmethod
    def _score_stats(n_steps: int, batch: int) -> tuple[torch.Tensor, torch.Tensor]:
        step = torch.arange(1, n_steps + 1, dtype=torch.float64).unsqueeze(1)
        row = torch.arange(batch, dtype=torch.float64).unsqueeze(0)
        linear = 0.15 * step + 0.07 * row
        quadratic = 0.4 + 0.1 * step + 0.05 * row
        if batch == 1:
            return linear.reshape(-1), quadratic.reshape(-1)
        return linear, quadratic

    def generate_path(
        self,
        *,
        batch_size: int = 1,
        score_scale: float = 1.0,
        noise_scale: float = 1.0,
    ) -> TPSPath:
        del score_scale, noise_scale
        length = self.n_steps
        base = torch.linspace(10.0, 0.1, length + 1).view(length + 1, 1, 1, 1)
        traj = base.expand(length + 1, batch_size, 2, 3).clone()
        traj[-1, :, 0, 0] = 1.0 + 0.31 * torch.arange(batch_size, dtype=traj.dtype)
        linear, quadratic = self._score_stats(length, batch_size)
        return TPSPath(
            trajectory=traj,
            sigmas=torch.linspace(10.0, 0.1, length + 1),
            step_score_linear=linear,
            step_score_quadratic=quadratic,
        )

    def generate_suffix(
        self,
        x_k: torch.Tensor,
        start_step: int,
        *,
        batch_size: int | None = None,
        score_scale: float | torch.Tensor = 1.0,
        noise_scale: float | torch.Tensor = 1.0,
    ) -> TPSPath:
        del batch_size, score_scale, noise_scale
        n_suffix = self.n_steps - int(start_step)
        batch = int(x_k.shape[0])
        offsets = 0.31 * torch.arange(batch, dtype=x_k.dtype)
        frames = [x_k.unsqueeze(0)]
        for j in range(n_suffix):
            frame = x_k.clone()
            frame[..., 0, 0] = float(int(start_step) + j + 1) + offsets
            frames.append(frame.unsqueeze(0))
        linear, quadratic = self._score_stats(max(n_suffix, 0), batch)
        return TPSPath(
            trajectory=torch.cat(frames, dim=0),
            sigmas=torch.linspace(5.0, 0.1, n_suffix + 1),
            step_score_linear=linear,
            step_score_quadratic=quadratic,
        )


def _mw_opes_stack(group_sizes: tuple[int, ...]) -> list[TorchOPESBias]:
    """One OPES per group, repeated across the group's walkers.

    ``num_walkers`` is the group's own slot count: OPES advances its counter by
    that many per deposit, so passing the whole ladder would misnormalise Zed.
    """
    per_group = [
        TorchOPESBias(
            ndim=1,
            kbt=KBT,
            barrier=5.0,
            biasfactor=10.0,
            pace=1,
            explore=True,
            fixed_sigma=0.1,
            num_walkers=int(n),
            device="cpu",
        )
        for n in group_sizes
    ]
    stack: list[TorchOPESBias] = []
    for bias, n in zip(per_group, group_sizes, strict=True):
        stack.extend([bias] * int(n))
    return stack


def test_mw_split_run_matches_an_uninterrupted_run(tmp_path: Path) -> None:
    """N + M in one go equals N, checkpoint, restore, M with a 3-walker base rung."""
    master_seed = 515151
    rank_seed = seed_rank(master_seed, 0)
    n1, n2 = 5, 4
    group_sizes = (3, 1, 1)
    groups = (
        ReplicaConfig(kbt=KBT, score_scale=1.0, tempering_mode=MW_MODE, n_walkers=3),
        ReplicaConfig(kbt=KBT, score_scale=0.95, tempering_mode=MW_MODE),
        ReplicaConfig(kbt=KBT, score_scale=0.9, tempering_mode=MW_MODE),
    )
    slot_configs = expand_mw_slots(groups)
    slot_groups = mw_slot_group_indices(groups)
    kernel = _StatsFakeKernel()

    def segment(
        *,
        explore_biases: list[TorchOPESBias],
        n_rounds: int,
        rng: random.Random,
        initial_state: OneOPESRunState | None = None,
    ):
        return run_oneopes(
            kernel,
            _terminal_x_cv,
            slot_configs,
            n_rounds,
            exchange_interval=2,
            explore_biases=explore_biases,
            rng=rng,
            collect_replica0_interval=1,
            initial_state=initial_state,
            slot_groups=slot_groups,
            tempering_mode=MW_MODE,
        )

    rng_full = random.Random(rank_seed)
    full = segment(
        explore_biases=_mw_opes_stack(group_sizes), n_rounds=n1 + n2, rng=rng_full,
    )
    # Guard the equivalence claim against a run where nothing happened.
    exchanges = [s for s in full.stats if s.get("move") == "exchange"]
    assert exchanges
    assert any(s["accepted"] for s in exchanges)
    assert any(float(s["log_ratio"]) != 0.0 for s in exchanges)
    assert full.progress.n_shoot_accepted > 0

    rng_split = random.Random(rank_seed)
    first = segment(
        explore_biases=_mw_opes_stack(group_sizes), n_rounds=n1, rng=rng_split,
    )

    manager = OneOPESCheckpointManager(
        tmp_path,
        compatibility=_mw_compat(master_seed=master_seed, mw_layout=group_sizes),
        keep_last=3,
    )
    manager.save_generation(
        OneOPESRunState(
            replicas=list(first.replicas),
            completed_round=n1,
            exchange_round=sum(1 for step in range(1, n1 + 1) if step % 2 == 0),
            replica0_terminals=list(first.replica0_terminals),
            replica0_samples=list(first.replica0_samples),
            all_replica_samples=list(first.all_replica_samples),
            progress=first.progress,
            event_stats=None,
        ),
        CheckpointRuntime(
            driver_rng=rng_split,
            master_seed=master_seed,
            rank_seed=rank_seed,
            target_rounds=n1 + n2,
        ),
    )

    payload = manager.load_rank_state(0)
    restored, rng_snapshot = restore_run_state_from_checkpoint(payload, device="cpu")
    assert [rep.group_idx for rep in restored.replicas] == list(slot_groups)
    assert [rep.walker_idx for rep in restored.replicas] == [0, 1, 2, 0, 0]
    # The base rung's three slots must come back sharing one bias object, or the
    # resumed run would deposit into three separate kernels.
    base_biases = {id(restored.replicas[i].explore_bias) for i in range(3)}
    assert len(base_biases) == 1
    assert len({id(rep.explore_bias) for rep in restored.replicas}) == 3
    assert deposit_bias_buckets(restored.replicas) == ((0, 1, 2), (3,), (4,))

    if rng_snapshot is not None:
        restore_rng(rng_snapshot, rng_split)
    second = segment(
        explore_biases=[rep.explore_bias for rep in restored.replicas],
        n_rounds=n2,
        rng=rng_split,
        initial_state=restored,
    )

    for rep_full, rep_split in zip(full.replicas, second.replicas, strict=True):
        torch.testing.assert_close(rep_full.path.trajectory, rep_split.path.trajectory)
        torch.testing.assert_close(rep_full.path.sigmas, rep_split.path.sigmas)
    assert len(full.replica0_samples) == len(second.replica0_samples)
    for a, b in zip(full.replica0_samples, second.replica0_samples, strict=True):
        assert a.mc_step == b.mc_step
        assert a.walker_idx == b.walker_idx
        assert a.cv == pytest.approx(b.cv)
    assert rng_full.random() == pytest.approx(rng_split.random())
