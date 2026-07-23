"""Unit tests for OneOPES replica exchange (mock biases)."""

from __future__ import annotations

import random
from dataclasses import dataclass

import pytest
import torch

from tps_cofolding.evaluation.tps.kernel import TPSPath
from tps_cofolding.evaluation.tps.replica_config import (
    ReplicaConfig,
    ReplicaExchangeConfig,
    replica_configs_from_campaign,
)
from tps_cofolding.evaluation.tps.replica_exchange import (
    KbtRescaledBias,
    OneOPESResult,
    ReplicaState,
    ScaledExploreBias,
    _exchange_pair_starts,
    advance_oneopes_round,
    attempt_replica_swap,
    can_batch_cross_replica_shoots,
    combined_bias_energy,
    init_oneopes_state,
    replica_total_bias,
    run_oneopes,
)
from tps_cofolding.evaluation.tps.loop import tps_step
from tps_cofolding.physics.bias import CVValue

from tests.test_tps_loop import LoopFakeKernel, _always_reactive, _terminal_x_cv


@dataclass
class MockBias:
    """Scalar bias V = scale * cv for unit tests."""

    scale: float = 1.0
    updates: list[float] | None = None
    batch_updates: list[tuple[torch.Tensor, int]] | None = None

    def __post_init__(self) -> None:
        if self.updates is None:
            self.updates = []
        if self.batch_updates is None:
            self.batch_updates = []

    def evaluate(self, cv: CVValue) -> float:
        if isinstance(cv, torch.Tensor):
            return self.scale * float(cv.reshape(-1)[0].item())
        return self.scale * float(cv)

    def compute_acceptance_factor(self, cv_old: CVValue, cv_new: CVValue) -> torch.Tensor:
        delta = self.evaluate(cv_new) - self.evaluate(cv_old)
        return torch.exp(torch.tensor(-delta, dtype=torch.float64))

    def update(self, cv_committed: CVValue, mc_step: int) -> None:
        assert self.updates is not None
        val = float(cv_committed.reshape(-1)[0].item()) if isinstance(cv_committed, torch.Tensor) else float(cv_committed)
        self.updates.append(val)

    def update_batch(self, cv_committed: torch.Tensor, mc_step: int) -> None:
        """Shared CV-tempering path: one deposit tick for all replica CVs."""
        assert self.batch_updates is not None
        self.batch_updates.append((cv_committed.detach().clone(), int(mc_step)))
        # Also record per-row updates for legacy assertions that only look at ``updates``.
        for i in range(int(cv_committed.shape[0])):
            self.update(cv_committed[i], mc_step)

    @property
    def n_kernels(self) -> int:
        return len(self.updates or [])


def _make_path(terminal_x: float) -> TPSPath:
    kernel = LoopFakeKernel(terminal_shift=terminal_x - 1.0)
    return kernel.generate_path(batch_size=1)


def test_replica_config_from_dict() -> None:
    cfg = ReplicaConfig.from_dict({"kbt": 2.5, "multithermal_temp_max": 350})
    assert cfg.kbt == pytest.approx(2.5)
    assert cfg.multithermal_temp_max == pytest.approx(350)


def test_replica_configs_from_campaign_yaml_block() -> None:
    cfg = replica_configs_from_campaign(
        {
            "replicas": {
                "exchange_interval": 50,
                "configs": [
                    {"kbt": 2.4943398},
                    {"kbt": 2.4943398, "multithermal_temp_max": 310},
                ],
            },
        },
    )
    assert isinstance(cfg, ReplicaExchangeConfig)
    assert cfg.exchange_interval == 50
    assert len(cfg.replicas) == 2
    assert cfg.replicas[1].multithermal_temp_max == pytest.approx(310)


def test_combined_bias_energy_sums_explore_and_multithermal() -> None:
    path = _make_path(2.0)
    explore = MockBias(scale=1.0)
    multi = MockBias(scale=0.5)
    energy = combined_bias_energy(
        explore_bias=explore,
        multithermal_bias=multi,
        path=path,
        cv_fn=_terminal_x_cv,
        energy_fn=_terminal_x_cv,
        evaluate_fn=lambda b, cv: b.evaluate(cv),
    )
    # Ū = U(2.0) + V_explore(2.0) + V_multithermal(U=2.0) = 2.0 + 2.0 + 1.0
    assert energy == pytest.approx(5.0)


def test_attempt_replica_swap_exchanges_paths_on_accept() -> None:
    left = ReplicaState(config=ReplicaConfig(kbt=1.0), path=_make_path(1.0), cv_committed=1.0)
    right = ReplicaState(config=ReplicaConfig(kbt=1.0), path=_make_path(3.0), cv_committed=3.0)
    left_id = id(left.path.trajectory)
    right_id = id(right.path.trajectory)

    accepted, log_accept = attempt_replica_swap(
        left,
        right,
        explore_bias=MockBias(scale=0.0),
        cv_fn=_terminal_x_cv,
        energy_fn=_terminal_x_cv,
        evaluate_fn=lambda b, cv: b.evaluate(cv),
        rng=random.Random(0),
    )
    assert isinstance(accepted, bool)
    assert isinstance(log_accept, float)
    if accepted:
        assert id(left.path.trajectory) == right_id
        assert id(right.path.trajectory) == left_id
    else:
        assert id(left.path.trajectory) == left_id
        assert id(right.path.trajectory) == right_id


def test_eq3_equal_kbt_different_biases_not_always_accepted() -> None:
    """At equal kBT, distinct per-replica biases drive Eq. 3 acceptance."""
    left = ReplicaState(
        config=ReplicaConfig(kbt=2.0),
        path=_make_path(1.0),
        explore_bias=MockBias(scale=1.0),
    )
    right = ReplicaState(
        config=ReplicaConfig(kbt=2.0),
        path=_make_path(4.0),
        explore_bias=MockBias(scale=3.0),
    )
    _, log_accept = attempt_replica_swap(
        left,
        right,
        explore_bias=None,
        cv_fn=_terminal_x_cv,
        evaluate_fn=lambda b, cv: b.evaluate(cv),
        rng=random.Random(0),
    )
    assert log_accept != pytest.approx(0.0)


def test_eq3_identical_biases_always_accept() -> None:
    left = ReplicaState(
        config=ReplicaConfig(kbt=1.0),
        path=_make_path(2.0),
        explore_bias=MockBias(scale=2.0),
    )
    right = ReplicaState(
        config=ReplicaConfig(kbt=1.0),
        path=_make_path(5.0),
        explore_bias=MockBias(scale=2.0),
    )
    accepted, log_accept = attempt_replica_swap(
        left,
        right,
        explore_bias=None,
        cv_fn=_terminal_x_cv,
        evaluate_fn=lambda b, cv: b.evaluate(cv),
        rng=random.Random(0),
    )
    assert accepted is True
    assert log_accept >= 0.0


def test_eq3_hand_computed_log_accept() -> None:
    """Toy 2-replica check against OneOPES Eq. 3 cross terms (bias-only, no energy_fn)."""
    kbt = 2.0
    beta = 1.0 / kbt
    bias_i = MockBias(scale=1.0)
    bias_j = MockBias(scale=2.0)
    left = ReplicaState(config=ReplicaConfig(kbt=kbt), path=_make_path(1.0), explore_bias=bias_i)
    right = ReplicaState(config=ReplicaConfig(kbt=kbt), path=_make_path(3.0), explore_bias=bias_j)
    x_i = _make_path(1.0).terminal
    x_j = _make_path(3.0).terminal
    cv_i = _terminal_x_cv(x_i)
    cv_j = _terminal_x_cv(x_j)
    u_i_xi = bias_i.evaluate(cv_i)
    u_i_xj = bias_i.evaluate(cv_j)
    u_j_xi = bias_j.evaluate(cv_i)
    u_j_xj = bias_j.evaluate(cv_j)
    expected = beta * (-u_i_xj + u_i_xi - u_j_xi + u_j_xj)
    _, log_accept = attempt_replica_swap(
        left,
        right,
        explore_bias=None,
        cv_fn=_terminal_x_cv,
        evaluate_fn=lambda b, cv: b.evaluate(cv),
        rng=random.Random(0),
    )
    assert log_accept == pytest.approx(expected)


def test_exchange_includes_physical_energy() -> None:
    """Eq. 3 acceptance uses Ū = U + V_TOT when energy_fn is provided."""
    kbt = 2.0
    beta = 1.0 / kbt
    bias_i = MockBias(scale=1.0)
    bias_j = MockBias(scale=2.0)
    left = ReplicaState(config=ReplicaConfig(kbt=kbt), path=_make_path(1.0), explore_bias=bias_i)
    right = ReplicaState(config=ReplicaConfig(kbt=kbt), path=_make_path(3.0), explore_bias=bias_j)
    x_i = _make_path(1.0).terminal
    x_j = _make_path(3.0).terminal
    cv_i = _terminal_x_cv(x_i)
    cv_j = _terminal_x_cv(x_j)

    def physical_energy(x: torch.Tensor) -> float:
        return float(x.reshape(-1)[0].item())

    u_phys_i = physical_energy(x_i)
    u_phys_j = physical_energy(x_j)
    ubar_i_xi = u_phys_i + bias_i.evaluate(cv_i)
    ubar_i_xj = u_phys_j + bias_i.evaluate(cv_j)
    ubar_j_xi = u_phys_i + bias_j.evaluate(cv_i)
    ubar_j_xj = u_phys_j + bias_j.evaluate(cv_j)
    expected = beta * (-ubar_i_xj + ubar_i_xi - ubar_j_xi + ubar_j_xj)

    _, log_accept = attempt_replica_swap(
        left,
        right,
        explore_bias=None,
        cv_fn=_terminal_x_cv,
        energy_fn=physical_energy,
        evaluate_fn=lambda b, cv: b.evaluate(cv),
        rng=random.Random(0),
    )
    assert log_accept == pytest.approx(expected)


def test_exchange_pair_starts_alternate_odd_even() -> None:
    assert list(_exchange_pair_starts(8, exchange_round=0)) == [0, 2, 4, 6]
    assert list(_exchange_pair_starts(8, exchange_round=1)) == [1, 3, 5]


def test_replica_total_bias_cross_eval_does_not_update_kernels() -> None:
    """Cross-evaluation for exchange must not deposit kernels."""
    from tps_cofolding.physics.bias.opes_gpu import TorchOPESBias

    bias = TorchOPESBias(
        ndim=1, kbt=1.0, biasfactor=10.0, fixed_sigma=0.1, pace=1, device="cpu",
    )
    bias.update(torch.tensor([0.2]), 1)
    n_before = bias.n_kernels
    counter_before = bias.counter
    left = ReplicaState(config=ReplicaConfig(kbt=1.0), path=_make_path(1.0), explore_bias=bias)
    right = ReplicaState(config=ReplicaConfig(kbt=1.0), path=_make_path(2.0), explore_bias=bias)
    _ = replica_total_bias(left, right.path.terminal, cv_fn=_terminal_x_cv)
    assert bias.n_kernels == n_before
    assert bias.counter == counter_before


def test_campaign_yaml_oneopes_trypsin_replicas() -> None:
    from tps_cofolding.evaluation.tps.studies.oneopes import load_campaign_yaml
    from tps_cofolding.paths import repo_root

    campaign = load_campaign_yaml(
        repo_root() / "data/campaigns/studies/oneopes_trypsin.yaml",
    )
    cfg = replica_configs_from_campaign(campaign)
    assert len(cfg.replicas) == 8
    assert cfg.replicas[4].multithermal_temp_max == pytest.approx(310)
    assert cfg.replicas[7].multithermal_temp_max == pytest.approx(370)
    assert cfg.replicas[0].multithermal_temp_max is None


def test_campaign_yaml_oneopes_chignolin_temp_max() -> None:
    from tps_cofolding.evaluation.tps.studies.oneopes import load_campaign_yaml
    from tps_cofolding.paths import repo_root

    campaign = load_campaign_yaml(
        repo_root() / "data/campaigns/studies/oneopes_chignolin.yaml",
    )
    cfg = replica_configs_from_campaign(campaign)
    assert [r.multithermal_temp_max for r in cfg.replicas[4:]] == [
        pytest.approx(350),
        pytest.approx(365),
        pytest.approx(380),
        pytest.approx(400),
    ]


def test_kbt_rescaled_bias_rescales_acceptance() -> None:
    explore = MockBias(scale=1.0)
    explore.kbt = 2.0  # type: ignore[attr-defined]
    wrapped = KbtRescaledBias(explore, replica_kbt=1.0)
    factor_inner = explore.compute_acceptance_factor(0.0, 1.0)
    factor_wrapped = wrapped.compute_acceptance_factor(0.0, 1.0)
    expected = factor_inner ** (2.0 / 1.0)
    assert float(factor_wrapped.item()) == pytest.approx(float(expected.item()))


def test_tps_step_applies_multithermal_aux_bias() -> None:
    kernel = LoopFakeKernel()
    path = kernel.generate_path(batch_size=1)
    explore = MockBias(scale=0.0)
    multi = MockBias(scale=0.5)
    multi.kbt = 1.0  # type: ignore[attr-defined]

    _, accepted, _, _ = tps_step(
        kernel,
        path,
        explore,
        _terminal_x_cv,
        reactivity_fn=_always_reactive,
        aux_bias=multi,
        energy_fn=_terminal_x_cv,
        kbt=1.0,
        rng=random.Random(0),
    )
    assert isinstance(accepted, bool)
    assert len(multi.updates or []) == 1


def test_run_oneopes_collects_replica0_terminals() -> None:
    kernel = LoopFakeKernel()
    configs = (
        ReplicaConfig(kbt=1.0),
        ReplicaConfig(kbt=1.0),
    )
    explore = MockBias(scale=0.1)
    result = run_oneopes(
        kernel,
        _terminal_x_cv,
        configs,
        n_rounds=4,
        exchange_interval=2,
        explore_bias=explore,
        reactivity_fn=_always_reactive,
        seed=0,
        collect_replica0_interval=1,
    )
    assert isinstance(result, OneOPESResult)
    assert len(result.replica0_terminals) == 4
    assert len(result.replicas) == 2
    assert any(s.get("move") == "exchange" for s in result.stats)
    assert len(explore.updates or []) == 4 * 2


def test_can_batch_cross_replica_shoots_eligibility() -> None:
    kernel = LoopFakeKernel()
    state = init_oneopes_state(
        kernel,
        _terminal_x_cv,
        (ReplicaConfig(kbt=1.0), ReplicaConfig(kbt=1.0)),
        explore_biases=(MockBias(scale=0.1), MockBias(scale=0.2)),
    )
    assert can_batch_cross_replica_shoots(state) is True
    assert can_batch_cross_replica_shoots(state, n_walkers_per_replica=2) is False
    # Nonzero reshuffle_prob must not disable structural batch eligibility;
    # advance_oneopes_round skips batching only on actual reshuffle rounds.
    assert can_batch_cross_replica_shoots(state, reshuffle_prob=0.1) is True
    assert can_batch_cross_replica_shoots(
        state,
        energy_fn=_terminal_x_cv,
    ) is False
    state.replicas[0].multithermal_bias = MockBias(scale=0.0)
    assert can_batch_cross_replica_shoots(state) is False

    score_path = TPSPath(
        trajectory=torch.zeros(3, 1, 1, 3),
        sigmas=torch.linspace(1.0, 0.1, 3),
        step_score_linear=torch.zeros(2, dtype=torch.float64),
        step_score_quadratic=torch.ones(2, dtype=torch.float64),
    )
    state.replicas[0].multithermal_bias = None
    state.replicas[0].path = score_path
    state.replicas[1].path = score_path
    assert can_batch_cross_replica_shoots(state) is False


def test_advance_oneopes_round_batches_replica_shoots() -> None:
    """Shared shoot index: one generate_suffix call covers all replicas."""
    kernel = LoopFakeKernel()
    calls: list[tuple[int, int]] = []
    orig = kernel.generate_suffix

    def tracking_suffix(x_k, start_step, *, batch_size=None):
        calls.append((int(x_k.shape[0]), int(start_step)))
        return orig(x_k, start_step, batch_size=batch_size)

    kernel.generate_suffix = tracking_suffix  # type: ignore[method-assign]

    shared = MockBias(scale=0.1)
    state = init_oneopes_state(
        kernel,
        _terminal_x_cv,
        (
            ReplicaConfig(kbt=1.0, bias_scale=1.0),
            ReplicaConfig(kbt=1.0, bias_scale=2.0),
            ReplicaConfig(kbt=1.0, bias_scale=3.0),
        ),
        explore_biases=(
            ScaledExploreBias(shared, bias_scale=1.0),
            ScaledExploreBias(shared, bias_scale=2.0),
            ScaledExploreBias(shared, bias_scale=3.0),
        ),
    )
    advance_oneopes_round(
        state,
        mc_step=1,
        kernel=kernel,
        cv_fn=_terminal_x_cv,
        exchange_interval=10,
        reactivity_fn=_always_reactive,
        rng=random.Random(0),
        collect_replica0_interval=1,
    )
    assert len(calls) == 1
    assert calls[0][0] == 3  # batch = n_replicas
    assert state.completed_round == 1
    assert state.progress.n_shoot == 3
    # Shared ScaledExploreBias → one update_batch (not 3 independent pace ticks).
    assert len(shared.batch_updates or []) == 1
    assert shared.batch_updates[0][0].shape[0] == 3
    assert len(shared.updates or []) == 3

