"""Unit tests for OneOPES replica exchange (mock biases)."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from unittest.mock import patch

import pytest
import torch

from tps_cofolding.evaluation.tps.kernel import TPSPath
from tps_cofolding.evaluation.tps.replica_config import (
    ReplicaConfig,
    ReplicaExchangeConfig,
    replica_configs_from_campaign,
)
from tps_cofolding.evaluation.tps.replica_exchange import (
    OneOPESProgress,
    OneOPESResult,
    OneOPESRunState,
    ReplicaState,
    ScaledExploreBias,
    _draw_round_move,
    _exchange_pair_starts,
    _maybe_collect_replica0,
    advance_oneopes_round,
    attempt_replica_swap,
    attempt_replica_swaps_batched,
    can_batch_cross_replica_shoots,
    replica_swap_log_accepts,
    format_live_cv_snapshot,
    format_mc_round_progress,
    init_oneopes_state,
    replica_total_bias,
    run_oneopes,
)
from tps_cofolding.physics.bias import CVValue

from tests.conftest import require_repo_path
from tests.test_tps_loop import LoopFakeKernel, _terminal_x_cv


class _CountingKernel:
    """Wrap ``LoopFakeKernel`` and record ``generate_path`` batch arguments."""

    def __init__(self, *, n_steps: int = 4) -> None:
        self._inner = LoopFakeKernel(n_steps=n_steps)
        self.calls: list[dict[str, object]] = []

    @property
    def device(self) -> torch.device:
        return self._inner.device

    def generate_path(
        self,
        *,
        batch_size: int = 1,
        score_scale: float | torch.Tensor = 1.0,
        noise_scale: float | torch.Tensor = 1.0,
        guide_fn=None,
    ) -> TPSPath:
        del guide_fn
        self.calls.append(
            {
                "batch_size": int(batch_size),
                "score_scale": score_scale,
                "noise_scale": noise_scale,
            },
        )
        return self._inner.generate_path(
            batch_size=int(batch_size),
            score_scale=score_scale,
            noise_scale=noise_scale,
        )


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

    def update_batch(
        self,
        cv_committed: torch.Tensor,
        mc_step: int,
        *,
        height_scale: float = 1.0,
        height_scales: torch.Tensor | None = None,
    ) -> None:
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

    campaign = load_campaign_yaml(
        require_repo_path("data/campaigns/studies/oneopes_trypsin.yaml"),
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

    score_path = TPSPath(
        trajectory=torch.zeros(3, 1, 1, 3),
        sigmas=torch.linspace(1.0, 0.1, 3),
        step_score_linear=torch.zeros(2, dtype=torch.float64),
        step_score_quadratic=torch.ones(2, dtype=torch.float64),
    )
    state.replicas[0].path = score_path
    state.replicas[1].path = score_path
    assert can_batch_cross_replica_shoots(state) is True


def test_advance_oneopes_round_batches_replica_shoots() -> None:
    """Shared shoot index: one generate_suffix call covers all replicas."""
    kernel = LoopFakeKernel()
    calls: list[tuple[int, int]] = []
    orig = kernel.generate_suffix

    def tracking_suffix(x_k, start_step, *, batch_size=None, **kwargs):
        calls.append((int(x_k.shape[0]), int(start_step)))
        return orig(x_k, start_step, batch_size=batch_size, **kwargs)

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


def _score_path_for_swap(terminal_x: float, linear: float, *, n_steps: int = 2) -> TPSPath:
    traj = torch.zeros(n_steps + 1, 1, 1, 3)
    traj[-1, 0, 0, 0] = terminal_x
    return TPSPath(
        trajectory=traj,
        sigmas=torch.linspace(1.0, 0.1, n_steps + 1),
        step_score_linear=torch.full((n_steps,), linear, dtype=torch.float64),
        step_score_quadratic=torch.ones(n_steps, dtype=torch.float64),
    )


def test_batched_even_sweep_matches_serial_swap() -> None:
    gammas = [1.0, 0.97, 0.94, 0.91, 0.88, 0.85]
    linears = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
    terminals = [0.1, 0.4, 0.7, 1.0, 1.3, 1.6]

    def make_replicas() -> list[ReplicaState]:
        return [
            ReplicaState(
                config=ReplicaConfig(kbt=2.5, score_scale=gamma),
                path=_score_path_for_swap(x, linear),
                cv_committed=torch.tensor([x]),
                explore_bias=MockBias(scale=0.2 * (idx + 1)),
            )
            for idx, (gamma, linear, x) in enumerate(zip(gammas, linears, terminals, strict=True))
        ]

    scratch = make_replicas()
    serial_logs: list[float] = []
    for start in _exchange_pair_starts(6, exchange_round=0):
        _, log_accept = attempt_replica_swap(
            scratch[start],
            scratch[start + 1],
            explore_bias=None,
            cv_fn=_terminal_x_cv,
            evaluate_fn=lambda bias, cv: bias.evaluate(cv),
            rng=random.Random(0),
        )
        serial_logs.append(log_accept)

    batched = make_replicas()
    pairs, batched_logs = replica_swap_log_accepts(
        batched,
        exchange_round=0,
        explore_bias=None,
        cv_fn=_terminal_x_cv,
        evaluate_fn=lambda bias, cv: bias.evaluate(cv),
    )
    assert pairs == [(0, 1), (2, 3), (4, 5)]
    assert batched_logs.shape == (3,)
    assert torch.allclose(
        batched_logs,
        torch.tensor(serial_logs, dtype=torch.float64),
        atol=1e-10,
        rtol=0.0,
    )

    serial_apply = make_replicas()
    batched_apply = make_replicas()
    uniforms = torch.tensor([0.11, 0.42, 0.93], dtype=torch.float64)
    serial_accepted: list[bool] = []
    for (start, _), log_a, u in zip(pairs, serial_logs, uniforms.tolist(), strict=True):
        accepted = True if log_a >= 0.0 else math.log(u) < log_a
        if accepted:
            left = serial_apply[start]
            right = serial_apply[start + 1]
            left.path, right.path = right.path, left.path
            left.cv_committed, right.cv_committed = (
                right.cv_committed,
                left.cv_committed,
            )
        serial_accepted.append(accepted)
    batched_results = attempt_replica_swaps_batched(
        batched_apply,
        exchange_round=0,
        explore_bias=None,
        cv_fn=_terminal_x_cv,
        evaluate_fn=lambda bias, cv: bias.evaluate(cv),
        rng=random.Random(7),
        uniforms=uniforms,
    )
    assert [accepted for _, accepted, _ in batched_results] == serial_accepted
    for left, right in zip(serial_apply, batched_apply, strict=True):
        assert torch.equal(left.path.trajectory, right.path.trajectory)
        assert torch.equal(left.cv_committed, right.cv_committed)


def test_format_mc_round_progress_includes_swap_accept() -> None:
    progress = OneOPESProgress(
        n_shoot=100,
        n_shoot_accepted=60,
        n_exchange=45,
        n_exchange_accepted=9,
        per_replica=[],
    )
    msg = format_mc_round_progress(
        progress,
        mc_step=10,
        elapsed_s=3.1,
        n_replica0_samples=1,
        n_all_replica_samples=10,
        recent_swap=0.15,
    )
    assert "n_exchange_accepted=9" in msg
    assert "swap=0.20" in msg
    assert "swap_recent=0.15" in msg
    assert "accepted=60" in msg


def test_format_live_cv_snapshot_tracks_gamma_and_span() -> None:
    path = _make_path(1.0)
    replicas = [
        ReplicaState(
            config=ReplicaConfig(kbt=2.5, score_scale=1.0),
            path=path,
            cv_committed=torch.tensor([5.12, 4.88]),
        ),
        ReplicaState(
            config=ReplicaConfig(kbt=2.5, score_scale=0.5),
            path=path,
            cv_committed=torch.tensor([7.31, 6.02]),
        ),
    ]
    msg = format_live_cv_snapshot(replicas)
    assert "r0[γ=1.00]=[5.12,4.88]" in msg
    assert "r1[γ=0.50]=[7.31,6.02]" in msg
    assert "span=[5.12-7.31,4.88-6.02]" in msg


def test_draw_round_move_composed_returns_only_reshuffle_or_shoot() -> None:
    rng = random.Random(1234)
    for _ in range(200):
        move = _draw_round_move(rng, reshuffle_prob=0.3, move_schedule="composed")
        assert move in ("reshuffle", "shoot")


def test_draw_round_move_composed_matches_manual_coin_flip() -> None:
    for reshuffle_prob in (0.0, 0.25, 0.7, 1.0):
        for seed in (0, 1, 7, 42):
            rng_ref = random.Random(seed)
            u = rng_ref.random()
            expected = "reshuffle" if reshuffle_prob > 0.0 and u < reshuffle_prob else "shoot"
            rng_actual = random.Random(seed)
            actual = _draw_round_move(
                rng_actual,
                reshuffle_prob=reshuffle_prob,
                move_schedule="composed",
            )
            assert actual == expected
            # Same number/position of rng draws: both rngs must now be in sync.
            assert rng_ref.random() == rng_actual.random()


def test_draw_round_move_composed_zero_prob_consumes_scheduler_coin() -> None:
    # Composed scheduling always draws once so reshuffle/pcn/shoot share one coin.
    rng = random.Random(0)
    move = _draw_round_move(rng, reshuffle_prob=0.0, move_schedule="composed")
    assert move == "shoot"
    rng_ref = random.Random(0)
    rng_ref.random()
    assert rng.random() == rng_ref.random()


@pytest.mark.parametrize(
    "reshuffle_prob,exchange_prob,has_regrow",
    [
        (0.2, 0.5, False),
        (0.2, 0.5, True),
        (0.0, 0.3, False),
        (0.5, 0.8, True),
    ],
)
def test_draw_round_move_mixture_matches_expected_frequencies(
    reshuffle_prob: float,
    exchange_prob: float,
    has_regrow: bool,
) -> None:
    n_draws = 40_000
    rng = random.Random(2024)
    counts = {"reshuffle": 0, "shoot": 0, "exchange": 0, "regrow": 0}
    for _ in range(n_draws):
        move = _draw_round_move(
            rng,
            reshuffle_prob=reshuffle_prob,
            move_schedule="mixture",
            exchange_prob=exchange_prob,
            has_regrow=has_regrow,
        )
        assert move in counts
        counts[move] += 1

    if has_regrow:
        expected_exchange = exchange_prob / 2.0
        expected_regrow = exchange_prob / 2.0
    else:
        expected_exchange = exchange_prob
        expected_regrow = 0.0
    expected = {
        "reshuffle": (1.0 - exchange_prob) * reshuffle_prob,
        "shoot": (1.0 - exchange_prob) * (1.0 - reshuffle_prob),
        "exchange": expected_exchange,
        "regrow": expected_regrow,
    }
    tol = 0.02
    for name, p in expected.items():
        empirical = counts[name] / n_draws
        assert abs(empirical - p) < tol, (name, empirical, p)
    if not has_regrow:
        assert counts["regrow"] == 0


def test_draw_round_move_invalid_move_schedule_raises() -> None:
    with pytest.raises(ValueError, match="move_schedule"):
        _draw_round_move(random.Random(0), reshuffle_prob=0.1, move_schedule="bogus")


@pytest.mark.parametrize("exchange_prob", [0.0, 1.0, -0.1, 1.5])
def test_draw_round_move_invalid_exchange_prob_raises(exchange_prob: float) -> None:
    with pytest.raises(ValueError, match="exchange_prob"):
        _draw_round_move(
            random.Random(0),
            reshuffle_prob=0.1,
            move_schedule="mixture",
            exchange_prob=exchange_prob,
        )


def _mixture_state(n_replicas: int = 3):
    kernel = LoopFakeKernel()
    shared = MockBias(scale=0.1)
    state = init_oneopes_state(
        kernel,
        _terminal_x_cv,
        tuple(ReplicaConfig(kbt=1.0, bias_scale=float(i + 1)) for i in range(n_replicas)),
        explore_biases=tuple(
            ScaledExploreBias(shared, bias_scale=float(i + 1)) for i in range(n_replicas)
        ),
    )
    return kernel, state


def test_advance_oneopes_round_mixture_counts_local_and_exchange_rounds() -> None:
    """Without regrow_exchange, mixture rounds are exactly local xor exchange."""
    kernel, state = _mixture_state()
    rng = random.Random(42)
    n_rounds = 40
    for mc_step in range(1, n_rounds + 1):
        advance_oneopes_round(
            state,
            mc_step=mc_step,
            kernel=kernel,
            cv_fn=_terminal_x_cv,
            exchange_interval=0,
            reshuffle_prob=0.3,
            move_schedule="mixture",
            exchange_prob=0.4,
            rng=rng,
            collect_replica0_interval=1,
        )
    assert state.completed_round == n_rounds
    progress = state.progress
    assert progress.n_local_rounds + progress.n_exchange_rounds == n_rounds
    # The seed/probabilities above must exercise both branches; otherwise the
    # equality above would be a vacuous (all-one-kind) pass.
    assert progress.n_local_rounds > 0
    assert progress.n_exchange_rounds > 0


def test_advance_oneopes_round_composed_local_and_exchange_can_both_fire() -> None:
    """Composed mode: local move always runs; exchange runs on its own interval."""
    kernel, state = _mixture_state()
    rng = random.Random(7)
    n_rounds = 6
    for mc_step in range(1, n_rounds + 1):
        advance_oneopes_round(
            state,
            mc_step=mc_step,
            kernel=kernel,
            cv_fn=_terminal_x_cv,
            exchange_interval=1,
            move_schedule="composed",
            rng=rng,
            collect_replica0_interval=1,
        )
    progress = state.progress
    assert progress.n_local_rounds >= 0
    assert progress.n_exchange_rounds >= 0
    # composed mode: local-move stage runs every round, exchange_interval=1
    # runs the exchange sweep every round too -> both counters equal n_rounds,
    # confirming composed-mode double-counting (not mutual exclusion).
    assert progress.n_local_rounds == n_rounds
    assert progress.n_exchange_rounds == n_rounds


def test_advance_oneopes_round_batched_pcn(monkeypatch) -> None:
    """pCN local moves batch all replicas into one generate_suffix call."""
    monkeypatch.setenv("TPS_CROSS_REPLICA_SHOOT_BATCH", "8")
    kernel, state = _mixture_state(n_replicas=4)
    calls: list[int] = []
    real_generate_suffix = kernel.generate_suffix

    def _counting_suffix(x_k, start_step, **kwargs):
        calls.append(int(x_k.shape[0]))
        return real_generate_suffix(x_k, start_step, **kwargs)

    kernel.generate_suffix = _counting_suffix  # type: ignore[method-assign]
    from tps_cofolding.evaluation.tps.pcn import PCNConfig

    advance_oneopes_round(
        state,
        mc_step=1,
        kernel=kernel,
        cv_fn=_terminal_x_cv,
        exchange_interval=0,
        move_schedule="composed",
        pcn_prob=1.0,
        pcn_config=PCNConfig(rho=0.8),
        rng=__import__("random").Random(3),
        collect_replica0_interval=1,
    )
    assert calls == [4]
    assert state.progress.n_local_rounds == 1
    assert state.progress.n_shoot == 4


def test_local_move_accept_factors_uses_composite_path_sums(monkeypatch) -> None:
    """Composite OPES on a pCN/shoot batch must use path sums, not CV-only accept."""
    import tps_cofolding.evaluation.tps.replica_exchange as rex

    _, state = _mixture_state(n_replicas=4)
    calls: list[tuple[int, int]] = []

    class _Composite:
        def compute_acceptance_factor_from_path_sums_batch(
            self, cv_old, cv_new, sums_old, sums_new,
        ):
            del cv_old, cv_new
            calls.append((len(sums_old), len(sums_new)))
            return torch.ones(len(sums_old), dtype=torch.float64)

    shared = _Composite()
    monkeypatch.setattr(rex, "as_composite_kernel_expanded_bias", lambda _bias: shared)
    monkeypatch.setattr(
        rex,
        "_replica_accept_factors",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("pCN must not fall back to CV-only accept on composite OPES"),
        ),
    )
    replicas = list(state.replicas)
    candidates = [rep.path for rep in replicas]
    cv = torch.zeros(4, 1, dtype=torch.float64)
    factors = rex._local_move_accept_factors(
        [rep.explore_bias for rep in replicas],
        replicas,
        candidates,
        cv,
        cv,
        leading_ndim=1,
    )
    assert calls == [(4, 4)]
    assert factors.shape == (4,)


def test_local_move_accept_factors_scores_each_row_with_its_own_group_bias(monkeypatch) -> None:
    """Per-group composite banks: a row is accepted under its own group's bias.

    Regression: every row used to be scored with row 0's bias, so hot rungs
    sampled under group 0's kernels while swaps assumed their own.
    """
    import tps_cofolding.evaluation.tps.replica_exchange as rex

    _, state = _mixture_state(n_replicas=4)

    class _Group:
        def __init__(self, factor: float) -> None:
            self.factor = factor
            self.rows_seen: list[list[float]] = []

        def compute_acceptance_factor_from_path_sums_batch(self, cv_old, cv_new, sums_old, sums_new):
            assert len(sums_old) == len(sums_new) == cv_old.shape[0] == cv_new.shape[0]
            self.rows_seen.append(cv_old[:, 0].tolist())
            return torch.full((cv_old.shape[0],), self.factor, dtype=torch.float64)

    group_a, group_b = _Group(2.0), _Group(3.0)
    tags = ["a", "b", "a", "b"]
    monkeypatch.setattr(
        rex,
        "as_composite_kernel_expanded_bias",
        lambda bias: group_a if bias == "a" else group_b,
    )
    replicas = list(state.replicas)
    cv_old = torch.arange(4, dtype=torch.float64).reshape(4, 1)
    factors = rex._local_move_accept_factors(
        tags,
        replicas,
        [rep.path for rep in replicas],
        cv_old,
        cv_old + 10.0,
        leading_ndim=1,
    )
    assert factors.tolist() == [2.0, 3.0, 2.0, 3.0]
    assert group_a.rows_seen == [[0.0, 2.0]]
    assert group_b.rows_seen == [[1.0, 3.0]]


def test_format_mc_round_progress_includes_round_level_counters() -> None:
    progress = OneOPESProgress(
        n_shoot=5,
        n_shoot_accepted=2,
        n_exchange=3,
        n_exchange_accepted=1,
        per_replica=[],
        n_local_rounds=4,
        n_exchange_rounds=2,
    )
    line = format_mc_round_progress(
        progress,
        mc_step=6,
        elapsed_s=1.0,
        n_replica0_samples=1,
    )
    assert "local_rounds=4" in line
    assert "exchange_rounds=2" in line


def _independent_state(n_replicas: int = 3):
    """Fresh state with one independent (unshared) explore bias per replica."""
    kernel = LoopFakeKernel()
    state = init_oneopes_state(
        kernel,
        _terminal_x_cv,
        tuple(ReplicaConfig(kbt=1.0, score_scale=1.0) for _ in range(n_replicas)),
        explore_biases=tuple(MockBias(scale=0.1 * (i + 1)) for i in range(n_replicas)),
    )
    return kernel, state


def test_advance_oneopes_round_end_of_round_rejects_multi_walker() -> None:
    kernel, state = _independent_state(n_replicas=2)
    with pytest.raises(ValueError, match="n_walkers_per_replica"):
        advance_oneopes_round(
            state,
            mc_step=1,
            kernel=kernel,
            cv_fn=_terminal_x_cv,
            exchange_interval=0,
            rng=random.Random(0),
            collect_replica0_interval=1,
            n_walkers_per_replica=2,
            deposit_timing="end_of_round",
        )
    # Rejected before any round ran.
    assert state.completed_round == 0


def test_advance_oneopes_round_end_of_round_rejects_auxiliary_biases() -> None:
    kernel, state = _independent_state(n_replicas=2)
    state.replicas[0].auxiliary_biases = (MockBias(scale=0.05),)
    with pytest.raises(ValueError, match="auxiliary_biases"):
        advance_oneopes_round(
            state,
            mc_step=1,
            kernel=kernel,
            cv_fn=_terminal_x_cv,
            exchange_interval=0,
            rng=random.Random(0),
            collect_replica0_interval=1,
            deposit_timing="end_of_round",
        )
    assert state.completed_round == 0


def test_advance_oneopes_round_end_of_round_matches_inline_deposit_totals() -> None:
    """No exchange within the round: end_of_round deposits neither lose nor

    duplicate any kernel relative to inline, for the same rng draws.
    """
    n_rounds = 5

    def _run(deposit_timing: str):
        kernel, state = _independent_state(n_replicas=3)
        rng = random.Random(42)
        for mc_step in range(1, n_rounds + 1):
            advance_oneopes_round(
                state,
                mc_step=mc_step,
                kernel=kernel,
                cv_fn=_terminal_x_cv,
                exchange_interval=0,
                rng=rng,
                collect_replica0_interval=1,
                deposit_timing=deposit_timing,
            )
        return state

    state_inline = _run("inline")
    state_end = _run("end_of_round")

    for rep in state_inline.replicas:
        assert rep.explore_bias.n_kernels == n_rounds
    for rep in state_end.replicas:
        assert rep.explore_bias.n_kernels == n_rounds
    # With no exchange in the round, deferring the deposit to after
    # exchange/regrow cannot change what's committed within the round, so the
    # two modes deposit exactly the same CVs (bit-identical here, though the
    # test only requires the counts/values to match, not the timing).
    for rep_inline, rep_end in zip(state_inline.replicas, state_end.replicas, strict=True):
        assert rep_end.explore_bias.updates == pytest.approx(rep_inline.explore_bias.updates)


def test_advance_oneopes_round_end_of_round_mixture_no_local_move_skips_deposit() -> None:
    """A mixture round drawing 'exchange' must not re-deposit a stale cv_committed."""
    kernel, state = _independent_state(n_replicas=2)
    for rep in state.replicas:
        rep.cv_committed = torch.tensor([1.0])

    with patch(
        "tps_cofolding.evaluation.tps.replica_exchange._draw_round_move",
        return_value="exchange",
    ):
        advance_oneopes_round(
            state,
            mc_step=1,
            kernel=kernel,
            cv_fn=_terminal_x_cv,
            exchange_interval=0,
            rng=random.Random(0),
            collect_replica0_interval=1,
            move_schedule="mixture",
            exchange_prob=0.5,
            deposit_timing="end_of_round",
        )
    assert state.progress.n_local_rounds == 0
    assert state.progress.n_exchange_rounds == 1
    for rep in state.replicas:
        assert rep.explore_bias.n_kernels == 0


def test_init_oneopes_state_batches_initial_paths_for_uniform_noise_ladder() -> None:
    """MW-scale ladders should seed in one cross-replica ``generate_path`` call."""
    kernel = _CountingKernel()
    configs = tuple(ReplicaConfig(kbt=2.5, score_scale=1.0 - 0.002 * i) for i in range(8))
    state = init_oneopes_state(
        kernel,
        _terminal_x_cv,
        configs,
        explore_bias=MockBias(scale=0.0),
        score_tempering=True,
    )
    assert len(state.replicas) == 8
    assert len(kernel.calls) == 1
    assert kernel.calls[0]["batch_size"] == 8
    score_scale = kernel.calls[0]["score_scale"]
    assert isinstance(score_scale, torch.Tensor)
    assert score_scale.shape == (8,)
    expected = torch.tensor([float(cfg.score_scale) for cfg in configs], dtype=torch.float64)
    assert torch.allclose(score_scale.cpu(), expected)


def test_init_oneopes_state_serial_seeding_for_non_uniform_noise_scale() -> None:
    kernel = _CountingKernel()
    configs = (
        ReplicaConfig(kbt=2.5, noise_scale=1.0),
        ReplicaConfig(kbt=2.5, noise_scale=1.05),
    )
    state = init_oneopes_state(
        kernel,
        _terminal_x_cv,
        configs,
        explore_bias=MockBias(scale=0.0),
        noise_tempering=True,
    )
    assert len(state.replicas) == 2
    assert len(kernel.calls) == 2
    assert all(int(call["batch_size"]) == 1 for call in kernel.calls)


def test_init_oneopes_state_serial_seeding_for_multi_walker_replica() -> None:
    kernel = _CountingKernel()
    configs = (ReplicaConfig(kbt=2.5),)
    state = init_oneopes_state(
        kernel,
        _terminal_x_cv,
        configs,
        explore_bias=MockBias(scale=0.0),
        n_walkers_per_replica=2,
    )
    assert len(state.replicas) == 1
    assert len(kernel.calls) == 1
    assert kernel.calls[0]["batch_size"] == 2


def test_init_oneopes_state_batched_seeding_assigns_distinct_path_rows() -> None:
    kernel = _CountingKernel()
    configs = tuple(ReplicaConfig(kbt=2.5, score_scale=1.0 - 0.01 * i) for i in range(4))
    state = init_oneopes_state(
        kernel,
        _terminal_x_cv,
        configs,
        explore_bias=MockBias(scale=0.0),
        score_tempering=True,
    )
    paths = [rep.path for rep in state.replicas]
    assert all(path.trajectory.shape[1] == 1 for path in paths)
    ptrs = {path.trajectory.data_ptr() for path in paths}
    assert len(ptrs) == len(paths)


def _batch_safe_terminal_x_cv(coords: torch.Tensor) -> torch.Tensor:
    """``(B, N, 3) -> (B,)`` or ``(N, 3) / (1, N, 3) -> scalar``."""
    if coords.dim() == 2 or (coords.dim() == 3 and int(coords.shape[0]) == 1):
        x = coords if coords.dim() == 2 else coords[0]
        return x[0, 0].reshape(())
    return coords[:, 0, 0]


def test_maybe_collect_replica0_batches_cv_fn_across_walkers() -> None:
    """Collect must not call pocket-style CVs once per walker."""
    n_walkers = 5
    replicas = [
        ReplicaState(
            config=ReplicaConfig(kbt=2.5),
            path=_make_path(0.4 + 0.1 * i),
            group_idx=0 if i < 2 else 1,
            walker_idx=i if i < 2 else i - 2,
        )
        for i in range(n_walkers)
    ]
    state = OneOPESRunState(
        replicas=replicas,
        completed_round=0,
        exchange_round=0,
        replica0_terminals=[],
        replica0_samples=[],
        all_replica_samples=[],
        progress=OneOPESProgress(
            n_shoot=0,
            n_shoot_accepted=0,
            n_exchange=0,
            n_exchange_accepted=0,
            per_replica=[],
        ),
    )
    calls: list[tuple[int, ...]] = []

    def cv_fn(coords: torch.Tensor) -> torch.Tensor:
        calls.append(tuple(coords.shape))
        return _batch_safe_terminal_x_cv(coords)

    terminals_host = torch.stack([rep.path.terminal.reshape(2, 3) for rep in replicas])
    before_rng = torch.get_rng_state().clone()
    _maybe_collect_replica0(
        state,
        cv_fn,
        mc_step=1,
        collect_replica0_interval=1,
        leading_ndim=1,
        record_terminal_clash_count=False,
        terminals_host=terminals_host,
    )
    assert torch.equal(before_rng, torch.get_rng_state())
    assert calls == [(n_walkers, 2, 3)]
    assert len(state.replica0_samples) == 2
    assert len(state.all_replica_samples) == n_walkers
    for slot, terminal in enumerate(state.replica0_terminals):
        assert torch.equal(terminal, replicas[slot].path.terminal.reshape_as(terminal))
        assert terminal.untyped_storage().nbytes() == terminal.numel() * terminal.element_size()
        assert terminal.storage_offset() == 0
    retained = [t.clone() for t in state.replica0_terminals]
    terminals_host.add_(10)
    assert all(torch.equal(a, b) for a, b in zip(retained, state.replica0_terminals, strict=True))
    serial = [_batch_safe_terminal_x_cv(rep.path.terminal) for rep in replicas]
    for sample, expected in zip(state.all_replica_samples, serial, strict=True):
        assert sample.cv[0] == pytest.approx(float(expected))

