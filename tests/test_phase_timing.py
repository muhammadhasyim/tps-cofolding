"""Round phase timers, round observers, and the host-read regression guard."""

from __future__ import annotations

import json
import random

import torch

from tps_cofolding.evaluation.tps import phase_timing
from tps_cofolding.evaluation.tps.phase_timing import (
    NESTED_PHASES,
    ROUND_PHASES,
    RoundPhaseTimer,
    counting_host_reads,
    get_round_timer,
    phase_timing_enabled,
    record_host_read,
    set_round_timer,
    total_host_reads,
)
from tps_cofolding.evaluation.tps.replica_config import ReplicaConfig
from tps_cofolding.evaluation.tps.replica_exchange import (
    ScaledExploreBias,
    advance_oneopes_round,
    init_oneopes_state,
)
from tests.test_score_tempering_sde import ScoreTemperingFakeKernel

from tests.test_replica_exchange import MockBias
from tests.test_tps_loop import LoopFakeKernel, _always_reactive, _terminal_x_cv


def test_disabled_timer_records_nothing() -> None:
    timer = RoundPhaseTimer(enabled=False)
    with timer.phase("shoot"):
        pass
    timer.count("chunks", 4)
    timer.note(move="shoot")
    assert timer.finish_round(1) is None
    assert timer.rounds == []


def test_enabled_timer_records_move_note() -> None:
    timer = RoundPhaseTimer(enabled=True)
    with timer.phase("shoot"):
        pass
    timer.note(move="reshuffle")
    record = timer.finish_round(1, wall_s=0.5)
    assert record is not None
    assert record["move"] == "reshuffle"
    assert record["wall_s"] == 0.5


def test_enabled_timer_splits_phases_and_resets_between_rounds() -> None:
    timer = RoundPhaseTimer(enabled=True)
    for phase in ("shoot", "exchange", "collect"):
        with timer.phase(phase):
            pass
    timer.count("suffix_chunks", 1)
    first = timer.finish_round(7)

    assert first is not None
    assert first["mc_step"] == 7
    assert set(first["phases"]) == {"shoot", "exchange", "collect"}
    assert first["counters"] == {"suffix_chunks": 1}
    assert all(first["phases"][p]["calls"] == 1 for p in first["phases"])

    with timer.phase("shoot"):
        pass
    second = timer.finish_round(8)
    assert second is not None
    assert set(second["phases"]) == {"shoot"}
    assert second["counters"] == {}
    assert len(timer.rounds) == 2


def test_phase_order_and_nesting_contract() -> None:
    """``deposit`` runs inside ``shoot``, so round totals must not count it twice."""
    assert NESTED_PHASES <= set(ROUND_PHASES)
    timer = RoundPhaseTimer(enabled=True)
    with timer.phase("shoot"):
        with timer.phase("deposit"):
            pass
    record = timer.finish_round(1)
    assert record is not None
    assert "deposit" in record["phases"]
    shoot_wall = record["phases"]["shoot"]["wall_ms"]
    assert record["round_wall_ms"] == shoot_wall


def test_timer_writes_one_jsonl_record_per_round(tmp_path) -> None:
    path = tmp_path / "phase_timing.jsonl"
    timer = RoundPhaseTimer(enabled=True, jsonl_path=path)
    for step in (1, 2, 3):
        with timer.phase("shoot"):
            pass
        timer.finish_round(step)

    lines = path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 3
    assert [json.loads(line)["mc_step"] for line in lines] == [1, 2, 3]


def test_summary_averages_over_rounds() -> None:
    timer = RoundPhaseTimer(enabled=True)
    for step in (1, 2):
        with timer.phase("shoot"):
            pass
        with timer.phase("exchange"):
            pass
        timer.finish_round(step)
    summary = timer.summary()
    assert set(summary) == {"shoot", "exchange"}
    assert summary["shoot"]["calls_per_round"] == 1.0


def test_phase_timing_enabled_restores_previous_timer(monkeypatch) -> None:
    monkeypatch.delenv("TPS_PHASE_TIMING", raising=False)
    set_round_timer(None)
    before = get_round_timer()
    assert before.enabled is False
    with phase_timing_enabled() as timer:
        assert get_round_timer() is timer
        assert timer.enabled is True
    assert get_round_timer() is before


def test_round_observers_fire_and_survive_a_broken_probe() -> None:
    seen: list[int] = []

    def boom(_step: int) -> None:
        raise RuntimeError("probe failure must not kill the study")

    phase_timing.add_round_observer(boom)
    phase_timing.add_round_observer(seen.append)
    try:
        phase_timing.notify_round_complete(11)
    finally:
        phase_timing.remove_round_observer(boom)
        phase_timing.remove_round_observer(seen.append)
    assert seen == [11]


def test_host_read_counter_is_inert_outside_the_context() -> None:
    record_host_read("nowhere")
    with counting_host_reads() as counts:
        record_host_read("here", 3)
        record_host_read("here")
    assert counts == {"here": 4}
    assert total_host_reads(counts) == 4


def _oneopes_state(n_replicas: int, kernel: LoopFakeKernel):
    shared = MockBias(scale=0.1)
    return init_oneopes_state(
        kernel,
        _terminal_x_cv,
        tuple(
            ReplicaConfig(kbt=1.0, bias_scale=float(i + 1)) for i in range(n_replicas)
        ),
        explore_biases=tuple(
            ScaledExploreBias(shared, bias_scale=float(i + 1))
            for i in range(n_replicas)
        ),
    )


def _host_reads_for_round(n_replicas: int) -> int:
    kernel = LoopFakeKernel()
    state = _oneopes_state(n_replicas, kernel)
    with counting_host_reads() as counts:
        advance_oneopes_round(
            state,
            mc_step=1,
            kernel=kernel,
            cv_fn=_terminal_x_cv,
            exchange_interval=1,
            reactivity_fn=_always_reactive,
            rng=random.Random(0),
            collect_replica0_interval=1,
        )
    return total_host_reads(counts)


def test_per_round_host_reads_do_not_scale_with_replica_count() -> None:
    """Regression guard: per-round device->host syncs stay O(1) in ladder size."""
    small = _host_reads_for_round(4)
    large = _host_reads_for_round(16)
    assert small > 0, "expected the instrumented sync sites to fire"
    assert large == small


def _score_tempering_host_reads(n_replicas: int) -> int:
    kernel = ScoreTemperingFakeKernel()
    configs = tuple(
        ReplicaConfig(kbt=2.5, score_scale=1.0 - 0.01 * i)
        for i in range(n_replicas)
    )
    state = init_oneopes_state(
        kernel,
        lambda x: torch.zeros(x.shape[0] if x.ndim > 2 else 1),
        configs,
        explore_bias=MockBias(scale=0.0),
        score_tempering=True,
    )
    with counting_host_reads() as counts:
        advance_oneopes_round(
            state,
            mc_step=1,
            kernel=kernel,
            cv_fn=lambda x: torch.zeros(x.shape[0] if x.ndim > 2 else 1),
            exchange_interval=1,
            reactivity_fn=_always_reactive,
            rng=random.Random(0),
            collect_replica0_interval=1,
            score_tempering=True,
            tempering_mode="score_tempering",
        )
    return total_host_reads(counts)


def test_of3p_score_tempering_host_reads_do_not_scale_with_replica_count() -> None:
    """OF3p / score-tempering shoot uses the same O(1) host-read budget."""
    small = _score_tempering_host_reads(4)
    large = _score_tempering_host_reads(16)
    assert small > 0, "expected the instrumented OF3p-path sync sites to fire"
    assert large == small


def test_finish_round_and_summary_tolerate_single_phase_mixture_rounds() -> None:
    """Mixture rounds where a round runs only local-move or only exchange must
    not crash finish_round/summary, and must produce sane (non-negative,
    finite) aggregates even though "shoot"/"exchange" are missing from some
    rounds' ``phases`` dicts.
    """
    kernel = LoopFakeKernel()
    state = _oneopes_state(3, kernel)
    rng = random.Random(3)
    n_rounds = 20
    with phase_timing_enabled() as timer:
        for mc_step in range(1, n_rounds + 1):
            advance_oneopes_round(
                state,
                mc_step=mc_step,
                kernel=kernel,
                cv_fn=_terminal_x_cv,
                exchange_interval=0,
                reactivity_fn=_always_reactive,
                reshuffle_prob=0.3,
                move_schedule="mixture",
                exchange_prob=0.4,
                rng=rng,
                collect_replica0_interval=1,
            )
            record = timer.finish_round(mc_step)
            assert record is not None
            # Each mixture round runs exactly one of {"shoot"/"reshuffle" via
            # the "shoot" phase (which may also record the nested "deposit"
            # phase), "exchange"} plus the always-on "collect".
            assert set(record["phases"]) <= {"shoot", "deposit", "exchange", "collect"}
            assert "collect" in record["phases"]

    # Confirm the run actually mixed phases across rounds (not a vacuous
    # single-branch pass): some rounds ran "shoot", others ran "exchange".
    phase_sets = [frozenset(r["phases"]) for r in timer.rounds]
    assert any("shoot" in s for s in phase_sets)
    assert any("exchange" in s for s in phase_sets)
    assert len(timer.rounds) == n_rounds

    summary = timer.summary()
    assert set(summary) <= {"shoot", "deposit", "exchange", "collect"}
    for name, stats in summary.items():
        for key in ("device_ms_per_round", "wall_ms_per_round", "calls_per_round"):
            value = stats[key]
            assert value == value  # not NaN
            assert value >= 0.0
            assert value != float("inf")
        # calls_per_round averages over every round, including rounds that
        # skipped this phase, so it must be <= 1 (at most one call/round).
        assert stats["calls_per_round"] <= 1.0


def test_advance_round_records_every_active_phase() -> None:
    kernel = LoopFakeKernel()
    state = _oneopes_state(3, kernel)
    with phase_timing_enabled() as timer:
        advance_oneopes_round(
            state,
            mc_step=1,
            kernel=kernel,
            cv_fn=_terminal_x_cv,
            exchange_interval=1,
            reactivity_fn=_always_reactive,
            rng=random.Random(0),
            collect_replica0_interval=1,
        )
        record = timer.finish_round(1)

    assert record is not None
    assert {"shoot", "exchange", "collect"} <= set(record["phases"])
    assert record["move"] == "shoot"
    assert torch.is_tensor(state.replicas[0].path.trajectory)
