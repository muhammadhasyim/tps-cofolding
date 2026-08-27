"""Reversibility/invariance contract tests for the mixture-round move schedule.

Covers the 13 required behaviours from ``.superpowers/sdd/task-10-brief.md``.
Where a small finite-state toy suffices, we build the exact transition
matrix from the *same* production formulas that drive the real Monte Carlo
chain (``MockBias.compute_acceptance_factor``, ``replica_swap_log_accepts``,
``_draw_round_move``'s categorical weights) rather than re-deriving the
Metropolis/Eq. 3 algebra from scratch -- see :func:`_local_move_matrix` and
:func:`_swap_probability` docstrings. This mirrors ``tests/test_mw_detailed_balance.py``'s
style: small explicit fixtures, exact algebraic identities, no giant
stochastic simulations except where the brief explicitly asks for Monte
Carlo tolerance (move frequencies, item 3).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import yaml

from tps_cofolding.evaluation.tps.kernel import TPSPath
from tps_cofolding.evaluation.tps.oneopes_checkpoint import (
    pack_run_state_payload,
    unpack_run_state_payload,
)
from tps_cofolding.evaluation.tps.replica_config import RegrowExchangeConfig, ReplicaConfig
from tps_cofolding.evaluation.tps.replica_exchange import (
    OneOPESRunState,
    ReplicaState,
    _draw_round_move,
    _replica_accept_factors,
    advance_oneopes_round,
    init_oneopes_state,
    replica_swap_log_accepts,
)
from tps_cofolding.evaluation.tps.studies.oneopes import load_campaign_yaml, run_oneopes_study
from tps_cofolding.paths import repo_root
from tps_cofolding.physics.bias.checkpoint import BiasGraphCheckpoint

from tests.conftest import require_repo_path
from tests.test_replica_exchange import MockBias, _independent_state, _mixture_state
from tests.test_tps_loop import LoopFakeKernel, _always_reactive, _terminal_x_cv

# ---------------------------------------------------------------------------
# Item 1/9/10 toy: a 2-replica / 4-state finite chain driven through the real
# batched cross-replica shoot + swap code paths.
# ---------------------------------------------------------------------------


@dataclass
class FlipKernel:
    """A one-step kernel whose only candidate flips the committed bit.

    ``n_steps=1`` means ``_shoot_replicas_cross_batched`` never calls
    ``_sample_shoot_index`` (the shoot point is forced to ``k = L = 1``), so
    ``generate_suffix`` always regenerates zero extra frames and the sole
    candidate terminal is the deterministic bit-flip below. Paired with
    :class:`~tests.test_replica_exchange.MockBias`, whose
    ``compute_acceptance_factor`` already implements the (unclipped)
    Metropolis ratio, this gives a fully-enumerable but real-code-driven
    2-state-per-replica chain.
    """

    n_steps: int = 1

    @property
    def device(self) -> torch.device:
        return torch.device("cpu")

    def generate_path(
        self,
        *,
        batch_size: int = 1,
        score_scale: float | torch.Tensor = 1.0,
        noise_scale: float | torch.Tensor = 1.0,
        guide_fn: object | None = None,
    ) -> TPSPath:
        del score_scale, noise_scale, guide_fn
        traj = torch.zeros(self.n_steps + 1, batch_size, 1, 3, dtype=torch.float64)
        sigmas = torch.linspace(1.0, 0.5, self.n_steps + 1, dtype=torch.float64)
        return TPSPath(trajectory=traj, sigmas=sigmas)

    def generate_suffix(
        self,
        x_k: torch.Tensor,
        start_step: int,
        *,
        batch_size: int | None = None,
        score_scale: float | torch.Tensor = 1.0,
        noise_scale: float | torch.Tensor = 1.0,
        guide_fn: object | None = None,
    ) -> TPSPath:
        del start_step, batch_size, score_scale, noise_scale, guide_fn
        frame = x_k.clone()
        frame[..., 0, 0] = 1.0 - x_k[..., 0, 0]
        return TPSPath(
            trajectory=frame.unsqueeze(0),
            sigmas=torch.tensor([0.5], dtype=torch.float64),
        )


#: MockBias.compute_acceptance_factor returns exp(-(V(new) - V(old))) with no
#: kBT division of its own, i.e. it already treats V as being in kBT units.
#: The real Eq. 3 swap term divides by ``left.config.kbt`` (see
#: ``_bias_swap_log_accepts``), so kbt=1 here is what keeps the local-move and
#: swap kernels sharing one common stationary product measure; any other kbt
#: would silently rescale the swap's implied target distribution relative to
#: the shoot stage's, breaking detailed balance for reasons that have nothing
#: to do with move-schedule correctness.
TOY_KBT = 1.0
TOY_STATES: tuple[tuple[float, float], ...] = ((0.0, 0.0), (0.0, 1.0), (1.0, 0.0), (1.0, 1.0))


def _toy_biases() -> tuple[MockBias, MockBias]:
    """Two distinct per-replica biases so Eq. 3 swap does not vanish trivially."""
    return MockBias(scale=0.8), MockBias(scale=-0.5)


def _toy_path(x: float) -> TPSPath:
    traj = torch.zeros(2, 1, 1, 3, dtype=torch.float64)
    traj[-1, 0, 0, 0] = float(x)
    return TPSPath(trajectory=traj, sigmas=torch.tensor([1.0, 0.5], dtype=torch.float64))


def _toy_replica(x: float, bias: MockBias, *, kbt: float = TOY_KBT) -> ReplicaState:
    return ReplicaState(
        config=ReplicaConfig(kbt=kbt, score_scale=1.0),
        path=_toy_path(x),
        cv_committed=torch.tensor([float(x)], dtype=torch.float64),
        explore_bias=bias,
    )


def _toy_state(
    x0: float, x1: float, bias0: MockBias, bias1: MockBias, *, kbt: float = TOY_KBT,
) -> OneOPESRunState:
    return init_oneopes_state(
        FlipKernel(),
        _terminal_x_cv,
        (ReplicaConfig(kbt=kbt, score_scale=1.0), ReplicaConfig(kbt=kbt, score_scale=1.0)),
        explore_biases=(bias0, bias1),
        init_paths=(_toy_path(x0), _toy_path(x1)),
    )


def _pi_marginal(bias: MockBias) -> tuple[float, float]:
    """Exact per-replica stationary probabilities ``(pi(0), pi(1))``.

    ``compute_acceptance_factor(0, 1)`` is the *unclipped* Metropolis ratio
    ``exp(-(V(1)-V(0)))``, which by construction equals ``pi(1)/pi(0)`` for
    the Metropolis chain that uses this same factor (clipped to
    ``min(1, .)``) as its accept probability. Using the real function here
    (rather than re-deriving ``V`` by hand) is what keeps this "exact
    enumeration from the real formulas" rather than a from-scratch recompute.
    """
    ratio = float(bias.compute_acceptance_factor(0.0, 1.0))
    pi0 = 1.0 / (1.0 + ratio)
    return pi0, ratio * pi0


def _local_kernel_1d(bias: MockBias) -> torch.Tensor:
    """One replica's local-move (shoot) kernel, a ``(2, 2)`` matrix."""
    p01 = min(1.0, float(bias.compute_acceptance_factor(0.0, 1.0)))
    p10 = min(1.0, float(bias.compute_acceptance_factor(1.0, 0.0)))
    return torch.tensor([[1.0 - p01, p01], [p10, 1.0 - p10]], dtype=torch.float64)


def _local_move_matrix(bias0: MockBias, bias1: MockBias) -> torch.Tensor:
    """Batched cross-replica local move ``L``, a ``(4, 4)`` matrix over ``TOY_STATES``.

    The real ``_shoot_replicas_cross_batched`` proposes the same deterministic
    flip for every replica and accepts/rejects each replica independently
    (``_metropolis_mask`` draws one uniform per row), so the joint kernel
    factors exactly as the product of the two per-replica kernels below.
    """
    l0, l1 = _local_kernel_1d(bias0), _local_kernel_1d(bias1)
    mat = torch.zeros(4, 4, dtype=torch.float64)
    for xi, (x0, x1) in enumerate(TOY_STATES):
        for yi, (y0, y1) in enumerate(TOY_STATES):
            mat[xi, yi] = l0[int(x0), int(y0)] * l1[int(x1), int(y1)]
    return mat


def _swap_log_accept(x0: float, x1: float, bias0: MockBias, bias1: MockBias, *, kbt: float) -> float:
    """The real Eq. 3 swap ``log_accept`` for proposing to exchange the pair."""
    replicas = [_toy_replica(x0, bias0, kbt=kbt), _toy_replica(x1, bias1, kbt=kbt)]
    _, log_accepts = replica_swap_log_accepts(
        replicas,
        exchange_round=0,
        explore_bias=None,
        cv_fn=_terminal_x_cv,
        pairs=[(0, 1)],
    )
    return float(log_accepts[0])


def _swap_matrix(bias0: MockBias, bias1: MockBias, *, kbt: float = TOY_KBT) -> torch.Tensor:
    """Swap-sweep kernel ``S`` over ``TOY_STATES`` (identity when ``x0 == x1``)."""
    mat = torch.zeros(4, 4, dtype=torch.float64)
    for xi, (x0, x1) in enumerate(TOY_STATES):
        if x0 == x1:
            mat[xi, xi] = 1.0
            continue
        p_swap = min(1.0, math.exp(_swap_log_accept(x0, x1, bias0, bias1, kbt=kbt)))
        yi = TOY_STATES.index((x1, x0))
        mat[xi, yi] = p_swap
        mat[xi, xi] = 1.0 - p_swap
    return mat


def _stationary_pi(bias0: MockBias, bias1: MockBias) -> torch.Tensor:
    pi0 = _pi_marginal(bias0)
    pi1 = _pi_marginal(bias1)
    return torch.tensor(
        [pi0[int(x0)] * pi1[int(x1)] for x0, x1 in TOY_STATES],
        dtype=torch.float64,
    )


def _assert_detailed_balance(pi: torch.Tensor, mat: torch.Tensor, *, atol: float = 1e-10) -> None:
    flux = pi.unsqueeze(1) * mat
    assert torch.allclose(flux, flux.T, atol=atol), (flux, flux.T)


def _assert_invariant(pi: torch.Tensor, mat: torch.Tensor, *, atol: float = 1e-10) -> None:
    assert torch.allclose(pi @ mat, pi, atol=atol), (pi @ mat, pi)


# ---------------------------------------------------------------------------
# Item 1: exact enumeration of R^mix; composed violates pairwise DB.
# ---------------------------------------------------------------------------


def test_exact_enumeration_mixture_round_satisfies_detailed_balance() -> None:
    """``R^mix`` on the 4-state toy is exactly detailed-balanced and Pi-invariant."""
    bias0, bias1 = _toy_biases()
    exchange_prob = 0.4
    pi = _stationary_pi(bias0, bias1)
    local = _local_move_matrix(bias0, bias1)
    swap = _swap_matrix(bias0, bias1)
    r_mix = (1.0 - exchange_prob) * local + exchange_prob * swap

    assert torch.allclose(r_mix.sum(dim=1), torch.ones(4, dtype=torch.float64))
    _assert_detailed_balance(pi, r_mix)
    _assert_invariant(pi, r_mix)


def test_exact_enumeration_composed_round_is_invariant_but_not_reversible() -> None:
    """Composed mode (shoot-stage runs, *then* the exchange sweep) is a known,
    deliberate non-reversible construction: it still preserves Pi (each stage
    individually does), but pairwise detailed balance -- comparing R(x, y)
    against R(y, x) for the *same* composed operator -- fails. This is not a
    bug; it is exactly the documented "composition order" defect Task 8/8-fix
    pinned for the legacy path, and ``advance_oneopes_round``'s code order
    (shoot stage, then exchange sweep) matches ``R = L . S`` below.
    """
    bias0, bias1 = _toy_biases()
    pi = _stationary_pi(bias0, bias1)
    local = _local_move_matrix(bias0, bias1)
    swap = _swap_matrix(bias0, bias1)
    composed = local @ swap  # shoot stage first, exchange sweep second

    _assert_invariant(pi, composed)

    flux = pi.unsqueeze(1) * composed
    assert not torch.allclose(flux, flux.T, atol=1e-9), (
        "composed-mode R is expected to violate pairwise detailed balance; "
        "if this now holds exactly, the deliberate non-reversibility "
        "documented in the theory appendix may have changed."
    )


# ---------------------------------------------------------------------------
# Item 2: common-randomness lemma and its converse.
# ---------------------------------------------------------------------------


def test_common_randomness_state_independent_shared_draw_preserves_invariance() -> None:
    """A coin shared by both replicas, drawn before either replica's state is
    touched, mixes two individually Pi-reversible per-round kernels (the real
    local-move kernel, and the identity "no move" kernel) -- so the shared
    round is itself exactly Pi-reversible, regardless of which arm the shared
    coin lands on.
    """
    bias0, bias1 = _toy_biases()
    pi = _stationary_pi(bias0, bias1)
    local = _local_move_matrix(bias0, bias1)
    identity = torch.eye(4, dtype=torch.float64)

    p_a = 0.5  # state-independent: the coin is drawn once, before x is read
    shared = p_a * local + (1.0 - p_a) * identity

    _assert_detailed_balance(pi, shared)
    _assert_invariant(pi, shared)


def test_common_randomness_state_dependent_shared_draw_breaks_reversibility() -> None:
    """Converse of the lemma: choosing the "shared" arm as a function of the
    *current* state (here: replica 0's own bit) rather than independently of
    it breaks detailed balance measurably -- probability flows from a state
    into a neighbour that can never flow back.
    """
    bias0, bias1 = _toy_biases()
    pi = _stationary_pi(bias0, bias1)
    local = _local_move_matrix(bias0, bias1)

    # Mode is A (apply the real local move to both replicas) exactly when
    # replica 0's bit is 0, else B (identity) -- a deterministic function of
    # x, violating the "drawn before either replica's state is touched"
    # hypothesis.
    bad = torch.zeros(4, 4, dtype=torch.float64)
    for xi, (x0, _x1) in enumerate(TOY_STATES):
        if x0 == 0.0:
            bad[xi] = local[xi]
        else:
            bad[xi, xi] = 1.0

    flux = pi.unsqueeze(1) * bad
    violations = (flux - flux.T).abs()
    assert float(violations.max()) > 1e-6, (
        "expected the state-dependent shared draw to break detailed balance"
    )
    # Concretely: from x=(0, 0) the state-A branch (the real local move) can
    # reach y=(1, 1) with nonzero probability, but the reverse y -> x is
    # impossible (y0=1 forces mode B, the identity), so probability flows one
    # way only.
    x_idx = TOY_STATES.index((0.0, 0.0))
    y_idx = TOY_STATES.index((1.0, 1.0))
    assert float(flux[x_idx, y_idx]) > 0.0
    assert float(flux[y_idx, x_idx]) == 0.0


# ---------------------------------------------------------------------------
# Item 3: move frequencies within Monte Carlo tolerance for campaign defaults.
# ---------------------------------------------------------------------------


def test_move_frequencies_match_campaign_defaults_within_mc_tolerance() -> None:
    """``reshuffle_prob=0.35``, ``exchange_prob=0.5``, no regrow ->
    ``(exchange, reshuffle, shoot) = (0.5, 0.175, 0.325)``, driven through the
    real ``advance_oneopes_round`` loop (spying on ``_draw_round_move`` for
    the label, per the brief's suggestion) rather than re-deriving the
    categorical weights.
    """
    from tps_cofolding.evaluation.tps import replica_exchange as re_mod

    reshuffle_prob = 0.35
    exchange_prob = 0.5
    n_rounds = 20_000
    counts = {"reshuffle": 0, "shoot": 0, "exchange": 0}

    real_draw = re_mod._draw_round_move

    def _spy(*args, **kwargs):
        move = real_draw(*args, **kwargs)
        counts[move] += 1
        return move

    kernel, state = _mixture_state(n_replicas=3)
    rng = random.Random(2024)
    with patch.object(re_mod, "_draw_round_move", side_effect=_spy):
        for mc_step in range(1, n_rounds + 1):
            advance_oneopes_round(
                state,
                mc_step=mc_step,
                kernel=kernel,
                cv_fn=_terminal_x_cv,
                exchange_interval=0,
                reactivity_fn=_always_reactive,
                reshuffle_prob=reshuffle_prob,
                move_schedule="mixture",
                exchange_prob=exchange_prob,
                rng=rng,
                collect_replica0_interval=1,
            )

    expected = {"exchange": 0.5, "reshuffle": 0.175, "shoot": 0.325}
    assert sum(counts.values()) == n_rounds
    for name, p in expected.items():
        se = math.sqrt(p * (1.0 - p) / n_rounds)
        tol = 5.0 * se
        empirical = counts[name] / n_rounds
        assert abs(empirical - p) < tol, (name, empirical, p, tol)


# ---------------------------------------------------------------------------
# Item 4: no deposit on a mixture round whose drawn move is "exchange".
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("deposit_timing", ["inline", "end_of_round"])
def test_no_deposit_on_exchange_only_round(deposit_timing: str) -> None:
    """A mixture round that draws "exchange" must not touch any bias kernel
    count, under either deposit timing (the shoot stage never runs, so
    neither the inline nor the end-of-round deposit path fires).
    """
    kernel, state = _independent_state(n_replicas=2)
    before = [rep.explore_bias.n_kernels for rep in state.replicas]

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
            reactivity_fn=_always_reactive,
            rng=random.Random(0),
            collect_replica0_interval=1,
            move_schedule="mixture",
            exchange_prob=0.5,
            deposit_timing=deposit_timing,
        )

    after = [rep.explore_bias.n_kernels for rep in state.replicas]
    assert after == before
    assert state.progress.n_local_rounds == 0


# ---------------------------------------------------------------------------
# Item 5: exchange_round advances only on exchange rounds; checkpoint round trip.
# ---------------------------------------------------------------------------


def test_exchange_round_advances_only_on_exchange_rounds_and_survives_checkpoint() -> None:
    kernel, state = _mixture_state(n_replicas=3)
    rng = random.Random(11)
    seen: list[tuple[str, int]] = []
    for mc_step in range(1, 13):
        before = state.exchange_round
        move_kind_holder: list[str] = []
        from tps_cofolding.evaluation.tps import replica_exchange as re_mod

        real_draw = re_mod._draw_round_move

        def _spy(*args, **kwargs):
            move = real_draw(*args, **kwargs)
            move_kind_holder.append(move)
            return move

        with patch.object(re_mod, "_draw_round_move", side_effect=_spy):
            advance_oneopes_round(
                state,
                mc_step=mc_step,
                kernel=kernel,
                cv_fn=_terminal_x_cv,
                exchange_interval=0,
                reactivity_fn=_always_reactive,
                reshuffle_prob=0.0,
                move_schedule="mixture",
                exchange_prob=0.5,
                rng=rng,
                collect_replica0_interval=1,
            )
        after = state.exchange_round
        seen.append((move_kind_holder[0], after - before))

    for move, delta in seen:
        if move == "exchange":
            assert delta == 1
        else:
            assert delta == 0
    assert any(move == "exchange" for move, _ in seen)
    assert any(move != "exchange" for move, _ in seen)

    bias_graph = BiasGraphCheckpoint(
        nodes={},
        replica_slots=[{"explore": None, "multithermal": None, "aux": []} for _ in state.replicas],
    )
    payload = pack_run_state_payload(state, bias_graph=bias_graph)
    restored, _ = unpack_run_state_payload(payload)
    assert restored.exchange_round == state.exchange_round
    assert restored.completed_round == state.completed_round


# ---------------------------------------------------------------------------
# Item 6: one bias state per round; never mid-round under mixture+end_of_round;
# does advance mid-round (shoot stage before exchange) under composed+inline.
# ---------------------------------------------------------------------------


class _OrderedBias(MockBias):
    """Tracks a monotone ordinal for every deposit, shared across a clock."""

    def __init__(self, clock: list[str], **kwargs) -> None:
        super().__init__(**kwargs)
        self._clock = clock

    def update(self, cv_committed, mc_step: int) -> None:
        super().update(cv_committed, mc_step)
        self._clock.append("deposit")

    def update_batch(self, cv_committed, mc_step: int, **kwargs) -> None:
        super().update_batch(cv_committed, mc_step, **kwargs)
        self._clock.append("deposit")


def test_bias_advances_at_most_once_and_never_mid_round_under_mixture_end_of_round() -> None:
    """Under ``mixture``, ``_draw_round_move`` picks exactly one move per
    round, so the shoot stage and the exchange sweep are mutually exclusive
    within a round -- there is no "mid-round" position for a deposit to sit
    at relative to an exchange that never runs in that same round. This test
    pins exactly that mutual exclusion (at most one deposit per round, never
    sharing a round with an exchange), which is what makes item 9's per-move
    detailed-balance audit meaningful: each round runs one Pi-reversible
    kernel, never a partial mix of two.
    """
    clock: list[str] = []
    kernel = LoopFakeKernel()
    bias0 = _OrderedBias(clock, scale=0.1)
    bias1 = _OrderedBias(clock, scale=0.2)
    state = init_oneopes_state(
        kernel,
        _terminal_x_cv,
        (ReplicaConfig(kbt=1.0), ReplicaConfig(kbt=1.0)),
        explore_biases=(bias0, bias1),
    )

    n_rounds_with_deposit = 0
    n_rounds_with_exchange = 0
    for mc_step in range(1, 41):
        clock.clear()

        def _mark_exchange_start(*_a, **_k):
            clock.append("exchange_start")
            return []

        with patch(
            "tps_cofolding.evaluation.tps.replica_exchange.attempt_replica_swaps_batched",
            side_effect=_mark_exchange_start,
        ):
            advance_oneopes_round(
                state,
                mc_step=mc_step,
                kernel=kernel,
                cv_fn=_terminal_x_cv,
                exchange_interval=0,
                reactivity_fn=_always_reactive,
                reshuffle_prob=0.0,
                move_schedule="mixture",
                exchange_prob=0.5,
                rng=random.Random(mc_step),
                collect_replica0_interval=1,
                deposit_timing="end_of_round",
            )
        n_deposit_events = clock.count("deposit")
        assert n_deposit_events <= 2  # at most one update() per replica per round
        has_exchange = "exchange_start" in clock
        has_deposit = n_deposit_events > 0
        assert not (has_exchange and has_deposit), (
            "mixture rounds must never deposit and exchange in the same round"
        )
        n_rounds_with_deposit += int(has_deposit)
        n_rounds_with_exchange += int(has_exchange)

    assert n_rounds_with_deposit > 0
    assert n_rounds_with_exchange > 0


def test_bias_advances_mid_round_under_composed_inline_default() -> None:
    """The legacy composed+inline default deposits during the shoot stage,
    strictly before the exchange sweep runs in the same round -- this is
    "Defect 3" from the plan, pinned here as a known, deliberate property of
    the legacy path (not a regression to fix).
    """
    clock: list[str] = []
    kernel = LoopFakeKernel()
    bias0 = _OrderedBias(clock, scale=0.1)
    bias1 = _OrderedBias(clock, scale=0.2)
    state = init_oneopes_state(
        kernel,
        _terminal_x_cv,
        (ReplicaConfig(kbt=1.0), ReplicaConfig(kbt=1.0)),
        explore_biases=(bias0, bias1),
    )

    saw_deposit_before_exchange = False
    for mc_step in range(1, 6):
        clock.clear()

        def _mark_exchange_start(*_a, **_k):
            clock.append("exchange_start")
            return []

        with patch(
            "tps_cofolding.evaluation.tps.replica_exchange.attempt_replica_swaps_batched",
            side_effect=_mark_exchange_start,
        ):
            advance_oneopes_round(
                state,
                mc_step=mc_step,
                kernel=kernel,
                cv_fn=_terminal_x_cv,
                exchange_interval=1,  # composed: exchange sweep runs every round
                reactivity_fn=_always_reactive,
                rng=random.Random(mc_step),
                collect_replica0_interval=1,
                # move_schedule/deposit_timing omitted -> "composed"/"inline" defaults
            )
        if "exchange_start" in clock and "deposit" in clock:
            idx = clock.index("exchange_start")
            if clock[:idx].count("deposit") > 0:
                saw_deposit_before_exchange = True

    assert saw_deposit_before_exchange, (
        "expected the composed+inline default to deposit during the shoot "
        "stage, strictly before the exchange sweep, in at least one round"
    )


# ---------------------------------------------------------------------------
# Item 7: deferred deposit equivalence (end_of_round vs inline).
# ---------------------------------------------------------------------------


def test_deferred_deposit_equivalence_same_count_and_mc_step_values() -> None:
    """``end_of_round`` and ``inline`` deposit the same number of times, with
    the same ``mc_step`` on each call, over many mixture rounds (which do mix
    in exchange-only rounds where neither timing deposits at all).
    """
    n_rounds = 60

    def _run(deposit_timing: str) -> list[list[float]]:
        kernel = LoopFakeKernel()
        bias0 = MockBias(scale=0.1)
        bias1 = MockBias(scale=0.2)
        state = init_oneopes_state(
            kernel,
            _terminal_x_cv,
            (ReplicaConfig(kbt=1.0), ReplicaConfig(kbt=1.0)),
            explore_biases=(bias0, bias1),
        )
        rng = random.Random(99)
        for mc_step in range(1, n_rounds + 1):
            advance_oneopes_round(
                state,
                mc_step=mc_step,
                kernel=kernel,
                cv_fn=_terminal_x_cv,
                exchange_interval=0,
                reactivity_fn=_always_reactive,
                reshuffle_prob=0.0,
                move_schedule="mixture",
                exchange_prob=0.5,
                rng=rng,
                collect_replica0_interval=1,
                deposit_timing=deposit_timing,
            )
        return [rep.explore_bias.updates for rep in state.replicas]

    updates_inline = _run("inline")
    updates_end = _run("end_of_round")

    for inline_updates, end_updates in zip(updates_inline, updates_end, strict=True):
        assert len(inline_updates) == len(end_updates)
        assert len(inline_updates) > 0
        assert len(inline_updates) < n_rounds  # some rounds are exchange-only
        assert inline_updates == pytest.approx(end_updates)


# ---------------------------------------------------------------------------
# Item 8: shared-explore bias deposits atomically once per round, regardless
# of deposit_timing (reframing the plan's "rung i+1 sees rung i's update"
# wording, which does not apply to genuinely shared bias objects -- see
# ``deposit_bias_buckets``/``batched_deposit_slots``, which route every
# shared bucket through exactly one ``update_batch`` call per round).
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("deposit_timing", ["inline", "end_of_round"])
def test_shared_explore_bias_deposits_exactly_once_per_round(deposit_timing: str) -> None:
    """A bias literally shared by every rung gets exactly one ``update_batch``
    per round under either timing -- ``deposit_bias_buckets`` groups by the
    bias's identity, not by rung, so there is no intra-round "rung i updates,
    rung i+1 sees it" drift for a shared object; the batched deposit is
    atomic. The stage-order asymmetry the plan calls "Defect 3" is a property
    of *when in the round* that one atomic deposit happens (before vs after
    the exchange sweep), which is exactly what item 6 pins.
    """
    shared = MockBias(scale=0.15)
    kernel = LoopFakeKernel()
    state = init_oneopes_state(
        kernel,
        _terminal_x_cv,
        tuple(ReplicaConfig(kbt=1.0, bias_scale=float(i + 1)) for i in range(3)),
        explore_biases=tuple(shared for _ in range(3)),
    )
    rng = random.Random(3)
    for mc_step in range(1, 11):
        advance_oneopes_round(
            state,
            mc_step=mc_step,
            kernel=kernel,
            cv_fn=_terminal_x_cv,
            exchange_interval=0,
            reactivity_fn=_always_reactive,
            reshuffle_prob=0.0,
            move_schedule="mixture",
            exchange_prob=0.5,
            rng=rng,
            collect_replica0_interval=1,
            deposit_timing=deposit_timing,
        )
        n_batch_calls_this_round = len(shared.batch_updates or [])
        assert n_batch_calls_this_round <= mc_step  # at most one new call per round
    # Some rounds drew "exchange" (no deposit at all); every other round
    # deposited the whole bucket exactly once via update_batch, never per-rung.
    assert 0 < len(shared.batch_updates or []) < 10
    for cv_batch, _mc in shared.batch_updates or []:
        assert cv_batch.shape[0] == 3  # one call covers every rung in the bucket


# ---------------------------------------------------------------------------
# Item 9: reversibility audit (local move alone, swap alone, mixture; then
# the two-round composite).
# ---------------------------------------------------------------------------


def test_reversibility_audit_local_and_swap_and_mixture_at_fixed_parity() -> None:
    """On the item-1 toy, under mixture+end_of_round, local move alone, swap
    sweep alone, and their mixture are each exactly detailed-balanced at
    fixed parity (the only parity two replicas can express: with n=2,
    ``_exchange_pair_starts`` only ever proposes the pair at even
    ``exchange_round``, matching the "fixed parity" convention baked into
    this toy).
    """
    bias0, bias1 = _toy_biases()
    pi = _stationary_pi(bias0, bias1)
    local = _local_move_matrix(bias0, bias1)
    swap = _swap_matrix(bias0, bias1)
    exchange_prob = 0.4
    r_mix = (1.0 - exchange_prob) * local + exchange_prob * swap

    _assert_detailed_balance(pi, local)
    _assert_detailed_balance(pi, swap)
    _assert_detailed_balance(pi, r_mix)


def test_reversibility_audit_two_round_composite_is_invariant() -> None:
    """Two consecutive mixture rounds, one at each swap parity (even: the
    real pair (0, 1); odd: no pair is ever proposed for n=2 replicas, so the
    exchange arm degenerates to the identity), compose to an operator that
    still preserves Pi -- exactly ``Pi R^mix_1 R^mix_0 = Pi``.

    Note on this toy's one honest limitation: because n=2 replicas gives only
    one non-trivial swap pairing, "R^mix at the flipped parity" here reduces
    to a mixture of the (Pi-reversible) local move and the (trivially
    Pi-reversible) identity, so -- unlike a >=3-replica ladder where the two
    parities use genuinely different, non-commuting pairings -- this
    particular R^mix_1 turns out to still be individually pairwise-reversible
    on its own. The one configuration in this file that is *not* individually
    reversible is the composed-mode round from item 1
    (``test_exact_enumeration_composed_round_is_invariant_but_not_reversible``),
    which is the concrete "one exception, and we know which one" this audit
    is protecting. What *does* fail here, as the executable form of "only the
    wrong parity comparison fails," is comparing the two parities against
    each other rather than each against itself (checked below).
    """
    bias0, bias1 = _toy_biases()
    pi = _stationary_pi(bias0, bias1)
    local = _local_move_matrix(bias0, bias1)
    swap_even = _swap_matrix(bias0, bias1)
    identity = torch.eye(4, dtype=torch.float64)
    exchange_prob = 0.4

    r_even = (1.0 - exchange_prob) * local + exchange_prob * swap_even
    r_odd = (1.0 - exchange_prob) * local + exchange_prob * identity

    _assert_invariant(pi, r_even)
    _assert_invariant(pi, r_odd)
    composite = r_odd @ r_even
    _assert_invariant(pi, composite)

    # Cross-parity comparison (forward flow under the odd-parity round vs.
    # reverse flow under the even-parity round) is the "wrong" comparison,
    # and it measurably fails wherever the real swap and the identity differ.
    flux_odd_forward = pi.unsqueeze(1) * r_odd
    flux_even_reverse = (pi.unsqueeze(1) * r_even).T
    assert not torch.allclose(flux_odd_forward, flux_even_reverse, atol=1e-9)


# ---------------------------------------------------------------------------
# Item 10: parallel (batched) local move == sequential local move, given the
# same underlying randomness (the disjoint-block corollary, executable).
# ---------------------------------------------------------------------------


def test_parallel_batched_local_move_matches_sequential_given_same_randomness() -> None:
    bias0, bias1 = _toy_biases()
    cv_old = torch.tensor([[0.0], [1.0]], dtype=torch.float64)
    cv_new = torch.tensor([[1.0], [0.0]], dtype=torch.float64)

    batched_factors = _replica_accept_factors(
        [bias0, bias1], cv_old, cv_new, leading_ndim=None,
    )
    sequential_factors = torch.stack(
        [
            bias0.compute_acceptance_factor(cv_old[0], cv_new[0]).reshape(()),
            bias1.compute_acceptance_factor(cv_old[1], cv_new[1]).reshape(()),
        ],
    ).to(dtype=torch.float64)
    assert torch.equal(batched_factors, sequential_factors)

    from tps_cofolding.evaluation.tps.loop import _metropolis_mask

    shared_uniforms = torch.tensor([0.13, 0.87], dtype=torch.float64)
    batched_accept, batched_log = _metropolis_mask(
        batched_factors, random.Random(0), uniforms=shared_uniforms,
    )
    sequential_accept = []
    sequential_log = []
    for i in range(2):
        acc_i, log_i = _metropolis_mask(
            sequential_factors[i : i + 1], random.Random(0), uniforms=shared_uniforms[i : i + 1],
        )
        sequential_accept.append(bool(acc_i[0]))
        sequential_log.append(float(log_i[0]))

    assert batched_accept.tolist() == sequential_accept
    assert torch.allclose(batched_log, torch.tensor(sequential_log, dtype=torch.float64))


# ---------------------------------------------------------------------------
# Item 11: generator defaults; legacy mw_r0x10 campaigns resolve to composed/inline.
# ---------------------------------------------------------------------------


def test_campaign_generators_default_to_mixture_and_end_of_round() -> None:
    """Thin confirming test: full generator coverage lives in
    ``tests/test_campaign_generator_defaults.py`` (Task 6's own suite, still
    passing per the run below); this just re-confirms one representative
    generator here so this file has direct evidence too.
    """
    from generate_matrix_campaign_yamls import mdd_campaign

    campaign = mdd_campaign("1a9u")
    assert campaign["study"]["move_schedule"] == "mixture"
    assert campaign["study"]["deposit_timing"] == "end_of_round"


_MW_R0X10_YAMLS = (
    "oneopes_chignolin_mw_r0x10.yaml",
    "oneopes_cryptic_mw_r0x10.yaml",
    "oneopes_kinase_dfg_mw_r0x10.yaml",
    "oneopes_mdd_1a9u_mw_r0x10.yaml",
    "oneopes_mek1_fzc_mw_r0x10.yaml",
)


@pytest.mark.parametrize("yaml_name", _MW_R0X10_YAMLS)
def test_mw_r0x10_yamls_have_no_move_schedule_or_deposit_timing_keys(yaml_name: str) -> None:
    """Structural check: none of the five in-flight ``mw_r0x10`` campaigns set
    either key, so ``run_oneopes_study``'s ``study_block.get(..., default)``
    resolution (exercised end to end below for one representative file) must
    fall through to the legacy ``composed``/``inline`` defaults for all five.
    """
    campaign = yaml.safe_load(
        (repo_root() / "data/campaigns/studies" / yaml_name).read_text(encoding="utf-8"),
    )
    study = campaign.get("study", {})
    assert "move_schedule" not in study
    assert "deposit_timing" not in study


def test_mw_r0x10_yaml_resolves_to_legacy_composed_inline_via_run_oneopes_study(
    tmp_path: Path,
) -> None:
    """Exercise ``run_oneopes_study``'s actual config resolution (not a
    hand-rolled duplicate of it) on one representative ``mw_r0x10`` campaign,
    stopping right after it calls ``advance_oneopes_round`` for the first
    round so this stays a config-resolution check rather than a full (139-
    rung) study run.
    """
    campaign = load_campaign_yaml(
        require_repo_path("data/campaigns/studies/oneopes_mdd_1a9u_mw_r0x10.yaml"),
    )
    campaign.setdefault("study", {})["checkpoint"] = {"enabled": False}
    kernel = LoopFakeKernel()
    explore = MockBias(scale=0.0)

    def _fake_build_bias(cfg, **kwargs):
        method = cfg.get("method") if isinstance(cfg, dict) else cfg.method
        if method == "opes_explore":
            return explore
        return MockBias(scale=0.0)

    class _StopEarly(Exception):
        pass

    captured: list[dict] = []

    def _spy_advance_oneopes_round(*args, **kwargs):
        captured.append(dict(kwargs))
        raise _StopEarly()

    with patch(
        "tps_cofolding.evaluation.tps.studies.oneopes.build_bias_from_config",
        side_effect=_fake_build_bias,
    ), patch(
        "tps_cofolding.physics.bias.plumed_composite.build_oneopes_plumed_bias",
        side_effect=lambda *a, **k: explore,
    ), patch(
        "tps_cofolding.evaluation.tps.replica_exchange.advance_oneopes_round",
        side_effect=_spy_advance_oneopes_round,
    ), pytest.raises(_StopEarly):
        run_oneopes_study(
            campaign,
            kernel=kernel,
            cv_fn=_terminal_x_cv,
            n_rounds=1,
            output_dir=tmp_path,
            device="cpu",
        )

    assert captured, "advance_oneopes_round was never called"
    assert captured[0]["move_schedule"] == "composed"
    assert captured[0]["deposit_timing"] == "inline"


# ---------------------------------------------------------------------------
# Item 12: composed + inline regression (explicit defaults == omitted defaults).
# ---------------------------------------------------------------------------


def test_composed_inline_explicit_defaults_match_omitted_defaults_bit_identical() -> None:
    """Explicitly passing ``move_schedule="composed"``, ``deposit_timing="inline"``
    (the code defaults) must be bit-identical to omitting them entirely, for
    the same seed. Independent evidence: ``tests/test_replica_exchange.py``'s
    ``test_run_oneopes_collects_replica0_terminals`` and
    ``test_advance_oneopes_round_batches_replica_shoots`` already pin a
    fixed-seed ``advance_oneopes_round``/``run_oneopes`` trajectory without
    passing these new parameters at all, and both still pass unmodified
    after Tasks 1-6 (see the regression run in the task report).
    """
    n_rounds = 8

    def _run(*, explicit: bool) -> OneOPESRunState:
        kernel = LoopFakeKernel()
        bias0 = MockBias(scale=0.1)
        bias1 = MockBias(scale=0.2)
        state = init_oneopes_state(
            kernel,
            _terminal_x_cv,
            (ReplicaConfig(kbt=1.0), ReplicaConfig(kbt=1.0)),
            explore_biases=(bias0, bias1),
        )
        rng = random.Random(2024)
        kwargs = {}
        if explicit:
            kwargs = {"move_schedule": "composed", "deposit_timing": "inline"}
        for mc_step in range(1, n_rounds + 1):
            advance_oneopes_round(
                state,
                mc_step=mc_step,
                kernel=kernel,
                cv_fn=_terminal_x_cv,
                exchange_interval=1,
                reactivity_fn=_always_reactive,
                reshuffle_prob=0.2,
                rng=rng,
                collect_replica0_interval=1,
                **kwargs,
            )
        return state

    state_omitted = _run(explicit=False)
    state_explicit = _run(explicit=True)

    for rep_a, rep_b in zip(state_omitted.replicas, state_explicit.replicas, strict=True):
        assert torch.equal(rep_a.path.trajectory, rep_b.path.trajectory)
        assert rep_a.explore_bias.updates == rep_b.explore_bias.updates
    assert state_omitted.exchange_round == state_explicit.exchange_round
    assert state_omitted.completed_round == state_explicit.completed_round == n_rounds


# ---------------------------------------------------------------------------
# Item 13: terminal_reshoot_dgamma raises without the escape hatch.
# ---------------------------------------------------------------------------


def test_terminal_reshoot_dgamma_gate_is_covered_by_test_terminal_reshoot() -> None:
    """Item 13 is fully covered by ``tests/test_terminal_reshoot.py``
    (``test_run_oneopes_study_rejects_terminal_reshoot_without_opt_in`` and
    neighbours added in Task 4); this just pins that coverage still exists
    and collects.
    """
    import tests.test_terminal_reshoot as terminal_reshoot_tests

    assert hasattr(
        terminal_reshoot_tests, "test_run_oneopes_study_rejects_terminal_reshoot_without_opt_in",
    )
    assert hasattr(terminal_reshoot_tests, "test_run_oneopes_study_accepts_terminal_reshoot_with_opt_in")


# ---------------------------------------------------------------------------
# Staggered-neighbor regrow shares PT exchange_round phasing.
# ---------------------------------------------------------------------------


def test_exchange_round_advances_on_regrow_only() -> None:
    kernel, state = _mixture_state(n_replicas=4)
    rng = random.Random(21)
    regrow_cfg = RegrowExchangeConfig.from_dict(
        {"mode": "guided", "interval": 1, "pair_schedule": "staggered_neighbor"},
    )
    assert state.exchange_round == 0
    with patch(
        "tps_cofolding.evaluation.tps.regrow_exchange.run_regrow_exchange_pairs",
        return_value=[],
    ):
        advance_oneopes_round(
            state,
            mc_step=1,
            kernel=kernel,
            cv_fn=_terminal_x_cv,
            exchange_interval=0,
            reactivity_fn=_always_reactive,
            move_schedule="composed",
            rng=rng,
            regrow_exchange=regrow_cfg,
            collect_replica0_interval=1,
        )
    assert state.exchange_round == 1


def test_exchange_round_same_phase_pt_and_regrow() -> None:
    kernel, state = _mixture_state(n_replicas=4)
    rng = random.Random(33)
    regrow_cfg = RegrowExchangeConfig.from_dict(
        {"mode": "guided", "interval": 1, "pair_schedule": "staggered_neighbor"},
    )
    pt_rounds: list[int] = []
    regrow_rounds: list[int] = []

    from tps_cofolding.evaluation.tps import replica_exchange as re_mod

    real_swaps = re_mod.attempt_replica_swaps_batched

    def _spy_swaps(*args, **kwargs):
        pt_rounds.append(int(kwargs.get("exchange_round", args[1] if len(args) > 1 else -1)))
        return real_swaps(*args, **kwargs)

    def _spy_regrow(*args, **kwargs):
        regrow_rounds.append(int(kwargs.get("exchange_round", -1)))
        return []

    with patch.object(re_mod, "attempt_replica_swaps_batched", side_effect=_spy_swaps):
        with patch(
            "tps_cofolding.evaluation.tps.regrow_exchange.run_regrow_exchange_pairs",
            side_effect=_spy_regrow,
        ):
            advance_oneopes_round(
                state,
                mc_step=1,
                kernel=kernel,
                cv_fn=_terminal_x_cv,
                exchange_interval=1,
                reactivity_fn=_always_reactive,
                move_schedule="composed",
                rng=rng,
                regrow_exchange=regrow_cfg,
                collect_replica0_interval=1,
            )
    assert pt_rounds == [0]
    assert regrow_rounds == [0]
    assert state.exchange_round == 1
