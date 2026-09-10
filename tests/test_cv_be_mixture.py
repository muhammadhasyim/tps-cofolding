"""Mixture coin for terminal backward-Euler shooting (default off)."""

from __future__ import annotations

import random

import pytest

from tps_cofolding.evaluation.tps.loop import _sample_local_move
from tps_cofolding.evaluation.tps.replica_exchange import _draw_round_move


def test_sample_local_move_default_is_shoot() -> None:
    rng = random.Random(0)
    for _ in range(50):
        assert _sample_local_move(rng, reshuffle_prob=0.0, tube_prob=0.0) == "shoot"


def test_sample_local_move_zero_cv_be_never_draws_cv_be() -> None:
    rng = random.Random(7)
    for _ in range(200):
        move = _sample_local_move(
            rng, reshuffle_prob=0.3, tube_prob=0.2, cv_be_prob=0.0,
        )
        assert move in ("reshuffle", "tube", "shoot")


def test_sample_local_move_cv_be_interval() -> None:
    rng = random.Random(1)
    u = rng.random()
    expected = "cv_be" if 0.2 <= u < 0.2 + 0.3 else (
        "reshuffle" if u < 0.2 else "shoot"
    )
    rng2 = random.Random(1)
    assert _sample_local_move(
        rng2, reshuffle_prob=0.2, tube_prob=0.0, cv_be_prob=0.3,
    ) == expected


def test_sample_local_move_probs_must_sum_to_at_most_one() -> None:
    with pytest.raises(ValueError, match="cv_be_prob"):
        _sample_local_move(
            random.Random(0),
            reshuffle_prob=0.5,
            tube_prob=0.4,
            cv_be_prob=0.2,
        )


def test_draw_round_move_composed_default_excludes_cv_be() -> None:
    rng = random.Random(3)
    for _ in range(100):
        move = _draw_round_move(rng, reshuffle_prob=0.25, move_schedule="composed")
        assert move in ("reshuffle", "shoot")


def test_draw_round_move_composed_can_draw_cv_be() -> None:
    rng = random.Random(11)
    seen = {
        _draw_round_move(
            rng,
            reshuffle_prob=0.0,
            tube_prob=0.0,
            cv_be_prob=1.0,
            move_schedule="composed",
        )
        for _ in range(20)
    }
    assert seen == {"cv_be"}


def test_draw_round_move_mixture_cv_be_frequency() -> None:
    n_draws = 30_000
    rng = random.Random(2026)
    p_ex = 0.4
    p_be = 0.25
    counts = {"reshuffle": 0, "tube": 0, "shoot": 0, "exchange": 0, "cv_be": 0}
    for _ in range(n_draws):
        move = _draw_round_move(
            rng,
            reshuffle_prob=0.0,
            tube_prob=0.0,
            cv_be_prob=p_be,
            move_schedule="mixture",
            exchange_prob=p_ex,
        )
        counts[move] += 1
    expected = {
        "cv_be": (1.0 - p_ex) * p_be,
        "shoot": (1.0 - p_ex) * (1.0 - p_be),
        "exchange": p_ex,
        "reshuffle": 0.0,
        "tube": 0.0,
    }
    for name, p in expected.items():
        empirical = counts[name] / n_draws
        assert abs(empirical - p) < 0.02, (name, empirical, p)
