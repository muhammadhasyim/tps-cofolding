"""Round semantics for the unbiased arm: independent draws, not a shooting chain.

Traced through ``replica_exchange.py`` rather than assumed:

* ``_draw_round_move`` (L3891) with ``move_schedule="composed"`` returns
  ``"reshuffle"`` on every round exactly when ``reshuffle_prob == 1.0``, since
  ``rng.random()`` is always below 1.
* ``_shoot_replicas_cross_batched`` (L3336-3347) sets ``k = 0`` under
  ``reshuffle`` and calls ``_generate_path_chunked``, so the whole path is
  redrawn; the candidate is the fresh path itself (L3501-3503), not a splice
  onto the old prefix.
* ``any_bias`` is False when every ``explore_bias`` is ``None`` (L3512), which
  leaves ``accepted_mask = basin_ok`` and ``log_ratios = 0.0`` -- acceptance 1
  with no Metropolis test at all.

So ``reshuffle_prob = 1.0`` is the single knob that makes the arm IID, and
``shoot_min_frac`` / ``shoot_index_config`` are irrelevant because reshuffle
hardcodes the shoot index. Every other local move reuses part of the old path,
so none of them may be mixed in.
"""

from __future__ import annotations

import random

import pytest

from tps_cofolding.evaluation.tps.replica_exchange import _draw_round_move
from tps_cofolding.evaluation.tps.studies.oneopes import (
    resolve_unbiased_round_moves,
)


def test_a_biased_method_keeps_whatever_was_requested() -> None:
    assert (
        resolve_unbiased_round_moves(
            bias_method="opes_explore", requested_reshuffle_prob=0.25,
        )
        == pytest.approx(0.25)
    )


def test_a_biased_method_with_nothing_requested_defaults_to_zero() -> None:
    assert (
        resolve_unbiased_round_moves(
            bias_method="opes_metad", requested_reshuffle_prob=None,
        )
        == pytest.approx(0.0)
    )


def test_no_bias_forces_full_regeneration_every_round() -> None:
    """Unset means "the arm decides", and the unbiased arm needs every round."""
    assert (
        resolve_unbiased_round_moves(
            bias_method="none", requested_reshuffle_prob=None,
        )
        == pytest.approx(1.0)
    )


def test_no_bias_accepts_an_explicit_one() -> None:
    assert (
        resolve_unbiased_round_moves(
            bias_method="none", requested_reshuffle_prob=1.0,
        )
        == pytest.approx(1.0)
    )


@pytest.mark.parametrize("requested", [0.0, 0.5, 0.99])
def test_no_bias_rejects_a_partial_reshuffle_rate(requested: float) -> None:
    """Below 1.0 the arm is a shooting chain: rounds share a path prefix."""
    with pytest.raises(ValueError, match="reshuffle_prob"):
        resolve_unbiased_round_moves(
            bias_method="none", requested_reshuffle_prob=requested,
        )


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"tube_prob": 0.2}, "tube_prob"),
        ({"cv_be_prob": 0.2}, "cv_be_prob"),
        ({"opes_steer_lambda": 0.5}, "opes_steer_lambda"),
        ({"particle_gibbs_n": 4}, "particle_gibbs_n"),
        ({"move_schedule": "mixture"}, "move_schedule"),
    ],
)
def test_no_bias_rejects_moves_that_reuse_the_old_path(
    kwargs: dict[str, object], match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        resolve_unbiased_round_moves(
            bias_method="none", requested_reshuffle_prob=None, **kwargs,
        )


def test_the_same_knobs_are_fine_on_a_biased_arm() -> None:
    """The restriction is specific to the unbiased arm, not a global ban."""
    assert (
        resolve_unbiased_round_moves(
            bias_method="opes_explore",
            requested_reshuffle_prob=0.1,
            tube_prob=0.2,
            cv_be_prob=0.1,
            opes_steer_lambda=0.5,
            particle_gibbs_n=4,
            move_schedule="mixture",
        )
        == pytest.approx(0.1)
    )


def test_the_resolved_rate_really_reshuffles_every_round() -> None:
    """Close the loop on the knob: feed it to the move draw that consumes it."""
    rate = resolve_unbiased_round_moves(
        bias_method="none", requested_reshuffle_prob=None,
    )
    rng = random.Random(20260911)
    moves = {
        _draw_round_move(rng, reshuffle_prob=rate, move_schedule="composed")
        for _ in range(2000)
    }
    assert moves == {"reshuffle"}


def test_a_partial_rate_would_not_have(monkeypatch: pytest.MonkeyPatch) -> None:
    """The contrast that gives the previous test its force."""
    rng = random.Random(20260911)
    moves = {
        _draw_round_move(rng, reshuffle_prob=0.5, move_schedule="composed")
        for _ in range(2000)
    }
    assert moves == {"reshuffle", "shoot"}
