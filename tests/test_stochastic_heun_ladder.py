"""Unit tests for stochastic-Heun score ladders."""

from __future__ import annotations

import pytest

from tps_cofolding.evaluation.tps.stochastic_heun_ladder import (
    DEFAULT_GAMMA_HOT,
    choose_gamma_hot,
    choose_gamma_hot_from_live_span,
    kl_score_ladder_replica_block,
    linear_score_ladder,
    score_ladder_replica_block,
)


def test_linear_score_ladder_endpoints() -> None:
    gammas = linear_score_ladder(gamma_hot=0.5, n_rungs=10)
    assert len(gammas) == 10
    assert gammas[0] == pytest.approx(1.0)
    assert gammas[-1] == pytest.approx(0.5)
    assert all(gammas[i] >= gammas[i + 1] for i in range(9))


def test_linear_score_ladder_rejects_bad_hot() -> None:
    with pytest.raises(ValueError, match="gamma_hot"):
        linear_score_ladder(gamma_hot=0.0)
    with pytest.raises(ValueError, match="n_rungs"):
        linear_score_ladder(gamma_hot=0.5, n_rungs=1)


def test_replica_block_is_score_tempering_c_fixed() -> None:
    block = score_ladder_replica_block(gamma_hot=0.6, n_rungs=5)
    assert block["mode"] == "score_tempering"
    assert len(block["configs"]) == 5
    assert all("noise_scale" not in c for c in block["configs"])
    assert block["configs"][0]["score_scale"] == pytest.approx(1.0)
    assert block["configs"][-1]["score_scale"] == pytest.approx(0.6)


def test_choose_gamma_hot_prefers_lowest_eligible() -> None:
    rows = [
        {"score_scale": 1.0, "grid_coverage_fraction": 1.0, "grid_bin_occupancy": 0.01},
        {"score_scale": 0.5, "grid_coverage_fraction": 0.7, "grid_bin_occupancy": 0.04},
        {"score_scale": 0.3, "grid_coverage_fraction": 0.2, "grid_bin_occupancy": 0.08},
    ]
    assert choose_gamma_hot(rows, min_coverage=0.5) == pytest.approx(0.5)


def test_default_gamma_hot_stays_above_heun_explosion_cliff() -> None:
    """Chignolin stochastic Heun exploded for γ ≲ 0.78; keep a margin."""
    assert DEFAULT_GAMMA_HOT == pytest.approx(0.85)
    gammas = linear_score_ladder(gamma_hot=DEFAULT_GAMMA_HOT, n_rungs=10)
    assert gammas[-1] == pytest.approx(0.85)
    assert min(gammas) >= 0.85


def test_choose_gamma_hot_from_live_span_uses_chignolin_monitor_cliff() -> None:
    # Max |CV| (Å) seen on the exploding 1→0.5 monitor through round 50.
    rungs = [
        (1.00, 8.0),
        (0.94, 10.5),
        (0.89, 19.2),
        (0.83, 16.8),
        (0.78, 72.3),
        (0.50, 233.0),
    ]
    assert choose_gamma_hot_from_live_span(rungs) == pytest.approx(0.83)
    assert DEFAULT_GAMMA_HOT > choose_gamma_hot_from_live_span(rungs)


def test_kl_replica_block_sizes_rungs_from_q_and_hot_end() -> None:
    block = kl_score_ladder_replica_block(
        quadratic=3.0e5, target_kl=1.0, gamma_hot=0.45,
    )
    assert block["mode"] == "score_tempering"
    gammas = [float(c["score_scale"]) for c in block["configs"]]
    assert gammas[0] == pytest.approx(1.0)
    assert gammas[-1] == pytest.approx(0.45)
    assert len(gammas) > 48
    assert all(c.get("bias_scale") == 1.0 for c in block["configs"])
