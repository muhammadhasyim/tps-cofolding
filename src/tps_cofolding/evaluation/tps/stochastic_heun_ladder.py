"""Score-only replica ladders for stochastic-Heun reverse-SDE tempering."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from tps_cofolding.evaluation.tps.tempering_ladder import plan_score_ladder

KBT = 2.4943398

# Stochastic Heun applies γ only to the prefix-measurable predictor drift
# h v0, not the ε-dependent corrector. On chignolin the live 10-rung 1→0.5
# ladder exploded for γ ≲ 0.78 (H-bond CVs → 50–200 Å) and adjacent swaps
# died. 0.83 was the hottest rung that stayed below ~20 Å; the default
# keeps a small margin so 10 linear rungs can mix.
DEFAULT_GAMMA_HOT = 0.85

__all__ = [
    "DEFAULT_GAMMA_HOT",
    "choose_gamma_hot",
    "choose_gamma_hot_from_live_span",
    "kl_score_ladder_replica_block",
    "linear_score_ladder",
    "score_ladder_replica_block",
]


def linear_score_ladder(*, gamma_hot: float, n_rungs: int = 10) -> list[float]:
    """Evenly spaced γ from 1.0 (cold) to ``gamma_hot`` (hot)."""
    if n_rungs < 2:
        raise ValueError(f"n_rungs must be >= 2; got {n_rungs}")
    hot = float(gamma_hot)
    if not (0.0 < hot <= 1.0):
        raise ValueError(f"gamma_hot must be in (0, 1]; got {hot}")
    if abs(hot - 1.0) < 1e-15:
        return [1.0] * int(n_rungs)
    return [
        1.0 - (1.0 - hot) * i / float(n_rungs - 1)
        for i in range(int(n_rungs))
    ]


def score_ladder_replica_block(
    *,
    gamma_hot: float,
    n_rungs: int = 10,
    kbt: float = KBT,
) -> dict[str, Any]:
    """YAML ``replicas`` block: score_tempering, ``c = 1``, linear γ ladder."""
    gammas = linear_score_ladder(gamma_hot=gamma_hot, n_rungs=n_rungs)
    return {
        "mode": "score_tempering",
        "exchange_interval": 1,
        "configs": [
            {
                "kbt": float(kbt),
                "score_scale": round(g, 6),
                "bias_scale": 1.0,
            }
            for g in gammas
        ],
    }


def kl_score_ladder_replica_block(
    *,
    quadratic: float,
    target_kl: float = 1.0,
    n_rungs: int | None = None,
    gamma_hot: float | None = None,
    kbt: float = KBT,
) -> dict[str, Any]:
    """YAML ``replicas`` block from a constant-``Q`` adjacent-KL budget."""
    gammas = plan_score_ladder(
        quadratic=quadratic,
        target_kl=target_kl,
        n_rungs=n_rungs,
        gamma_hot=gamma_hot,
    )
    return {
        "mode": "score_tempering",
        "exchange_interval": 1,
        "configs": [
            {
                "kbt": float(kbt),
                "score_scale": round(g, 6),
                "bias_scale": 1.0,
            }
            for g in gammas
        ],
    }


def choose_gamma_hot(
    rows: list[dict[str, Any]],
    *,
    min_coverage: float = 0.5,
) -> float:
    """Smallest γ that stays inside the CV box; else max-occupancy γ."""
    if not rows:
        raise ValueError("rows must be non-empty")
    eligible = [
        r for r in rows
        if float(r["grid_coverage_fraction"]) >= float(min_coverage)
    ]
    pool = eligible if eligible else rows
    best = min(
        pool,
        key=lambda r: (float(r["score_scale"]), -float(r["grid_bin_occupancy"])),
    )
    return float(best["score_scale"])


def choose_gamma_hot_from_live_span(
    rungs: Sequence[tuple[float, float]],
    *,
    explode_max: float = 20.0,
) -> float:
    """Hottest (smallest) γ whose max |CV| stayed below ``explode_max``.

    Chignolin H-bond CVs in the literature box are ≤ 9 Å. Values ~12–18 Å
    open the corridor; ≥ 50 Å is chain explosion.

    Parameters
    ----------
    rungs :
        ``(gamma, max_abs_cv)`` pairs from a live monitor or calibration sweep.
    explode_max :
        Å cutoff that still counts as corridor opening, not explosion.
    """
    if not rungs:
        raise ValueError("rungs must be non-empty")
    eligible = [float(gamma) for gamma, span in rungs if float(span) <= float(explode_max)]
    if not eligible:
        return max(float(gamma) for gamma, _span in rungs)
    return min(eligible)
