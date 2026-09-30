"""Replica ladders for stochastic-Heun reverse-SDE tempering.

Two ways of writing a ladder live here. The legacy one names the drift
multiplier ``score_scale`` of every rung. The thermal one names the
temperature factor ``beta_scale`` (``T = T0 / beta_scale``) and leaves the
multiplier to the parser, which also knows the tilt direction.
"""

from __future__ import annotations

import math

from collections.abc import Mapping, Sequence
from typing import Any

from tps_cofolding.evaluation.tps.tempering_ladder import (
    plan_score_ladder,
    plan_temperature_ladder,
)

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
    "choose_t_max_from_melting",
    "kl_score_ladder_replica_block",
    "linear_score_ladder",
    "score_ladder_replica_block",
    "thermal_adjoint_block",
    "thermal_ladder_replica_block",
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


def thermal_ladder_replica_block(
    *,
    t_max: float,
    quadratic: float | Sequence[tuple[float, float]],
    target_kl: float = 1.0,
    n_rungs: int | None = None,
    direction: str = "drift",
    kbt: float = KBT,
    total_walkers: int | None = None,
    walker_layout: str = "base",
    exchange_interval: int = 1,
) -> dict[str, Any]:
    """YAML ``replicas`` block of a thermal ladder of equal-cost rungs.

    Parameters
    ----------
    t_max, quadratic, target_kl, n_rungs, direction :
        As in :func:`~tps_cofolding.evaluation.tps.tempering_ladder.plan_temperature_ladder`.
    kbt :
        Bias temperature of every rung, in kJ/mol.
    total_walkers :
        Walkers of the cell; one per rung when omitted.
    walker_layout :
        ``"base"``: every tempered rung holds one walker and the base rung
        the rest, which is where the unbiased estimate is taken. ``"even"``:
        the rungs hold equal shares and the base rung the remainder, so each
        sweep attempts as many swaps per pair of rungs as a share holds.
    exchange_interval :
        Rounds between exchange sweeps.
    """
    betas = plan_temperature_ladder(
        t_max=t_max,
        quadratic=quadratic,
        target_kl=target_kl,
        n_rungs=n_rungs,
        direction=direction,
    )
    configs: list[dict[str, Any]] = [
        {"kbt": float(kbt), "beta_scale": round(float(beta), 6)} for beta in betas
    ]
    if walker_layout not in {"base", "even"}:
        raise ValueError(f"walker_layout must be 'base' or 'even'; got {walker_layout!r}")
    if total_walkers is not None:
        share = int(total_walkers) // len(configs) if walker_layout == "even" else 1
        spare = int(total_walkers) - share * (len(configs) - 1)
        if share < 1 or spare < 1:
            raise ValueError(
                f"total_walkers {total_walkers} leaves no walker for some rung "
                f"of a {len(configs)}-rung ladder",
            )
        configs[0]["n_walkers"] = spare
        if walker_layout == "even":
            for config in configs[1:]:
                config["n_walkers"] = share
    return {
        "preset": "thermal",
        "mode": "mw",
        "exchange_interval": int(exchange_interval),
        "configs": configs,
    }


def thermal_adjoint_block(
    *,
    direction: str = "drift",
    sigma_off_below: float = 0.0,
    sigma_off_above: float | None = None,
    taper_log_width: float | None = None,
) -> dict[str, Any]:
    """YAML ``adjoint_sde`` keys a thermal ladder is sampled with.

    The tilt passes through the Heun predictor, runs along ``direction``, and
    is on for noise levels in ``[sigma_off_below, sigma_off_above]``.
    """
    gate: dict[str, Any] = {"kind": "band", "sigma_off_below": float(sigma_off_below)}
    if sigma_off_above is not None:
        gate["sigma_off_above"] = float(sigma_off_above)
    if taper_log_width is not None:
        gate["taper_log_width"] = float(taper_log_width)
    return {
        "tilt_placement": "innovation",
        "tempering_direction": str(direction),
        "tempering_gate": gate,
    }


def _share_walkers(configs: list[dict[str, Any]], total_walkers: int | None, walker_layout: str) -> None:
    if walker_layout not in {"base", "even"}:
        raise ValueError(f"walker_layout must be 'base' or 'even'; got {walker_layout!r}")
    if total_walkers is None:
        return
    share = int(total_walkers) // len(configs) if walker_layout == "even" else 1
    spare = int(total_walkers) - share * (len(configs) - 1)
    if share < 1 or spare < 1:
        raise ValueError(
            f"total_walkers {total_walkers} leaves no walker for some rung "
            f"of a {len(configs)}-rung ladder",
        )
    configs[0]["n_walkers"] = spare
    if walker_layout == "even":
        for config in configs[1:]:
            config["n_walkers"] = share


def af3_noise_ladder_replica_block(
    *,
    t_max: float,
    n_noisy: int,
    dof: float,
    target_kl: float = 1.0,
    kbt: float = KBT,
    total_walkers: int | None = None,
    walker_layout: str = "base",
    exchange_interval: int = 1,
) -> dict[str, Any]:
    """``replicas`` block of an Algorithm 18 noise-knob ladder up to ``T_rel = t_max``.

    On Algorithm 18 ``preset: thermal`` scales the injected noise, ``c = 1/sqrt(beta)``,
    and every harmonic mode reads ``T_rel = 1/beta``. Neighbours differ by a
    variance ratio, so the cost is the variance channel of the KL,
    ``n_noisy * dof * (r^2 - 1 - 2 ln r)/2`` with ``r = c_hot/c_cold``: it is
    extensive in the noisy degrees of freedom of a path, which is why such a
    ladder is long. The rungs are geometric in ``c``, each pair at ``target_kl``.
    """
    from tps_cofolding.evaluation.tps.tempering_ladder import _ratio_at_kl

    if t_max < 1.0:
        raise ValueError(f"t_max must be >= 1 (a relative temperature); got {t_max}")
    if n_noisy <= 0 or dof <= 0.0:
        raise ValueError("n_noisy and dof must be positive")
    ratio = _ratio_at_kl(float(target_kl), float(n_noisy) * float(dof))  # c ratio per rung
    n_rungs = 1 if t_max <= 1.0 else 1 + math.ceil(math.log(math.sqrt(t_max)) / math.log(ratio) - 1e-12)
    configs: list[dict[str, Any]] = [
        {"kbt": float(kbt), "beta_scale": round(float(ratio ** (-2 * i)), 8)} for i in range(n_rungs)
    ]
    _share_walkers(configs, total_walkers, walker_layout)
    return {"preset": "thermal", "mode": "mw", "exchange_interval": int(exchange_interval), "configs": configs}


def af3_tilt_ladder_replica_block(
    *,
    shift_max: float,
    quadratic: float,
    target_kl: float = 1.0,
    kbt: float = KBT,
    total_walkers: int | None = None,
    walker_layout: str = "base",
    exchange_interval: int = 1,
) -> dict[str, Any]:
    """``replicas`` block of an Algorithm 18 mean-tilt ladder to shift ``shift_max``.

    ``preset: score`` at fixed variance: ``score_scale = 1 + s`` along the
    campaign's ``tempering_direction``. Neighbours ``ds`` apart cost
    ``ds^2 Q / 2`` with ``Q`` the path quadratic measured on the base rung.
    """
    from tps_cofolding.evaluation.tps.thermometry import rungs_for_shift

    n_rungs = rungs_for_shift(float(quadratic), shift=float(shift_max), target_kl=float(target_kl))
    shifts = [float(shift_max) * i / max(n_rungs - 1, 1) for i in range(n_rungs)]
    configs: list[dict[str, Any]] = [
        {"kbt": float(kbt), "score_scale": round(1.0 + s, 8)} for s in shifts
    ]
    _share_walkers(configs, total_walkers, walker_layout)
    return {"preset": "score", "mode": "mw", "exchange_interval": int(exchange_interval), "configs": configs}


def af3_adjoint_block(
    *,
    direction: str = "prefix_velocity",
    sigma_off_below: float | None = None,
    sigma_off_above: float | None = None,
) -> dict[str, Any]:
    """``adjoint_sde`` keys of an Algorithm 18 ladder: the direction and an optional band.

    There is no placement to choose (the noise enters one map) and no ramp:
    the deterministic tail is the floor. A band gate above it is optional.
    """
    from tps_cofolding.backends.af3.step import normalize_af3_direction

    block: dict[str, Any] = {
        "tempering_direction": normalize_af3_direction(direction),
        "schedule_power": 0.0,
    }
    if sigma_off_below is not None or sigma_off_above is not None:
        gate: dict[str, Any] = {"kind": "band", "sigma_off_below": float(sigma_off_below or 0.0)}
        if sigma_off_above is not None:
            gate["sigma_off_above"] = float(sigma_off_above)
        block["tempering_gate"] = gate
    return block


def choose_t_max_from_melting(
    rows: Sequence[Mapping[str, Any]],
    *,
    max_drop: float = 0.05,
    key: str = "lddt_drop",
    beta_key: str = "beta_scale",
) -> float:
    """Hottest temperature, over the model's own, that keeps the fold.

    Parameters
    ----------
    rows :
        One mapping per rung of a pilot ladder with its temperature factor
        and the drop of an order parameter from the base rung, e.g. the
        ``rungs`` of ``thermometry/structure.json``.
    max_drop :
        Largest drop that still counts as folded, in the order parameter's
        units.
    key, beta_key :
        Names of the two columns.

    Returns
    -------
    float
        ``1 / beta`` of the hottest rung reached before the first one that
        drops by more than ``max_drop``.

    Raises
    ------
    ValueError
        When the first heated rung already melts, or none is given.
    """
    heated = sorted(
        (row for row in rows if float(row[beta_key]) < 1.0 - 1e-9),
        key=lambda row: -float(row[beta_key]),
    )
    kept: float | None = None
    for row in heated:
        if float(row[key]) > float(max_drop):
            break
        kept = float(row[beta_key])
    if kept is None:
        raise ValueError(
            f"no heated rung keeps {key} within {max_drop}; the ladder has no room to heat",
        )
    return 1.0 / kept
