"""What a short replica-exchange run of a thermal ladder has to show.

Two checks, both on an unbiased ladder that redraws every walker each round,
so every path entering a swap is an independent draw from its rung's law:

swap acceptance
    Two fixed-variance rungs whose shifts differ by ``ds`` exchange paths
    with log-ratio ``delta ~ N(-2 KL, 4 KL)``, ``KL = 0.5 ds^2 Q``, and mean
    acceptance ``erfc(sqrt(KL / 2))``
    (:func:`~tps_cofolding.evaluation.tps.tempering_ramp.swap_acceptance_from_kl`).
    Measured acceptance off that value means the recorded path weights do
    not describe the sampler that drew the paths.

base rung
    Exchanges that satisfy detailed balance leave the base rung's law alone,
    so its collective variables have to be distributed as those of a cell
    that ran no ladder. Each is held to a two-sample Kolmogorov--Smirnov
    test, which sees a missing basin, and to a Brown--Forsythe test of equal
    spread, which sees heat leaking down the ladder long before the first
    does.

Round trips are not counted: a cell that redraws every walker each round has
no walker to follow, and the study refuses local moves without a bias.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from tps_cofolding.evaluation.tps.tempering_ramp import swap_acceptance_from_kl
from tps_cofolding.physics.tilt import drift_shift_scale

__all__ = [
    "base_rung_agreement",
    "gate_swap_acceptance",
    "pair_swap_statistics",
    "predicted_swap_acceptance",
    "rung_quadratics",
]

Pair = tuple[int, int]


def pair_swap_statistics(
    events: Sequence[Mapping[str, Any]],
    *,
    slot_rungs: Sequence[int] | None = None,
) -> dict[Pair, dict[str, float]]:
    """Exchange attempts of each pair of rungs.

    Parameters
    ----------
    events :
        Event records of a run; only ``move == "exchange"`` is read.
    slot_rungs :
        Rung of every flat walker slot, for events that name slots
        (``replica_pair``) and not rungs (``rung_pair``).

    Returns
    -------
    dict
        Per pair ``(cold rung, hot rung)``: ``attempts``,
        ``accepted_fraction``, and ``mean_acceptance``, the mean of
        ``min(1, e^delta)``, which estimates the same probability with less
        noise than the accepted fraction.
    """
    collected: dict[Pair, list[tuple[bool, float]]] = {}
    for event in events:
        if event.get("move") != "exchange":
            continue
        pair = event.get("rung_pair")
        if pair is None:
            slots = event["replica_pair"]
            if slot_rungs is None:
                pair = slots
            else:
                pair = (slot_rungs[int(slots[0])], slot_rungs[int(slots[1])])
        low, high = sorted((int(pair[0]), int(pair[1])))
        if low == high:
            continue
        collected.setdefault((low, high), []).append(
            (bool(event["accepted"]), float(event["log_ratio"])),
        )
    out: dict[Pair, dict[str, float]] = {}
    for pair, rows in sorted(collected.items()):
        accepted = np.asarray([row[0] for row in rows], dtype=float)
        log_ratio = np.asarray([row[1] for row in rows], dtype=float)
        out[pair] = {
            "attempts": int(len(rows)),
            "accepted_fraction": float(accepted.mean()),
            "mean_acceptance": float(np.exp(np.minimum(log_ratio, 0.0)).mean()),
        }
    return out


def rung_quadratics(samples: Sequence[Mapping[str, Any]]) -> dict[int, float]:
    """Mean path quadratic ``Q`` of each rung's recorded samples."""
    collected: dict[int, list[float]] = {}
    for sample in samples:
        value = sample.get("path_score_quadratic")
        if value is None or not math.isfinite(float(value)):
            continue
        collected.setdefault(int(sample.get("replica_idx", 0)), []).append(float(value))
    return {rung: float(np.mean(values)) for rung, values in sorted(collected.items())}


def rung_noise_dof(samples: Sequence[Mapping[str, Any]]) -> dict[int, float]:
    """Mean noisy degrees of freedom per path ``D`` of each rung's recorded samples."""
    collected: dict[int, list[float]] = {}
    for sample in samples:
        value = sample.get("path_noise_dof")
        if value is None or not math.isfinite(float(value)):
            continue
        collected.setdefault(int(sample.get("replica_idx", 0)), []).append(float(value))
    return {rung: float(np.mean(values)) for rung, values in sorted(collected.items())}


def predicted_swap_acceptance(
    ladder: Sequence[Mapping[str, Any]],
    quadratic: Mapping[int, float],
    *,
    noise_dof: Mapping[int, float] | None = None,
) -> dict[Pair, dict[str, float]]:
    """KL and mean swap acceptance of each pair of neighbouring rungs.

    Neighbours with shifts ``s_i, s_j`` and noise scales ``c_i, c_j`` differ by
    ``KL = D/2 (rho - 1 - ln rho) + (s_i - s_j)^2 Q / 2`` with ``rho`` the ratio of the wider to the narrower variance
    (the variance channel of :func:`tempering_ladder.tempering_kl`, extensive in
    the noisy degrees of freedom ``D`` of a path). ``noise_dof`` is required
    when any pair differs in ``c``; ``rung_noise_dof`` reads it from samples.

    Parameters
    ----------
    ladder :
        Resolved rungs in ladder order, each with its drift multiplier
        ``gamma`` and noise scale ``c``.
    quadratic :
        Mean path quadratic of each rung, by rung index.
    noise_dof :
        Mean noisy degrees of freedom per path of each rung, by rung index.
    """
    out: dict[Pair, dict[str, float]] = {}
    for cold, hot in zip(ladder, ladder[1:], strict=False):
        i, j = int(cold["replica_idx"]), int(hot["replica_idx"])
        if i not in quadratic or j not in quadratic:
            continue
        shifts = [
            float(drift_shift_scale(score_scale=float(r["gamma"]), noise_scale=float(r["c"])))
            for r in (cold, hot)
        ]
        kl = 0.5 * (shifts[0] - shifts[1]) ** 2 * 0.5 * (quadratic[i] + quadratic[j])
        c_i, c_j = float(cold["c"]), float(hot["c"])
        if abs(c_i - c_j) > 1e-15:
            if noise_dof is None or i not in noise_dof or j not in noise_dof:
                raise ValueError(
                    f"rungs {i} and {j} differ in noise scale ({c_i} vs {c_j}); the variance "
                    "channel of their KL needs noise_dof (rung_noise_dof of the samples)",
                )
            # Same convention as tempering_ladder.adjacent_rung_kl: the ratio of
            # the wider variance to the narrower one.
            rho = max(c_i, c_j) ** 2 / min(c_i, c_j) ** 2
            dof = 0.5 * (float(noise_dof[i]) + float(noise_dof[j]))
            kl += 0.5 * dof * (rho - 1.0 - math.log(rho))
        out[(i, j)] = {"kl": float(kl), "acceptance": float(swap_acceptance_from_kl(kl))}
    return out


def gate_swap_acceptance(
    measured: Mapping[Pair, Mapping[str, float]],
    predicted: Mapping[Pair, Mapping[str, float]],
    *,
    low: float = 0.15,
    high: float = 0.85,
    tolerance: float = 0.1,
) -> dict[str, Any]:
    """Every pair swaps inside ``[low, high]`` and within ``tolerance`` of its prediction."""
    pairs = [pair for pair in predicted if pair in measured]
    if not pairs:
        return {
            "passed": None, "worst_gap": None, "out_of_band": [], "off_prediction": [],
            "detail": "no exchange attempt between neighbouring rungs was recorded",
        }
    gaps = {
        pair: float(measured[pair]["mean_acceptance"]) - float(predicted[pair]["acceptance"])
        for pair in pairs
    }
    out_of_band = [
        pair for pair in pairs
        if not (low <= float(measured[pair]["mean_acceptance"]) <= high)
    ]
    off_prediction = [pair for pair in pairs if abs(gaps[pair]) > tolerance]
    worst = max(pairs, key=lambda pair: abs(gaps[pair]))
    return {
        "passed": not out_of_band and not off_prediction,
        "worst_gap": gaps[worst],
        "out_of_band": out_of_band,
        "off_prediction": off_prediction,
        "detail": f"measured minus predicted acceptance, worst at rungs {worst}",
    }


def base_rung_agreement(
    samples: np.ndarray,
    reference: np.ndarray,
    *,
    names: Sequence[str],
    significance: float = 0.01,
) -> dict[str, Any]:
    """Distribution and spread of each collective variable against a reference.

    Parameters
    ----------
    samples, reference :
        ``(n, k)`` and ``(m, k)`` base-rung samples of the ladder run and of
        a run with no ladder. Rows have to be independent draws.
    names :
        Names of the first ``len(names)`` columns, which are the ones tested.
    significance :
        Family-wise level; each of the two tests of each variable is run at
        ``significance / (2 k)``.

    Returns
    -------
    dict
        Per variable the Kolmogorov--Smirnov statistic and ``p_value``, the
        ``variance_ratio`` of the samples over the reference, and the
        Brown--Forsythe ``scale_p_value``.
    """
    from scipy.stats import ks_2samp, levene

    a = np.asarray(samples, dtype=float)
    b = np.asarray(reference, dtype=float)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] < len(names) or b.shape[1] < len(names):
        raise ValueError(
            f"samples {a.shape} and reference {b.shape} need {len(names)} columns each",
        )
    if a.shape[1] != b.shape[1]:
        raise ValueError(f"samples have {a.shape[1]} columns, the reference {b.shape[1]}")
    if a.shape[0] == 0 or b.shape[0] == 0:
        return {"passed": None, "cvs": [], "n_samples": [int(a.shape[0]), int(b.shape[0])]}
    level = float(significance) / float(2 * len(names))
    rows = []
    for column, name in enumerate(names):
        left = a[np.isfinite(a[:, column]), column]
        right = b[np.isfinite(b[:, column]), column]
        shape = ks_2samp(left, right)
        spread = levene(left, right, center="median")
        rows.append(
            {
                "cv": str(name),
                "ks": float(shape.statistic),
                "p_value": float(shape.pvalue),
                "variance_ratio": float(np.var(left, ddof=1) / np.var(right, ddof=1)),
                "scale_p_value": float(spread.pvalue),
                "passed": bool(shape.pvalue > level and spread.pvalue > level),
            },
        )
    return {
        "passed": all(row["passed"] for row in rows),
        "level_per_test": level,
        "cvs": rows,
        "n_samples": [int(a.shape[0]), int(b.shape[0])],
    }
