"""Recall / coverage metrics for terminal ensemble quality (success@B).

Implements Section 2.1 of the TPS-OPES Evaluation Suite plan: hypergeometric
success@B recall, multi-state coverage, and expected minimum RMSD under
budget-B subsampling.

All functions operate on plain NumPy arrays with optional bootstrap resampling.

Metric summary
--------------
+---------------------------+------------------------------+----------------------------+
| Function                  | Measures                     | Source                     |
+===========================+==============================+============================+
| counts_within             | Samples within RMSD threshold | TPS-OPES Suite § 2.1      |
+---------------------------+------------------------------+----------------------------+
| success_at_b              | Hypergeometric success@B      | TPS-OPES Suite § 2.1      |
+---------------------------+------------------------------+----------------------------+
| coverage_curve            | success@B vs tau              | TPS-OPES Suite § 2.1      |
+---------------------------+------------------------------+----------------------------+
| both_states_coverage      | Joint multi-state coverage@B  | TPS-OPES Suite § 2.1      |
+---------------------------+------------------------------+----------------------------+
| expected_min_rmsd         | E[min RMSD] under budget B    | TPS-OPES Suite § 2.1      |
+---------------------------+------------------------------+----------------------------+

References
----------
TPS-OPES Evaluation Suite plan, Section 2.1 (recall / coverage metrics).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

__all__ = [
    "BootStat",
    "both_states_coverage",
    "budget_curve",
    "counts_within",
    "coverage_curve",
    "draw_subset_indices",
    "expected_min_rmsd",
    "success_at_b",
    "weighted_success_at_b",
]


@dataclass(frozen=True)
class BootStat:
    """Bootstrap summary statistics (mean, std, 2.5/97.5 percentile CI)."""

    mean: float
    std: float
    low: float
    high: float
    samples: np.ndarray


def draw_subset_indices(rng: np.random.Generator, n: int, b: int) -> np.ndarray:
    """Draw ``min(b, n)`` distinct sample indices without replacement.

    Public (not underscore-prefixed) since ``ranking.py`` reuses this exact
    subset-drawing scheme to keep bootstrap sampling consistent across the
    recall and ranking modules.
    """
    size = min(b, n)
    if size <= 0:
        return np.array([], dtype=int)
    return rng.choice(n, size=size, replace=False)


def _bootstat_from_samples(samples: np.ndarray) -> BootStat:
    low, high = np.percentile(samples, [2.5, 97.5])
    return BootStat(
        mean=float(np.mean(samples)),
        std=float(np.std(samples)),
        low=float(low),
        high=float(high),
        samples=samples,
    )


def counts_within(rmsd_to_state: np.ndarray, taus: np.ndarray) -> np.ndarray:
    """Count samples with RMSD <= each threshold in ``taus``.

    Parameters
    ----------
    rmsd_to_state:
        1-D array of RMSD values to a single reference state.
    taus:
        1-D array of distance thresholds.

    Returns
    -------
    np.ndarray
        Integer counts, same shape as ``taus``.
    """
    rmsd = np.asarray(rmsd_to_state, dtype=np.float64).ravel()
    tau_arr = np.asarray(taus, dtype=np.float64).ravel()
    return np.sum(rmsd[:, np.newaxis] <= tau_arr[np.newaxis, :], axis=0)


def success_at_b(k: int, n: int, b: int) -> float:
    """Hypergeometric success@B: probability of at least one hit in ``b`` draws.

    .. math::

        \\text{success@B}_s(\\tau) = 1 - \\frac{C(n - k_s(\\tau), b)}{C(n, b)}

    Parameters
    ----------
    k:
        Number of "hit" samples (RMSD <= tau) in the pool of ``n``.
    n:
        Total number of samples in the terminal ensemble.
    b:
        Subsample budget (draws without replacement).

    Returns
    -------
    float
        Success probability in [0, 1], or ``nan`` when ``n <= 0``.
    """
    if n <= 0:
        return float("nan")
    if b <= 0:
        return 0.0
    if k <= 0:
        return 0.0
    if b > n:
        b = n
    if k >= n:
        return 1.0
    return 1.0 - math.comb(n - k, b) / math.comb(n, b)


def weighted_success_at_b(
    hit_mask: np.ndarray,
    weights: np.ndarray,
    b: int,
    n_boot: int = 1000,
    seed: int = 0,
) -> BootStat:
    """Weighted-bootstrap estimate of success@B under importance weights.

    Each bootstrap trial draws ``min(b, n)`` distinct indices with probability
    proportional to normalized ``weights``, then records 1.0 if any draw is a hit.
    """
    hits = np.asarray(hit_mask, dtype=bool).ravel()
    w = np.asarray(weights, dtype=np.float64).ravel()
    n = hits.shape[0]
    if w.shape[0] != n:
        raise ValueError(f"hit_mask length {n} != weights length {w.shape[0]}")
    if n <= 0 or b <= 0:
        return _bootstat_from_samples(np.zeros(max(n_boot, 1), dtype=np.float64))

    w_sum = float(np.sum(w))
    if w_sum <= 0.0:
        return _bootstat_from_samples(np.full(n_boot, np.nan, dtype=np.float64))

    probs = w / w_sum
    rng = np.random.default_rng(seed)
    size = min(int(b), n)
    trials = np.empty(n_boot, dtype=np.float64)
    for trial in range(n_boot):
        idx = rng.choice(n, size=size, replace=False, p=probs)
        trials[trial] = float(np.any(hits[idx]))
    return _bootstat_from_samples(trials)


def coverage_curve(
    rmsd_to_state: np.ndarray,
    b: int,
    tau_grid: np.ndarray,
) -> np.ndarray:
    """success@B as a function of tau for a single reference state.

    Parameters
    ----------
    rmsd_to_state:
        1-D RMSD array for one state.
    b:
        Subsample budget.
    tau_grid:
        1-D array of distance thresholds.

    Returns
    -------
    np.ndarray
        success@B values, same shape as ``tau_grid``.
    """
    rmsd = np.asarray(rmsd_to_state, dtype=np.float64).ravel()
    taus = np.asarray(tau_grid, dtype=np.float64).ravel()
    n = len(rmsd)
    counts = counts_within(rmsd, taus)
    return np.array([success_at_b(int(k), n, b) for k in counts], dtype=np.float64)


def budget_curve(
    rmsd_to_state: np.ndarray,
    b_grid: np.ndarray,
    tau: float,
) -> np.ndarray:
    """success@B as a function of budget ``B`` for a fixed ``tau`` threshold."""
    rmsd = np.asarray(rmsd_to_state, dtype=np.float64).ravel()
    b_arr = np.asarray(b_grid, dtype=np.int64).ravel()
    n = len(rmsd)
    k = int(np.sum(rmsd <= float(tau)))
    return np.array([success_at_b(k, n, int(b)) for b in b_arr], dtype=np.float64)


def both_states_coverage(
    rmsd_by_state: np.ndarray,
    taus: np.ndarray,
    b: int,
    n_boot: int = 1000,
    seed: int = 0,
) -> BootStat:
    """Bootstrap estimate of joint multi-state coverage@B.

    A bootstrap trial counts as a hit (1.0) only if **all** states pass:
    ``min_{i in S} RMSD(x_i, r_s) <= tau_s`` for every state ``s``.

    Parameters
    ----------
    rmsd_by_state:
        Shape ``(n, S)`` — RMSD of each terminal sample to each reference state.
    taus:
        Shape ``(S,)`` — per-state distance thresholds.
    b:
        Subsample budget.
    n_boot:
        Number of bootstrap trials.
    seed:
        RNG seed for reproducibility.

    Returns
    -------
    BootStat
        Bootstrap statistics over binary trial outcomes.
    """
    rmsd = np.asarray(rmsd_by_state, dtype=np.float64)
    tau_arr = np.asarray(taus, dtype=np.float64).ravel()
    n, n_states = rmsd.shape
    if tau_arr.shape[0] != n_states:
        raise ValueError(f"taus length {tau_arr.shape[0]} != n_states {n_states}")

    rng = np.random.default_rng(seed)
    trials = np.empty(n_boot, dtype=np.float64)
    for trial in range(n_boot):
        idx = draw_subset_indices(rng, n, b)
        if idx.size == 0:
            trials[trial] = 0.0
            continue
        subset = rmsd[idx, :]
        mins = np.min(subset, axis=0)
        trials[trial] = float(np.all(mins <= tau_arr))
    return _bootstat_from_samples(trials)


def expected_min_rmsd(
    rmsd_to_state: np.ndarray,
    b: int,
    n_boot: int = 1000,
    seed: int = 0,
) -> BootStat:
    """Bootstrap estimate of E[min RMSD] under budget-B subsampling.

    Parameters
    ----------
    rmsd_to_state:
        1-D RMSD array for one reference state.
    b:
        Subsample budget.
    n_boot:
        Number of bootstrap trials.
    seed:
        RNG seed for reproducibility.

    Returns
    -------
    BootStat
        Bootstrap statistics over per-trial minimum RMSD values.
    """
    rmsd = np.asarray(rmsd_to_state, dtype=np.float64).ravel()
    n = len(rmsd)
    rng = np.random.default_rng(seed)
    trials = np.empty(n_boot, dtype=np.float64)
    for trial in range(n_boot):
        idx = draw_subset_indices(rng, n, b)
        if idx.size == 0:
            trials[trial] = float("nan")
        else:
            trials[trial] = float(np.min(rmsd[idx]))
    return _bootstat_from_samples(trials)
