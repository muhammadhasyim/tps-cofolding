"""Ranking decomposition metrics for terminal ensemble quality.

Implements Section 2.3 of the TPS-OPES Evaluation Suite plan: best-of-B,
top-ranked, and random baseline RMSD decomposition plus AUROC for rankers.

All functions operate on plain NumPy arrays.

Metric summary
--------------
+---------------------------+------------------------------+----------------------------+
| Function                  | Measures                     | Source                     |
+===========================+==============================+============================+
| ranking_decomposition     | Best / top / random RMSD@B    | TPS-OPES Suite § 2.3      |
+---------------------------+------------------------------+----------------------------+
| ranking_auroc             | AUROC of ranking signal       | TPS-OPES Suite § 2.3      |
+---------------------------+------------------------------+----------------------------+

References
----------
TPS-OPES Evaluation Suite plan, Section 2.3 (ranking metrics).
"""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata

from tps_cofolding.evaluation.suite.recall import draw_subset_indices

__all__ = [
    "ranking_auroc",
    "ranking_decomposition",
]


def ranking_decomposition(
    rmsd_to_state: np.ndarray,
    scores: np.ndarray,
    b: int,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict[str, float]:
    """Decompose budget-B RMSD into best, top-ranked, and random baselines.

    Parameters
    ----------
    rmsd_to_state:
        Shape ``(n,)`` — RMSD to a single reference state.
    scores:
        Shape ``(n,)`` — ranking signal (higher is better).
    b:
        Subsample budget.
    n_boot:
        Number of bootstrap trials.
    seed:
        RNG seed for reproducibility.

    Returns
    -------
    dict
        ``{"best": float, "top": float, "random": float, "gap": float}`` where
        ``gap = top - best`` (value left on the table by the ranker).
    """
    rmsd = np.asarray(rmsd_to_state, dtype=np.float64).ravel()
    sc = np.asarray(scores, dtype=np.float64).ravel()
    n = len(rmsd)
    if len(sc) != n:
        raise ValueError(f"scores length {len(sc)} != rmsd length {n}")

    rng = np.random.default_rng(seed)
    best_vals = np.empty(n_boot, dtype=np.float64)
    top_vals = np.empty(n_boot, dtype=np.float64)
    random_vals = np.empty(n_boot, dtype=np.float64)

    for trial in range(n_boot):
        idx = draw_subset_indices(rng, n, b)
        if idx.size == 0:
            best_vals[trial] = float("nan")
            top_vals[trial] = float("nan")
            random_vals[trial] = float("nan")
            continue
        subset_rmsd = rmsd[idx]
        subset_scores = sc[idx]
        best_vals[trial] = float(np.min(subset_rmsd))
        top_idx = int(np.argmax(subset_scores))
        top_vals[trial] = float(subset_rmsd[top_idx])
        # A marginal uniform pick from a uniformly-random subset is itself a
        # fresh uniform pick over the full population (by symmetry), so this
        # is "the expected RMSD of one randomly selected model with no
        # ranking" — mirrors Skrinjar et al. Fig. 6's random baseline.
        random_vals[trial] = float(subset_rmsd[rng.integers(len(subset_rmsd))])

    best_mean = float(np.nanmean(best_vals))
    top_mean = float(np.nanmean(top_vals))
    random_mean = float(np.nanmean(random_vals))
    return {
        "best": best_mean,
        "top": top_mean,
        "random": random_mean,
        "gap": top_mean - best_mean,
    }


def ranking_auroc(in_basin: np.ndarray, scores: np.ndarray) -> float:
    """AUROC of a ranking signal for basin membership (Mann-Whitney formula).

    Parameters
    ----------
    in_basin:
        Shape ``(n,)`` bool — positives (in-basin samples).
    scores:
        Shape ``(n,)`` float — ranking signal (higher is better).

    Returns
    -------
    float
        AUROC in [0, 1], or ``nan`` if there are no positives or no negatives.
    """
    labels = np.asarray(in_basin, dtype=bool).ravel()
    sc = np.asarray(scores, dtype=np.float64).ravel()
    n_pos = int(np.sum(labels))
    n_neg = int(np.sum(~labels))
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    ranks = rankdata(sc)
    rank_sum_pos = float(np.sum(ranks[labels]))
    return (rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
