"""Shared distribution helpers for suite metrics."""

from __future__ import annotations

import numpy as np
from scipy.stats import entropy

_EPS = 1e-12


def normalize_distribution(p: np.ndarray) -> np.ndarray:
    """Normalize to a probability vector; uniform fallback if sum is zero."""
    p = np.asarray(p, dtype=np.float64) + _EPS
    total = float(np.sum(p))
    if total <= 0.0:
        return np.full(p.shape, 1.0 / p.size, dtype=np.float64)
    return p / total


def jensen_shannon(p: np.ndarray, q: np.ndarray) -> float:
    """Jensen-Shannon divergence between two distributions (nats)."""
    p_norm = normalize_distribution(p)
    q_norm = normalize_distribution(q)
    m = 0.5 * (p_norm + q_norm)
    return float(0.5 * entropy(p_norm, m) + 0.5 * entropy(q_norm, m))
