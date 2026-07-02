"""Precision / population metrics for terminal ensemble quality.

Implements Section 2.2 of the TPS-OPES Evaluation Suite plan: basin purity,
per-state precision, thermodynamic populations from OPES weights, and
PoseBusters-gated precision.

All functions operate on plain NumPy arrays.

Metric summary
--------------
+---------------------------+------------------------------+----------------------------+
| Function                  | Measures                     | Source                     |
+===========================+==============================+============================+
| basin_purity              | Fraction near any state       | TPS-OPES Suite § 2.2      |
+---------------------------+------------------------------+----------------------------+
| per_state_precision       | Fraction within tau of state  | TPS-OPES Suite § 2.2      |
+---------------------------+------------------------------+----------------------------+
| thermodynamic_populations | Weighted basin populations    | TPS-OPES Suite § 2.2      |
+---------------------------+------------------------------+----------------------------+
| population_error          | L1 and JS population error    | TPS-OPES Suite § 2.2      |
+---------------------------+------------------------------+----------------------------+
| pb_valid_precision        | PB-valid gated precision      | TPS-OPES Suite § 2.2      |
+---------------------------+------------------------------+----------------------------+

References
----------
TPS-OPES Evaluation Suite plan, Section 2.2 (precision / population metrics).
"""

from __future__ import annotations

import numpy as np
from scipy.stats import entropy

__all__ = [
    "basin_purity",
    "pb_valid_precision",
    "per_state_precision",
    "per_state_precision_weighted",
    "population_error",
    "thermodynamic_populations",
]

_EPS = 1e-12


def _normalize_distribution(p: np.ndarray) -> np.ndarray:
    """Normalize to a probability vector; uniform fallback if sum is zero."""
    # Epsilon floor: numerical safety against log(0) in the KL/entropy terms
    # of population_error's JS divergence when an input entry is exactly
    # zero; harmless on well-formed (strictly positive) inputs.
    p = np.asarray(p, dtype=np.float64) + _EPS
    total = float(np.sum(p))
    if total <= 0.0:
        return np.full(p.shape, 1.0 / p.size, dtype=np.float64)
    return p / total


def _jensen_shannon(p: np.ndarray, q: np.ndarray) -> float:
    p_norm = _normalize_distribution(p)
    q_norm = _normalize_distribution(q)
    m = 0.5 * (p_norm + q_norm)
    return float(0.5 * entropy(p_norm, m) + 0.5 * entropy(q_norm, m))


def basin_purity(rmsd_by_state: np.ndarray, taus: np.ndarray) -> float:
    """Fraction of samples within tau of at least one reference state.

    .. math::

        \\text{purity} = \\frac{1}{n} \\sum_i \\mathbf{1}(\\exists s: \\text{RMSD}(x_i, r_s) \\le \\tau_s)

    Parameters
    ----------
    rmsd_by_state:
        Shape ``(n, S)``.
    taus:
        Shape ``(S,)``.

    Returns
    -------
    float
        Purity in [0, 1].
    """
    rmsd = np.asarray(rmsd_by_state, dtype=np.float64)
    tau_arr = np.asarray(taus, dtype=np.float64).ravel()
    within = rmsd <= tau_arr[np.newaxis, :]
    in_any = np.any(within, axis=1)
    return float(np.mean(in_any))


def per_state_precision(rmsd_to_state: np.ndarray, tau: float) -> float:
    """Fraction of samples within ``tau`` of a single targeted state.

    .. math::

        \\text{prec}_{s^*}@B = k_{s^*} / n

    Under i.i.d. sampling with replacement, this equals the expected fraction
    of any B-sample draw that hits state ``s*`` (budget-independent).

    Parameters
    ----------
    rmsd_to_state:
        1-D RMSD array for one reference state.
    tau:
        Distance threshold.

    Returns
    -------
    float
        Precision in [0, 1].
    """
    rmsd = np.asarray(rmsd_to_state, dtype=np.float64).ravel()
    n = len(rmsd)
    if n == 0:
        return float("nan")
    k = int(np.sum(rmsd <= tau))
    return k / n


def per_state_precision_weighted(
    hit_mask: np.ndarray,
    weights: np.ndarray,
) -> float:
    """Self-normalized weighted fraction of samples classified as hits."""
    hits = np.asarray(hit_mask, dtype=bool).ravel()
    w = np.asarray(weights, dtype=np.float64).ravel()
    if hits.shape[0] != w.shape[0]:
        raise ValueError("hit_mask and weights must have the same length")
    w_sum = float(np.sum(w))
    if w_sum <= 0.0:
        return float("nan")
    return float(np.sum(w * hits.astype(np.float64)) / w_sum)


def thermodynamic_populations(
    basin_mask: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    """OPES-weighted thermodynamic basin populations.

    .. math::

        \\hat{\\pi}_s = \\frac{\\sum_i w_i \\, \\mathbf{1}_{B_s}(x_i)}{\\sum_i w_i}

    Basins need not be mutually exclusive; each basin's mass is computed
    independently.

    Parameters
    ----------
    basin_mask:
        Shape ``(n, S)`` bool — True where sample ``i`` is inside basin ``s``.
    weights:
        Shape ``(n,)`` non-negative OPES importance weights.

    Returns
    -------
    np.ndarray
        Shape ``(S,)`` weighted populations, or all-``nan`` if ``sum(weights)==0``.
    """
    mask = np.asarray(basin_mask, dtype=bool)
    w = np.asarray(weights, dtype=np.float64).ravel()
    n_states = mask.shape[1]
    w_sum = float(np.sum(w))
    if w_sum == 0.0:
        return np.full(n_states, np.nan, dtype=np.float64)
    weighted = w[:, np.newaxis] * mask.astype(np.float64)
    return np.sum(weighted, axis=0) / w_sum


def population_error(pi_hat: np.ndarray, pi_ref: np.ndarray) -> dict[str, float]:
    """Pointwise population error between estimated and reference populations.

    Parameters
    ----------
    pi_hat:
        Estimated populations, shape ``(S,)``.
    pi_ref:
        Reference populations, shape ``(S,)``.

    Returns
    -------
    dict
        ``{"l1": float, "js": float}``.  Despite the key name, ``"l1"`` is the
        MEAN absolute error across the ``S`` basins (``(1/S) * sum_s |diff_s|``),
        not the raw (unnormalized) L1/sum-of-absolute-differences — this
        matches the plan's ``PopErr = (1/S) sum_s |pi_hat_s - pi_ref_s|``
        formula exactly.  ``"js"`` is the JS divergence (nats); distributions
        are normalized before JS, and zero-sum inputs fall back to uniform.
    """
    hat = np.asarray(pi_hat, dtype=np.float64).ravel()
    ref = np.asarray(pi_ref, dtype=np.float64).ravel()
    if hat.shape != ref.shape:
        raise ValueError(f"pi_hat shape {hat.shape} != pi_ref shape {ref.shape}")
    l1 = float(np.mean(np.abs(hat - ref)))
    js = _jensen_shannon(hat, ref)
    return {"l1": l1, "js": js}


def pb_valid_precision(
    in_basin: np.ndarray,
    pb_valid: np.ndarray,
    lddt_pli: np.ndarray,
    thr: float = 0.8,
) -> float:
    """PoseBusters- and LDDT-PLI-gated precision within a basin.

    .. math::

        \\text{prec}^\\text{PB}_s =
        \\frac{|\\{i : x_i \\in B_s \\land \\text{PBvalid}(x_i)
        \\land \\text{LDDT-PLI}(x_i) > \\text{thr}\\}|}{|B_s|}

    Parameters
    ----------
    in_basin:
        Shape ``(n,)`` bool — samples counted toward precision. When
        :func:`report.compute_case_metrics` has ``rmsd_to_{target}`` CV values,
        this is the recall mask ``rmsd <= tau_rmsd``; otherwise it falls back to
        the configured basin box membership.
    pb_valid:
        Shape ``(n,)`` bool — passed PoseBusters checks.
    lddt_pli:
        Shape ``(n,)`` float in [0, 1]; ``nan`` values fail the threshold.
    thr:
        LDDT-PLI threshold (default 0.8).

    Returns
    -------
    float
        Gated precision, or ``nan`` if no samples are in the basin.
    """
    in_b = np.asarray(in_basin, dtype=bool).ravel()
    pb = np.asarray(pb_valid, dtype=bool).ravel()
    lddt = np.asarray(lddt_pli, dtype=np.float64).ravel()
    n_in = int(np.sum(in_b))
    if n_in == 0:
        return float("nan")
    lddt_pass = np.isfinite(lddt) & (lddt > thr)
    n_valid = int(np.sum(in_b & pb & lddt_pass))
    return n_valid / n_in
