"""Empirical first-passage times tau_b, occupation variances, and walk memory diagnostics.

Paper: Eq. (24) [eq:main-error-iid].

The error of an estimated landscape is a fluctuation of occupation numbers. For a stationary walk with the
distribution ``pi`` over bins, the number of visits ``n_b`` to bin ``b`` in ``t`` rounds obeys

    ``t Var(n_b) / <n_b>^2  ->  2 E[tau_b] + 1 - 1/pi_b``,

where ``tau_b`` is the first-passage time to ``b`` from a stationary start (zero when the walk starts in ``b``).
Independent draws have a geometric ``tau_b`` and the value ``1/pi_b - 1``; memory adds to it,

    ``E[tau_b] = 1/pi_b - 1 + sum_{k >= 1} (p_bb^(k) / pi_b - 1)``,

with ``p_bb^(k)`` the probability of being in ``b`` again ``k`` rounds after a visit.

The functions here measure both sides on records that hold one row per walker and round (:func:`walker_table`):

* the mean first-passage time of a bin from a boolean visit record (:func:`first_passage_stationary`), of a level of
  the height (:func:`level_passage`), and of a bin for the walk watched only inside a set of bins
  (:func:`trace_first_passage`);
* per bin of the domain, the variance of the occupation across walkers and within walkers against the
  first-passage side (:func:`occupation_walk`);
* the error such a walk gives at the rounds of a cell's error curve (:func:`error_from_walk`);
* the diffusion of the height of the walkers on the pooled landscape and the waits to its levels
  (:func:`height_walk`);
* the memory time from the returns to the bins and from the autocorrelation of the collective variables
  (:func:`memory_time`).

A *bin* of the walk is a block of several cells of the scoring grid (:func:`block_index`, :func:`domain_blocks`),
about the area of the kernel that smooths the landscape.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from tps_cofolding.analysis.scaling import (
    height_passage_closed_form,
    height_passage_time,
    return_ratio_gaussian,
    sum_over_lags,
)
from tps_cofolding.analysis.settings import ScalingSettings, WalkSettings

__all__ = [
    "block_index",
    "domain_blocks",
    "error_from_walk",
    "first_passage_stationary",
    "grid_position",
    "height_walk",
    "lag_grid",
    "level_passage",
    "memory_time",
    "occupation_walk",
    "trace_first_passage",
    "walker_table",
]


# ------------------------------------------------------------------------------------------------ records
def walker_table(round: np.ndarray, *columns: np.ndarray, check: bool = True) -> tuple[np.ndarray, ...]:
    """Columns of a sample table as ``(rounds, walkers)`` arrays.

    The table holds one row per walker and round, the rounds ``1..R`` in order and the walkers of a round in the
    same order every round, so that a column of the result follows one walker. With ``check`` a table of another
    layout raises ``ValueError``.
    """
    round = np.asarray(round)
    n_rounds = int(round.max())
    n_walkers = len(round) // n_rounds
    if check and not (len(round) == n_rounds * n_walkers
                      and (round.reshape(n_rounds, n_walkers) == np.arange(1, n_rounds + 1)[:, None]).all()):
        raise ValueError("the table does not hold the same walkers in every round, rounds in order")
    return tuple(np.asarray(c).reshape(n_rounds, n_walkers) for c in columns)


def grid_position(values: np.ndarray, value_range: Sequence[float], n_bins: int) -> np.ndarray:
    """Position along one axis in units of grid cells, ``(v - low) / (high - low) * n_bins``."""
    return (np.asarray(values, dtype=np.float64) - value_range[0]) / (value_range[1] - value_range[0]) * n_bins


def _cells(gx: np.ndarray, gy: np.ndarray, n_bins: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    finite = np.isfinite(gx) & np.isfinite(gy)
    fx = np.floor(np.where(finite, gx, -1.0)).astype(int)
    fy = np.floor(np.where(finite, gy, -1.0)).astype(int)
    inside = (fx >= 0) & (fx < n_bins) & (fy >= 0) & (fy < n_bins) & finite
    return fx, fy, inside


def block_index(gx: np.ndarray, gy: np.ndarray, n_bins: int, block: int) -> np.ndarray:
    """The block of ``block`` by ``block`` grid cells each position falls in, ``-1`` off the grid.

    ``gx`` and ``gy`` are positions in units of grid cells (:func:`grid_position`); blocks are numbered
    ``(ix // block) * (n_bins // block) + iy // block``.
    """
    fx, fy, inside = _cells(gx, gy, n_bins)
    nb = n_bins // block
    return np.where(inside, (fx // block) * nb + (fy // block), -1)


def domain_blocks(domain: np.ndarray, n_bins: int, block: int, share: float = 0.5) -> np.ndarray:
    """True for the blocks of which at least ``share`` of the grid cells lie in ``domain`` (a flattened boolean
    grid)."""
    nb = n_bins // block
    return domain.reshape(nb, block, nb, block).transpose(0, 2, 1, 3).reshape(nb * nb, block * block).mean(1) >= share


def lag_grid(max_lag: int, n_lags: int) -> np.ndarray:
    """Whole lags spaced geometrically from 1 to ``max_lag``, each once."""
    return np.unique(np.round(np.geomspace(1, max_lag, n_lags)).astype(int))


# ------------------------------------------------------------------------------------------------ first passage
def first_passage_stationary(visits: np.ndarray) -> tuple[float, float]:
    """Mean first-passage time to one bin from a stationary start, from a visit record.

    ``visits`` is boolean, ``(rounds, walkers)``. The estimate is the mean over start rounds and walkers of the
    wait to the next visit (zero on a visit). The record of a walker is closed periodically, so a start after its
    last visit waits for its first; a walker that never visits counts the length of the record for each start,
    which is a lower bound. Returns the estimate and the share of starts after a walker's last visit.
    """
    n_rounds, n_walkers = visits.shape
    total = 0.0
    censored = 0
    for w in range(n_walkers):
        idx = np.flatnonzero(visits[:, w])
        if idx.size == 0:
            total += n_rounds * n_rounds
            censored += n_rounds
            continue
        gaps = np.diff(np.r_[idx, idx[0] + n_rounds])  # the last gap closes the record periodically
        total += float((gaps * (gaps - 1) / 2).sum())
        censored += int(n_rounds - 1 - idx[-1])
    return total / (n_rounds * n_walkers), censored / (n_rounds * n_walkers)


def level_passage(heights: np.ndarray, level: float) -> tuple[float, float]:
    """Mean wait from a stationary start to the next crossing of a level by the height of a walker.

    ``heights`` is ``(rounds, walkers)``. A crossing is a round at which the walker is first on the other side of
    the level. The record is closed periodically, and a walker that never crosses counts its length. Returns the
    estimate and the share of starts after a walker's last crossing.
    """
    n_rounds, n_walkers = heights.shape
    side = heights >= level
    total = 0.0
    censored = 0
    for w in range(n_walkers):
        idx = np.flatnonzero(side[1:, w] != side[:-1, w]) + 1
        if idx.size == 0:
            total += n_rounds * n_rounds
            censored += n_rounds
            continue
        gaps = np.diff(np.r_[idx, idx[0] + n_rounds])
        total += float((gaps * (gaps + 1) / 2).sum())
        censored += int(n_rounds - idx[-1])
    return total / (n_rounds * n_walkers), censored / (n_rounds * n_walkers)


def trace_first_passage(
    sequences: Sequence[np.ndarray],
    bins: Sequence[int],
) -> tuple[dict[int, tuple[float, float]], float]:
    """First-passage times of the walk watched only inside a set of bins.

    ``sequences`` holds, per walker, the bins it visited with the rounds spent elsewhere dropped. For every bin
    that is visited the result holds its share of the watched rounds and its mean first-passage time in watched
    rounds (periodic closure; a walker that never visits it counts its own length). Also returns the total number
    of watched rounds.
    """
    lengths = np.array([len(s) for s in sequences], float)
    out: dict[int, tuple[float, float]] = {}
    for b in bins:
        total = 0.0
        n = 0.0
        for s in sequences:
            if len(s) == 0:
                continue
            idx = np.flatnonzero(s == b)
            n += idx.size
            if idx.size == 0:
                total += len(s) * len(s)
                continue
            gaps = np.diff(np.r_[idx, idx[0] + len(s)])
            total += float((gaps * (gaps - 1) / 2).sum())
        if n > 0:
            out[int(b)] = (n / lengths.sum(), total / lengths.sum())
    return out, float(lengths.sum())


# ------------------------------------------------------------------------------------------------ occupation
#: Columns of the per-bin table of :func:`occupation_walk`, in order.
BLOCK_COLUMNS = ("b", "pi", "v_walkers", "E_tau", "v_fp", "censored", "visiting", "inv_pi")


def occupation_walk(
    blocks: np.ndarray,
    in_domain: np.ndarray,
    settings: WalkSettings = WalkSettings(),
    *,
    start: int | None = None,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """The two sides of the occupation identity for every bin of the domain a cell visits.

    Parameters
    ----------
    blocks :
        ``(rounds, walkers)``: the bin of every walker at every round, ``-1`` off the grid (:func:`block_index`).
    in_domain :
        True for the bins of the domain (:func:`domain_blocks`).
    start :
        First round index used (default: the record without its first ``1 / settings.skip_fraction``).

    Returns
    -------
    summary :
        The share of rounds in which a walker changes bin, the number of bins scored, the mean and the median
        over bins of every column of the table, the median over bins of the first-passage side over the variance
        across walkers, and the median of the variance across walkers times ``pi`` (the inflation of the variance
        over independent draws from the same distribution).
    table :
        One entry per scored bin: the bin ``b``, its occupation ``pi``, the variance of the occupation fraction
        across walkers per sample ``v_walkers``, the batch-means variance within walkers for each batch length
        (``v_batch<L>``), the mean first-passage time ``E_tau``, the first-passage side ``v_fp``, the share of
        censored starts, the share of walkers that visit it, and ``1 / pi``.
    """
    n_rounds, n_walkers = blocks.shape
    t0 = n_rounds // settings.skip_fraction if start is None else start
    c = blocks[t0:]
    length = c.shape[0]
    batch_keys = tuple(f"v_batch{n}" for n in settings.batch_lengths)
    rows: dict[str, list[float]] = {k: [] for k in BLOCK_COLUMNS + batch_keys}
    for b in np.flatnonzero(in_domain):
        vis = c == b
        pi = vis.mean()
        if pi <= 0:
            continue
        per_walker = vis.mean(0)
        tau, censored = first_passage_stationary(vis)
        rows["b"].append(int(b))
        rows["pi"].append(float(pi))
        rows["v_walkers"].append(float(length * per_walker.var(ddof=1) / pi ** 2))
        for n, key in zip(settings.batch_lengths, batch_keys):  # batch means within walkers
            n_batches = length // n
            means = vis[: n_batches * n].reshape(n_batches, n, n_walkers).mean(1)
            rows[key].append(float(n * means.var(ddof=1) / pi ** 2))
        rows["E_tau"].append(tau)
        rows["v_fp"].append(2 * tau + 1 - 1 / pi)
        rows["censored"].append(censored)
        rows["visiting"].append(float((per_walker > 0).mean()))
        rows["inv_pi"].append(float(1 / pi))
    table = {k: np.array(v, dtype=np.int64 if k == "b" else np.float64) for k, v in rows.items()}
    summary: dict[str, Any] = {
        "rounds": n_rounds, "walkers": n_walkers, "t0": t0, "B": settings.block,
        "n_domain_blocks": int(in_domain.sum()),
        "move_share": float((blocks[t0 + 1:] != blocks[t0:-1]).mean()),
        "blocks_scored": len(table["b"]),
    }
    with np.errstate(invalid="ignore", divide="ignore"):
        for k in ("v_walkers", "v_fp", "inv_pi", "E_tau", "censored", "visiting") + batch_keys:
            summary[f"mean_{k}"] = float(np.nanmean(table[k]))
            summary[f"median_{k}"] = float(np.nanmedian(table[k]))
        summary["ratio_fp_over_walkers_median"] = float(np.nanmedian(table["v_fp"] / table["v_walkers"]))
        summary["g_median"] = float(np.nanmedian(table["v_walkers"] * table["pi"]))
    return summary, table


def error_from_walk(
    blocks: np.ndarray,
    in_domain: np.ndarray,
    rounds: Sequence[int],
    x: Sequence[float | None],
    error: Sequence[float | None],
    settings: WalkSettings = WalkSettings(),
) -> dict[str, Any]:
    """Compare empirical and first-passage landscape error ``eps(t) ~ (A_2 / N)^{1/2}`` across rounds.

    Paper: Eq. (24) [eq:main-error-iid].

    ``rounds``, ``x`` and ``error`` are the scoring rounds of the cell, the compute and the measured error there
    (:class:`~tps_cofolding.analysis.accuracy.CellScores`). ``A_2`` is measured once, on the record without its
    first part, for the walk as it is and for the walk watched on the domain alone. At each scoring round ``t``
    (from ``settings.min_round``), with the burn-in share ``f`` of the rounds dropped as the estimator does and
    ``N = N_w (t - ceil(f t))``:

    ``eps_var_raw``        linearised error from the variance of the occupation numbers across walkers,
    ``eps_var_centred``    the same with the fluctuation common to the bins removed, as the error does,
    ``eps_fp``             ``(A_2 / N)^(1/2)`` with the first-passage times of the walk,
    ``eps_fp_trace``       the same for the walk watched on the domain, ``N`` counting its rounds there,
    ``eps_memoryless``     with draws without memory from the same distribution.
    """
    n_rounds, n_walkers = blocks.shape
    ids = np.flatnonzero(in_domain)
    t0 = n_rounds // settings.skip_fraction
    c = blocks[t0:]
    v_fp, inv_pi = [], []
    for b in ids:
        vis = c == b
        pi = vis.mean()
        if pi <= 0:
            continue
        tau, _ = first_passage_stationary(vis)
        v_fp.append(2 * tau + 1 - 1 / pi)
        inv_pi.append(1 / pi)
    a2 = float(np.mean(v_fp))
    a2_memoryless = float(np.mean(inv_pi) - 1)
    watched = np.isin(c, ids)
    sequences = [c[watched[:, w], w] for w in range(n_walkers)]
    trace, _ = trace_first_passage(sequences, ids)
    share = float(watched.mean())
    a2_trace = float(np.mean([2 * tau + 1 - 1 / p for p, tau in trace.values()]))
    a2_trace_memoryless = float(np.mean([1 / p - 1 for p, tau in trace.values()]))
    curve = []
    f = settings.burnin_fraction
    for r, xr, e in zip(rounds, x, error):
        if r > n_rounds or r < settings.min_round:
            continue
        low = int(math.ceil(f * r))
        kept = r - low
        window = blocks[low:r]
        n = np.stack([(window == b).sum(0) for b in ids]).astype(float)  # bins x walkers
        ok = n.mean(1) > 0
        n = n[ok]
        relative = n / n.mean(1, keepdims=True) - 1.0
        raw = float(relative.var(1, ddof=1).mean() / n_walkers)
        centred = relative - relative.mean(0, keepdims=True)
        centred_var = float(centred.var(1, ddof=1).mean() / n_walkers)
        draws = n_walkers * kept
        curve.append({
            "round": int(r), "x": xr, "N": draws, "eps_measured": e, "eps_var_raw": math.sqrt(raw),
            "eps_var_centred": math.sqrt(centred_var), "eps_fp": math.sqrt(a2 / draws),
            "eps_fp_trace": math.sqrt(a2_trace / (draws * share)),
            "eps_memoryless": math.sqrt(a2_memoryless / draws), "blocks_seen": int(ok.sum()),
        })
    return {"walkers": n_walkers, "rounds": n_rounds, "A2_fp": a2, "A2_memoryless": a2_memoryless,
            "A2_trace": a2_trace, "A2_trace_memoryless": a2_trace_memoryless, "pi_domain": share,
            "A2_trace_per_sample": a2_trace / share, "n_blocks": int(len(ids)), "curve": curve}


# ------------------------------------------------------------------------------------------------ height
def height_walk(
    heights: np.ndarray,
    settings: WalkSettings = WalkSettings(),
    scaling: ScalingSettings = ScalingSettings(),
) -> dict[str, Any]:
    """The walk of the height of the walkers at stationarity.

    ``heights`` is ``(rounds, walkers)``: the height of every walker on the pooled landscape, ``nan`` where it is
    off the grid. The record is used without its first part, and only the walkers that stay on the grid and on
    visited bins throughout. Reports the diffusion coefficient ``<(u_{t+k} - u_t)^2> / 2k`` at several lags, over
    all heights and in ranges of height, and for every level the measured wait to its next crossing against the
    quadrature of the height's first-passage time with ``D_u`` from the settings, from lag 1 and from lag 10, and
    the closed form for an exponential density.
    """
    n_rounds = heights.shape[0]
    u = heights[n_rounds // settings.skip_fraction:]
    good = np.isfinite(u).all(0)
    u = u[:, good]
    res: dict[str, Any] = {"walkers_used": int(good.sum()), "rounds": int(u.shape[0]), "mean_u": float(u.mean()),
                           "q90_u": float(np.quantile(u, 0.9))}
    diffusion: dict[Any, float] = {}
    for k in settings.diffusion_lags:
        d2 = (u[k:] - u[:-k]) ** 2
        diffusion[k] = float(d2.mean() / (2 * k))
        for low, high in settings.diffusion_ranges:
            sel = (u[:-k] >= low) & (u[:-k] < high)
            if sel.sum() > settings.diffusion_min:
                diffusion[f"{k}_{low:g}-{high:g}"] = float(d2[sel].mean() / (2 * k))
    res["D_u"] = diffusion
    width = settings.height_bin
    density = np.histogram(u, bins=np.arange(0, settings.height_max + width, width))[0].astype(float)
    d_ref, gamma = scaling.height_diffusion, scaling.biasfactor
    res["levels"] = {}
    for a in settings.levels:
        tau, censored = level_passage(u, a)
        res["levels"][a] = {
            "measured": tau, "censored": censored,
            f"quad_D{d_ref:g}": height_passage_time(density, width, a, d_ref),
            "quad_D1": height_passage_time(density, width, a, diffusion[1]),
            "quad_D10": height_passage_time(density, width, a, diffusion[10]),
            f"exp_gamma{gamma:g}_D{d_ref:g}": height_passage_closed_form(a, gamma, d_ref),
        }
    return res


# ------------------------------------------------------------------------------------------------ memory
def memory_time(
    gx: np.ndarray,
    gy: np.ndarray,
    in_domain: np.ndarray,
    excess: np.ndarray,
    n_bins: int,
    settings: WalkSettings = WalkSettings(),
) -> dict[str, Any]:
    """The memory time of a walk, three ways.

    Parameters
    ----------
    gx, gy :
        ``(rounds, walkers)`` positions of the walkers in units of grid cells (:func:`grid_position`).
    in_domain :
        True for the bins of the domain (:func:`domain_blocks`).
    excess :
        ``E[tau_b] - (1/pi_b - 1)`` of every scored bin, from :func:`occupation_walk`.
    n_bins :
        Cells per axis of the grid.

    Returns
    -------
    dict
        ``excess_mean`` and its relative spread over bins; ``T_from_return_ratio``, the sum over lags of the
        measured surplus of returns ``p_bb^(k) / pi_b - 1`` averaged over the bins of the domain with equal
        weight; ``T_gaussian_closure``, the same sum with the return ratio of Gaussian collective variables
        whose autocorrelation is measured along the principal axes of their stationary covariance; the
        integrated autocorrelation time of each of the two; and the values at the lags reported one by one.
    """
    block = settings.block
    n_rounds = gx.shape[0]
    t0 = n_rounds // settings.skip_fraction
    x, y = gx[t0:], gy[t0:]
    length = x.shape[0]
    ok = np.isfinite(x).all(0) & np.isfinite(y).all(0)
    nb = n_bins // block
    cb = block_index(x, y, n_bins, block)
    ids = np.flatnonzero(in_domain)
    pi = np.array([(cb == b).mean() for b in ids])
    keep = pi > 0
    ids, pi = ids[keep], pi[keep]
    lut = np.full(nb * nb + 1, -1)  # the last entry answers the index -1 of a walker off the grid
    lut[ids] = np.arange(len(ids))
    idx = lut[cb]
    all_lags = lag_grid(settings.max_lag, settings.n_lags)
    # surplus of returns, averaged over the bins of the domain with equal weight (as A_2 averages over bins)
    ratio = []
    for k in all_lags[all_lags < length // 2]:
        a, b = idx[:-k], idx[k:]
        same = (a >= 0) & (a == b)
        num = np.bincount(a[same], minlength=len(ids)).astype(float)
        den = np.bincount(a[a >= 0], minlength=len(ids)).astype(float)
        ratio.append(float(np.mean(num / np.maximum(den, 1) / pi)))
    lags = all_lags[: len(ratio)]
    ratio = np.array(ratio)
    # autocorrelation of the whitened collective variables, for the walkers that stay on finite values
    pos = np.stack([x[:, ok], y[:, ok]], -1)
    pos = pos - pos.reshape(-1, 2).mean(0)
    cov = np.cov(pos.reshape(-1, 2).T)
    eigenvalues, axes = np.linalg.eigh(cov)
    white = pos @ axes / np.sqrt(eigenvalues)
    corr = np.array([[float((white[:-k, :, i] * white[k:, :, i]).mean()) for i in range(2)] for k in lags])
    gauss = return_ratio_gaussian(corr)
    excess = np.asarray(excess, dtype=float)
    at = [(i, int(k)) for i, k in enumerate(lags) if k in settings.lags_reported]
    return {
        "excess_mean": float(excess.mean()), "excess_sd_over_mean": float(excess.std() / excess.mean()),
        "T_from_return_ratio": sum_over_lags(lags, ratio - 1),
        "T_gaussian_closure": sum_over_lags(lags, gauss - 1),
        "tau_int_cv": [sum_over_lags(lags, corr[:, i]) for i in range(2)],
        "C_at": {k: [float(v) for v in corr[i]] for i, k in at},
        "ratio_at": {k: float(ratio[i]) for i, k in at},
        "gauss_at": {k: float(gauss[i]) for i, k in at},
        "lags": lags.tolist(), "ratio": ratio.tolist(), "gauss": gauss.tolist(), "max_lag": int(lags[-1]),
    }

