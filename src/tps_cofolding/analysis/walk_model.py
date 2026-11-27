"""A Gaussian model of the shooting move under a flattening bias, with no fitted parameter.

The collective variables ``xi`` are ``d`` standard normal variables under the model, so the height above the
minimum is ``u = |xi|^2 / 2``. Each of them is a sum of components, ``xi = sum_j a_j e_j`` with standard normal
``e_j``: component ``j`` is the part of the final value that the noise injected at level ``j`` of the sampler's
ladder of noise levels decides. For Gaussian data of variance ``v`` under a variance-exploding diffusion the part
still undecided at noise level ``sigma`` has the variance share ``S(sigma) = sigma^2 / (v + sigma^2)``, and
``a_j^2 = S(sigma_j) - S(sigma_{j+1})`` (:func:`noise_levels`, :func:`component_amplitudes`).

A shooting move draws a level ``k`` and refreshes the components ``j >= k`` with correlation ``rho``,
``e_j' = rho e_j + (1 - rho^2)^(1/2) z_j``. It leaves the unbiased model invariant. The walk targets the converged
well-tempered distribution ``q ~ exp(-g(u))`` with ``g = u / gamma`` below the saturation of the bias and
``g = u - barrier`` above (:func:`flattened_height`), so a move is accepted with probability
``min{1, exp[-(g(u') - u') + (g(u) - u)]}``.

:func:`simulate_coverage` runs the walk from draws of the unbiased model and records the coverage of the region
``u <= cap`` and the heights of the walkers; :func:`simulate_stationary` records the positions at stationarity.
The three checks of the first-passage laws on the model follow: :func:`model_first_passage`,
:func:`model_levels`, :func:`model_memory_time` and :func:`model_narrow_capture`.

Every simulation consumes one random stream, ``numpy.random.default_rng(seed)``, in a fixed order: the initial
components; then per round the noise levels of the walkers (``edm`` mode only), the refreshed components and the
acceptance draws.
"""
from __future__ import annotations

from math import gamma as gamma_function
from math import pi
from typing import Any

import numpy as np

from tps_cofolding.analysis.first_passage import first_passage_stationary, lag_grid, level_passage
from tps_cofolding.analysis.scaling import (
    height_passage_closed_form,
    height_passage_time,
    narrow_capture,
    ou_memory_time,
    relaxation_rounds,
    return_ratio_gaussian,
    sum_over_lags,
)
from tps_cofolding.analysis.settings import WalkModelSettings

__all__ = [
    "cell_keys",
    "component_amplitudes",
    "flattened_height",
    "model_first_passage",
    "model_levels",
    "model_memory_time",
    "model_narrow_capture",
    "noise_levels",
    "scored_cells",
    "simulate_coverage",
    "simulate_stationary",
]


def noise_levels(n_levels: int = 200, sigma_max: float = 160.0, sigma_min: float = 0.0064, rho: float = 7.0) -> np.ndarray:
    """The ladder of noise levels of the sampler, from ``sigma_max`` down to ``sigma_min``."""
    i = np.arange(n_levels) / (n_levels - 1)
    return (sigma_max ** (1 / rho) + i * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))) ** rho


def component_amplitudes(levels: np.ndarray, data_variance: float) -> np.ndarray:
    """Amplitudes ``a_j`` of the components decided at each noise level (their squares sum to one; the first
    carries the share above the highest level)."""
    share = levels ** 2 / (data_variance + levels ** 2)
    a2 = share - np.append(share[1:], 0.0)
    a2 = a2 / a2.sum()
    return np.sqrt(a2)


def flattened_height(u: np.ndarray, biasfactor: float, barrier: float) -> np.ndarray:
    """``g(u)`` of the converged well-tempered distribution ``exp(-g(u))``: ``u / biasfactor`` below
    ``barrier / (1 - 1 / biasfactor)``, ``u - barrier`` above."""
    saturation = barrier / (1 - 1 / biasfactor)
    return np.where(u < saturation, u / biasfactor, u - barrier)


def _start(s: WalkModelSettings):
    rng = np.random.default_rng(s.seed)
    levels = noise_levels(s.n_levels, s.sigma_max, s.sigma_min, s.rho_levels)
    a = component_amplitudes(levels, s.data_variance)
    e = rng.standard_normal((s.walkers, s.n_levels, s.dimensions))
    xi = np.einsum("j,wjd->wd", a, e)
    return rng, levels, a, e, xi


def _propose(rng, s: WalkModelSettings, log_levels: np.ndarray, a: np.ndarray, e: np.ndarray):
    """One shooting move per walker: the refreshed components and the positions they give."""
    w, n = s.walkers, s.n_levels
    if s.mode == "edm":
        sigma = s.sigma_data * np.exp(s.p_mean + s.p_std * rng.standard_normal(w))
        k = np.abs(np.log(sigma)[:, None] - log_levels[None, :]).argmin(1)
    else:
        k = np.zeros(w, dtype=int)
    mask = (np.arange(n)[None, :] >= k[:, None])[:, :, None]
    z = rng.standard_normal((w, n, s.dimensions))
    e_new = np.where(mask, s.correlation * e + np.sqrt(1 - s.correlation ** 2) * z, e)
    return e_new, np.einsum("j,wjd->wd", a, e_new)


def _log_ratio(u: np.ndarray, u_new: np.ndarray, s: WalkModelSettings) -> np.ndarray:
    # the proposal is reversible with respect to the unbiased model, the target is the flattened one
    return (-(flattened_height(u_new, s.biasfactor, s.barrier) - u_new)
            + (flattened_height(u, s.biasfactor, s.barrier) - u))


def simulate_coverage(settings: WalkModelSettings = WalkModelSettings()) -> dict[str, Any]:
    """The walk from draws of the unbiased model: coverage of the region ``u <= cap`` and heights over rounds.

    The region is cut into cubic cells sized to give about ``settings.n_cells`` of them; the coverage is the
    number of cells visited over the number of cells whose centre lies in the region. Returns, at rounds spaced
    geometrically: the coverage, the mean, the 0.9 quantile and the largest height so far of the walkers, and
    the acceptance since the last recorded round; and the number of cells of the region.
    """
    s = settings
    d = s.dimensions
    rng, levels, a, e, xi = _start(s)
    volume = pi ** (d / 2) / gamma_function(d / 2 + 1) * (2 * s.cap) ** (d / 2)
    h = (volume / s.n_cells) ** (1 / d)
    m = int(np.ceil(np.sqrt(2 * s.cap) / h)) + 1
    grid = np.stack(np.meshgrid(*[(np.arange(-m, m) + 0.5) * h] * d, indexing="ij"), -1).reshape(-1, d)
    n_support = int(((grid ** 2).sum(1) / 2 <= s.cap).sum())
    log_levels = np.log(levels)
    marks = np.unique(np.round(np.geomspace(1, s.rounds, s.n_marks)).astype(int))
    out: dict[str, Any] = {"rounds": [], "coverage": [], "u_mean": [], "u_q90": [], "u_max": [], "acc": []}
    visited: set[tuple[int, ...]] = set()
    accepted: list[float] = []
    u_max = 0.0
    for t in range(1, s.rounds + 1):
        e_new, xi_new = _propose(rng, s, log_levels, a, e)
        u, u_new = (xi ** 2).sum(1) / 2, (xi_new ** 2).sum(1) / 2
        ok = np.log(rng.random(s.walkers)) < _log_ratio(u, u_new, s)
        e[ok] = e_new[ok]
        xi[ok] = xi_new[ok]
        accepted.append(ok.mean())
        u = (xi ** 2).sum(1) / 2
        u_max = max(u_max, float(u.max()))
        inside = u <= s.cap
        for cell in map(tuple, np.floor(xi[inside] / h).astype(int)):
            visited.add(cell)
        if t in marks:
            out["rounds"].append(int(t))
            out["coverage"].append(len(visited) / n_support)
            out["u_mean"].append(float(u.mean()))
            out["u_q90"].append(float(np.quantile(u, 0.9)))
            out["u_max"].append(u_max)
            out["acc"].append(float(np.mean(accepted)))
            accepted = []
    out["n_support"] = n_support
    return out


def simulate_stationary(settings: WalkModelSettings = WalkModelSettings()) -> tuple[np.ndarray, np.ndarray, float]:
    """The walk at stationarity: positions of the walkers at every round after the first ``settings.burn``.

    Returns the positions ``(rounds - burn, walkers, d)``, the heights, and half the mean squared accepted change
    of the height per round (rejections count as zero), which is the diffusion coefficient of the height.
    """
    s = settings
    rng, levels, a, e, xi = _start(s)
    log_levels = np.log(levels)
    n = s.rounds - s.burn
    positions = np.zeros((n, s.walkers, s.dimensions))
    heights = np.zeros((n, s.walkers))
    squared: list[float] = []
    for t in range(s.rounds):
        e_new, xi_new = _propose(rng, s, log_levels, a, e)
        u, u_new = (xi ** 2).sum(1) / 2, (xi_new ** 2).sum(1) / 2
        ok = np.log(rng.random(s.walkers)) < _log_ratio(u, u_new, s)
        e[ok] = e_new[ok]
        xi[ok] = xi_new[ok]
        if t >= s.burn:
            positions[t - s.burn] = xi
            heights[t - s.burn] = (xi ** 2).sum(1) / 2
            squared.append(np.where(ok, (u_new - u) ** 2, 0.0).mean())
    return positions, heights, 0.5 * float(np.mean(squared))


# ------------------------------------------------------------------------------------------------ cells
def cell_keys(cells: np.ndarray) -> np.ndarray:
    """One integer per cell of a one- or two-dimensional record of cell indices, ``i * 1000 + j``."""
    cells = np.asarray(cells)
    if cells.shape[-1] == 1:
        return cells[..., 0].astype(np.int64)
    return cells[..., 0].astype(np.int64) * 1000 + cells[..., 1].astype(np.int64)


def scored_cells(
    keys: np.ndarray,
    width: float,
    domain_height: float,
    dimensions: int = 2,
    *,
    half_plane: bool = False,
) -> list[tuple[int, float]]:
    """The visited cells whose centre lies at a height of at most ``domain_height``, as ``(key, height)``.

    With ``half_plane`` a key is taken apart by floor division, ``i = key // 1000`` and ``j = key - 1000 i``,
    which gives a wrong, far-away centre to every cell with a negative second index; only the cells of the half
    plane ``j >= 0`` are then scored. By the symmetry of the model their statistics are those of all cells. The
    first-passage check of the paper was computed this way.
    """
    out = []
    for k in np.unique(keys):
        if dimensions == 2:
            i = np.round(float(k // 1000)) if half_plane else np.round(k / 1000.0)
            centre = (np.array([i, k - i * 1000]) + 0.5) * width
        else:
            centre = (np.array([float(k)]) + 0.5) * width
        height = float((centre ** 2).sum() / 2)
        if height <= domain_height:
            out.append((int(k), height))
    return out


# ------------------------------------------------------------------------------------------------ checks
def model_first_passage(settings: WalkModelSettings = WalkModelSettings(), *, half_plane: bool = False) -> dict[str, Any]:
    """The two sides of the occupation identity in the model, and the value of draws without memory.

    Means over the scored cells of: ``1 / pi``; the variance of the occupation across walkers per sample
    (``A2_walkers``); the first-passage side ``2 E[tau] + 1 - 1/pi`` (``A2_fp``); the mean first-passage time; the
    share of censored starts; and the variance across walkers times ``pi``.
    """
    s = settings
    positions, heights, diffusion = simulate_stationary(s)
    cells = np.floor(positions / s.cell_width).astype(np.int16)
    n_rounds, n_walkers, _ = cells.shape
    keys = cell_keys(cells)
    rows = []
    for k, height in scored_cells(keys, s.cell_width, s.domain_height, s.dimensions, half_plane=half_plane):
        vis = keys == k
        p = vis.mean()
        tau, censored = first_passage_stationary(vis)
        per_walker = vis.mean(0)
        rows.append((height, p, n_rounds * per_walker.var(ddof=1) / p ** 2, 2 * tau + 1 - 1 / p, tau, censored))
    a = np.array(rows)
    return {"H": s.cell_width, "udom": s.domain_height, "gamma": s.biasfactor, "dE": s.barrier, "n_bins": len(a),
            "D_u": diffusion, "mean_u": float(_single(heights).mean()), "mean_inv_pi": float((1 / a[:, 1]).mean()),
            "A2_walkers": float(a[:, 2].mean()), "A2_fp": float(a[:, 3].mean()), "mean_E_tau": float(a[:, 4].mean()),
            "censored": float(a[:, 5].mean()), "g": float((a[:, 2] * a[:, 1]).mean()), "rounds": n_rounds,
            "walkers": n_walkers}


def model_levels(
    settings: WalkModelSettings = WalkModelSettings(),
    levels: tuple[float, ...] = (0.5, 1, 2, 3, 4, 6, 8, 10),
    *,
    height_bin: float = 0.25,
    height_max: float = 80.0,
    lag: int = 10,
) -> dict[str, Any]:
    """Mean first-passage time of the height to a level in the model against the closed form for an exponential
    density and against the quadrature with the model's own density of heights."""
    s = settings
    _, heights, diffusion = simulate_stationary(s)
    u = _single(heights).astype(float)
    density = np.histogram(u, bins=np.arange(0, height_max + height_bin, height_bin))[0].astype(float)
    rows = {}
    for a in levels:
        tau, censored = level_passage(u, a)
        rows[a] = {"measured": tau, "censored": censored,
                   "closed_form": height_passage_closed_form(a, s.biasfactor, diffusion),
                   "quadrature": height_passage_time(density, height_bin, a, diffusion)}
    return {"D_u_accepted_steps": diffusion,
            f"D_u_lag{lag}": float(((u[lag:] - u[:-lag]) ** 2).mean() / (2 * lag)),
            "mean_u": float(u.mean()), "levels": rows}


def _single(values: np.ndarray) -> np.ndarray:
    """A record as it is kept, in single precision (the checks below were computed from records so kept)."""
    return values.astype(np.float32)


def _stationary_positions(s: WalkModelSettings) -> np.ndarray:
    if s.dimensions != 2:
        raise ValueError("this check is written for two collective variables")
    return _single(simulate_stationary(s)[0]).astype(float)


def model_memory_time(
    settings: WalkModelSettings = WalkModelSettings(),
    *,
    max_lag: int = 3000,
    n_lags: int = 70,
) -> dict[str, Any]:
    """The memory time in the model: the excess of the first-passage time over its memoryless value, the sum of
    the surplus of returns, the Gaussian closure from the autocorrelation of the collective variables, and the
    estimate for one exponential autocorrelation with the measured and with the predicted relaxation time."""
    s = settings
    x = _stationary_positions(s)
    n_rounds = x.shape[0]
    u = (x ** 2).sum(-1) / 2
    diffusion = float(0.5 * ((u[1:] - u[:-1]) ** 2).mean())
    keys = cell_keys(np.floor(x / s.cell_width).astype(np.int64))
    ids = np.array([k for k, _ in scored_cells(keys, s.cell_width, s.domain_height)])
    idx = np.searchsorted(ids, keys)
    idx = np.where((idx < len(ids)) & (ids[np.clip(idx, 0, len(ids) - 1)] == keys), idx, -1)
    p = np.array([(idx == i).mean() for i in range(len(ids))])
    taus = np.array([first_passage_stationary(idx == i)[0] for i in range(len(ids))])
    excess = taus - (1 / p - 1)
    lags = lag_grid(max_lag, n_lags)
    lags = lags[lags < n_rounds // 2]
    ratio = []
    for k in lags:
        a, b = idx[:-k], idx[k:]
        same = (a >= 0) & (a == b)
        ratio.append(float(np.mean(np.bincount(a[same], minlength=len(ids))
                                   / np.maximum(np.bincount(a[a >= 0], minlength=len(ids)), 1) / p)))
    ratio = np.array(ratio)
    var = x.reshape(-1, 2).var(0)
    corr = np.array([[float((x[:-k, :, i] * x[k:, :, i]).mean() / var[i]) for i in range(2)] for k in lags])
    gauss = return_ratio_gaussian(corr)
    tau_c = float(np.mean([sum_over_lags(lags, corr[:, i]) for i in range(2)]))
    predicted = relaxation_rounds(s.biasfactor, diffusion)
    return {
        "H": s.cell_width, "gamma": s.biasfactor, "dE": s.barrier, "D_u": diffusion, "var_cv": float(var.mean()),
        "mean_u": float(u.mean()), "excess_first_passage": float(excess.mean()),
        "excess_sd_over_mean": float(excess.std() / excess.mean()),
        "T_return_ratio": sum_over_lags(lags, ratio - 1), "T_gaussian_closure": sum_over_lags(lags, gauss - 1),
        "tau_int_cv": tau_c, "tau_c_estimate_2gamma2_over_Du": predicted,
        "tau_c_estimate_2var_meanu_over_Du": 2 * float(var.mean()) * float(u.mean()) / diffusion,
        "T_ou_from_measured_tau": ou_memory_time(tau_c), "T_ou_from_gamma": ou_memory_time(predicted),
        "C1": [float(c) for c in corr[0]], "C100": [float(c) for c in corr[np.argmin(abs(lags - 100))]],
    }


def model_narrow_capture(settings: WalkModelSettings = WalkModelSettings()) -> dict[str, Any]:
    """The first-passage time to a cell from the local statistics of the steps
    (:func:`~tps_cofolding.analysis.scaling.narrow_capture`) against the measured one, in the model: once with the
    acceptance and the diffusion coefficient measured in each cell, once with those of a harmonic basin,
    ``D = D_u / (2 u)``."""
    s = settings
    width = s.cell_width
    x = _stationary_positions(s)
    u = (x ** 2).sum(-1) / 2
    dx = x[1:] - x[:-1]
    moved = (dx ** 2).sum(-1) > 0
    diffusion = float(0.5 * ((u[1:] - u[:-1]) ** 2).mean())
    alpha = float(moved.mean())
    keys = cell_keys(np.floor(x / width).astype(np.int64))
    rows = []
    for k, height in scored_cells(keys, width, s.domain_height):
        vis = keys == k
        p = vis.mean()
        tau, _ = first_passage_stationary(vis)
        here = vis[:-1]
        a_cell = float(moved[here].mean())
        d_cell = float((dx[here] ** 2).sum(-1).mean() / 4)  # per coordinate and round; a rejection is a zero step
        d_harmonic = diffusion / (2 * max(height, width * width / 12))
        t_local, v_local = narrow_capture(width * width, d_cell, a_cell, p)
        t_harmonic, v_harmonic = narrow_capture(width * width, d_harmonic, alpha, p)
        rows.append((height, p, tau, 2 * tau + 1 - 1 / p, t_local, v_local, t_harmonic, v_harmonic, a_cell, d_cell,
                     d_harmonic))
    a = np.array(rows)
    return {
        "H": width, "udom": s.domain_height, "gamma": s.biasfactor, "dE": s.barrier, "n_bins": len(a),
        "D_u": diffusion, "alpha": alpha, "E_tau_measured": float(a[:, 2].mean()),
        "E_tau_local": float(a[:, 4].mean()), "E_tau_harmonic": float(a[:, 6].mean()),
        "A2_measured": float(a[:, 3].mean()), "A2_local": float(a[:, 5].mean()),
        "A2_harmonic": float(a[:, 7].mean()), "memoryless": float((1 / a[:, 1]).mean() - 1),
        "median_ratio_local": float(np.median(a[:, 4] / a[:, 2])),
        "median_ratio_harmonic": float(np.median(a[:, 6] / a[:, 2])),
        "D_b_over_harmonic_median": float(np.median(a[:, 9] / a[:, 10])), "alpha_bins_mean": float(a[:, 8].mean()),
    }

