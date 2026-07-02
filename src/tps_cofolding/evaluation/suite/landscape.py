"""Free-energy landscape comparison metrics (FES RMSE, barrier error, population JS).

Implements Section 2.4 of the TPS-OPES Evaluation Suite plan: compare OPES
kernel FES estimates against reference FES grids from NPZ artifacts.

Reference FES is interpolated onto the model grid before comparison.  Both
``model.fes_2d_kbt`` and the reference ``fes_2d`` are assumed to already be
mintozero'd (min=0) on their own native grids, per this codebase's standard
FES convention (``mintozero=True`` default) — no additional re-zeroing is
applied here (see ``fes_rmse_kbt`` docstring for why re-zeroing after
interpolation would bias a direct grid-to-grid comparison).

Metric summary
--------------
+---------------------------+------------------------------+----------------------------+
| Function                  | Measures                     | Source                     |
+===========================+==============================+============================+
| fes_rmse_kbt              | RMSE of FES on support region | TPS-OPES Suite § 2.4      |
+---------------------------+------------------------------+----------------------------+
| barrier_error             | Transition barrier height err | TPS-OPES Suite § 2.4      |
+---------------------------+------------------------------+----------------------------+
| population_js_from_fes    | JS divergence of basin pops   | TPS-OPES Suite § 2.4      |
+---------------------------+------------------------------+----------------------------+

References
----------
TPS-OPES Evaluation Suite plan, Section 2.4 (landscape metrics).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import map_coordinates
from scipy.stats import entropy

from tps_cofolding.evaluation.gb99dms_fes import load_reference_fes_npz
from tps_cofolding.evaluation.tps.opes_fes_estimate import OpesKernelFesResult

__all__ = [
    "barrier_error",
    "count_basins_discovered",
    "estimate_metad_fes_from_hills",
    "estimate_umbrella_fes_from_samples",
    "fes_rmse_kbt",
    "first_passage_kmc_times",
    "population_js_from_fes",
]

_EPS = 1e-12


def _interp_ref_onto_model(
    ref_x: np.ndarray,
    ref_y: np.ndarray,
    ref_fes: np.ndarray,
    model_x: np.ndarray,
    model_y: np.ndarray,
) -> np.ndarray:
    """Interpolate reference FES onto the model ``(x_centres, y_centres)`` grid."""
    interp = RegularGridInterpolator(
        (np.asarray(ref_y, dtype=np.float64), np.asarray(ref_x, dtype=np.float64)),
        np.asarray(ref_fes, dtype=np.float64),
        bounds_error=False,
        fill_value=np.nan,
    )
    yy, xx = np.meshgrid(model_y, model_x, indexing="ij")
    pts = np.stack([yy.ravel(), xx.ravel()], axis=-1)
    return interp(pts).reshape(len(model_y), len(model_x))


def _load_ref_fes_on_model_grid(
    model: OpesKernelFesResult,
    ref_npz: Path | str,
) -> tuple[np.ndarray, np.ndarray]:
    """Load reference FES and interpolate onto ``model`` grid.

    Neither grid is re-zeroed here: both are assumed already mintozero'd on
    their own native grids upstream.  Re-zeroing *after* interpolation would
    make the shift depend on which subset of points happens to survive the
    interpolation/footprint overlap, biasing any direct absolute comparison
    between the two grids (see ``fes_rmse_kbt``).
    """
    ref = load_reference_fes_npz(ref_npz)
    ref_x = np.asarray(ref["x_centres"], dtype=np.float64)
    ref_y = np.asarray(ref["y_centres"], dtype=np.float64)
    # Reference ``fes_2d`` is stored in energy units (kJ/mol = F, not F/kBT),
    # whereas ``model.fes_2d_kbt`` is already in kBT units.  Convert the
    # reference to kBT before interpolation so the two grids are commensurate.
    ref_kbt = float(ref["kbt"])
    if ref_kbt <= 0.0:
        raise ValueError(f"reference kbt must be positive, got {ref_kbt}")
    ref_fes = np.asarray(ref["fes_2d"], dtype=np.float64) / ref_kbt
    model_fes = np.asarray(model.fes_2d_kbt, dtype=np.float64)
    ref_on_model = _interp_ref_onto_model(
        ref_x,
        ref_y,
        ref_fes,
        np.asarray(model.x_centres, dtype=np.float64),
        np.asarray(model.y_centres, dtype=np.float64),
    )
    return model_fes, ref_on_model


def _normalize_distribution(p: np.ndarray) -> np.ndarray:
    # Epsilon floor: numerical safety against log(0) in the KL/entropy terms
    # below when a basin population is exactly zero; harmless otherwise.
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


def _nearest_index(centres: np.ndarray, value: float) -> int:
    return int(np.argmin(np.abs(np.asarray(centres, dtype=np.float64) - value)))


def _local_min_and_index(
    fes: np.ndarray,
    iy: int,
    ix: int,
) -> tuple[float, int, int]:
    """Minimum F in a 3x3 neighbourhood clipped to grid bounds."""
    ny, nx = fes.shape
    y_lo = max(iy - 1, 0)
    y_hi = min(iy + 2, ny)
    x_lo = max(ix - 1, 0)
    x_hi = min(ix + 2, nx)
    window = fes[y_lo:y_hi, x_lo:x_hi]
    flat_idx = int(np.nanargmin(window))
    wy, wx = np.unravel_index(flat_idx, window.shape)
    return float(window[wy, wx]), y_lo + wy, x_lo + wx


def _barrier_height_kbt(
    fes: np.ndarray,
    basin_a_xy: tuple[float, float],
    basin_b_xy: tuple[float, float],
    x_centres: np.ndarray,
    y_centres: np.ndarray,
) -> float:
    """Approximate transition barrier via max F along a straight line in CV space.

    Not a true minimum-energy path — a straight-line saddle approximation only.
    """
    ax, ay = basin_a_xy
    bx, by = basin_b_xy
    ix_a = _nearest_index(x_centres, ax)
    iy_a = _nearest_index(y_centres, ay)
    ix_b = _nearest_index(x_centres, bx)
    iy_b = _nearest_index(y_centres, by)

    f_a, iy_a_min, ix_a_min = _local_min_and_index(fes, iy_a, ix_a)
    f_b, iy_b_min, ix_b_min = _local_min_and_index(fes, iy_b, ix_b)

    n_line = max(abs(iy_b_min - iy_a_min), abs(ix_b_min - ix_a_min), 1) * 20 + 1
    t = np.linspace(0.0, 1.0, n_line)
    iy_path = iy_a_min + t * (iy_b_min - iy_a_min)
    ix_path = ix_a_min + t * (ix_b_min - ix_a_min)
    coords = np.array([iy_path, ix_path])
    # Out-of-domain / NaN handling: use ``mode="constant", cval=nan`` so path
    # samples that leave the grid become NaN instead of being edge-clamped to a
    # (possibly spuriously high) boundary value.  ``map_coordinates`` also
    # propagates interior NaNs through zero-weight neighbours (nan * 0 = nan),
    # so we interpolate a validity weight in parallel and drop any path sample
    # whose interpolation stencil did not have full finite support.
    finite = np.isfinite(fes)
    fes_filled = np.where(finite, fes, 0.0)
    f_along = map_coordinates(fes_filled, coords, order=1, mode="constant", cval=np.nan)
    w_along = map_coordinates(
        finite.astype(np.float64), coords, order=1, mode="constant", cval=0.0
    )
    f_along = np.where(w_along > 1.0 - 1e-9, f_along, np.nan)
    if not np.any(np.isfinite(f_along)):
        return float("nan")
    f_barrier = float(np.nanmax(f_along))
    return f_barrier - min(f_a, f_b)


def fes_rmse_kbt(
    model: OpesKernelFesResult,
    ref_npz: Path | str,
    energy_cutoff_kbt: float = 8.0,
) -> float:
    """RMSE between model and reference FES on the reference support region.

    Reference FES is interpolated onto the model ``(x_centres, y_centres)``
    grid.  Comparison is restricted to grid points where interpolated
    reference ``F <= energy_cutoff_kbt`` and both values are finite.

    Assumes both ``model.fes_2d_kbt`` and the reference ``fes_2d`` are already
    mintozero'd (min=0) on their own native grids, per this codebase's standard
    FES convention (``mintozero=True`` default).  No additional re-zeroing is
    applied to either grid: re-zeroing *after* interpolating the reference
    onto the model grid would compute "min" over only the subset of points
    that overlap the model footprint, which is generally a different
    constant than the reference's true native-grid min — introducing a
    footprint-dependent additive bias into a metric that directly compares
    absolute F values across the two grids.

    Parameters
    ----------
    model:
        OPES kernel FES result on a regular CV grid.
    ref_npz:
        Path to reference FES NPZ (``load_reference_fes_npz`` format).
    energy_cutoff_kbt:
        Maximum reference free energy (kBT) defining the support region.

    Returns
    -------
    float
        RMSE in kBT units, or ``nan`` if the support region is empty.
    """
    model_fes, ref_fes = _load_ref_fes_on_model_grid(model, ref_npz)
    support = (
        np.isfinite(ref_fes)
        & np.isfinite(model_fes)
        & (ref_fes <= energy_cutoff_kbt)
    )
    n_support = int(np.sum(support))
    if n_support == 0:
        return float("nan")
    diff = model_fes[support] - ref_fes[support]
    return float(np.sqrt(np.mean(diff**2)))


def barrier_error(
    model: OpesKernelFesResult,
    ref_npz: Path | str,
    basin_a_xy: tuple[float, float],
    basin_b_xy: tuple[float, float],
) -> dict[str, float]:
    """Compare approximate transition barrier heights between model and reference.

    Approximates the transition barrier via the maximum free energy along the
    straight-line path between basin minima in CV space; not a true
    minimum-energy path.

    Parameters
    ----------
    model:
        OPES kernel FES result.
    ref_npz:
        Path to reference FES NPZ.
    basin_a_xy:
        Approximate ``(x, y)`` coordinates near basin A minimum.
    basin_b_xy:
        Approximate ``(x, y)`` coordinates near basin B minimum.

    Returns
    -------
    dict
        ``{"model_barrier_kbt", "ref_barrier_kbt", "error_kbt"}``.
    """
    model_fes, ref_fes = _load_ref_fes_on_model_grid(model, ref_npz)
    x_centres = np.asarray(model.x_centres, dtype=np.float64)
    y_centres = np.asarray(model.y_centres, dtype=np.float64)
    model_barrier = _barrier_height_kbt(model_fes, basin_a_xy, basin_b_xy, x_centres, y_centres)
    ref_barrier = _barrier_height_kbt(ref_fes, basin_a_xy, basin_b_xy, x_centres, y_centres)
    return {
        "model_barrier_kbt": model_barrier,
        "ref_barrier_kbt": ref_barrier,
        "error_kbt": abs(model_barrier - ref_barrier),
    }


def _normalize_basin_ranges(
    basin_defs: dict[str, dict[str, tuple[float, float] | list[float]]],
) -> dict[str, dict[str, tuple[float, float]]]:
    """Coerce basin YAML ``[lo, hi]`` lists to ``(lo, hi)`` tuples."""
    out: dict[str, dict[str, tuple[float, float]]] = {}
    for basin_name, cv_ranges in basin_defs.items():
        parsed: dict[str, tuple[float, float]] = {}
        for cv_name, bounds in cv_ranges.items():
            lo, hi = float(bounds[0]), float(bounds[1])
            parsed[str(cv_name)] = (lo, hi)
        out[str(basin_name)] = parsed
    return out


def _cv_values_in_basin(
    cv_values: dict[str, float],
    cv_ranges: dict[str, tuple[float, float]],
) -> bool:
    for cv_name, (lo, hi) in cv_ranges.items():
        if cv_name not in cv_values:
            raise ValueError(
                f"basin references unknown CV {cv_name!r}; "
                f"available: {sorted(cv_values)}"
            )
        val = float(cv_values[cv_name])
        if not (lo <= val <= hi):
            return False
    return True


def count_basins_discovered(
    terminals: dict[str, np.ndarray],
    basin_defs: dict[str, dict[str, tuple[float, float] | list[float]]],
) -> int:
    """Count distinct basins visited by at least one accepted terminal frame.

    Parameters
    ----------
    terminals:
        Mapping ``cv_name -> (n,)`` arrays of CV values for accepted terminals.
    basin_defs:
        Mapping ``basin_name -> {cv_name: (lo, hi)}`` box constraints (ANDed).

    Returns
    -------
    int
        Number of basins with at least one matching terminal.
    """
    if not basin_defs:
        return 0
    basins = _normalize_basin_ranges(basin_defs)
    n = None
    for arr in terminals.values():
        n = len(np.asarray(arr).ravel())
        break
    if n is None or n == 0:
        return 0

    discovered = 0
    for cv_ranges in basins.values():
        hit = False
        for i in range(n):
            cv_row = {
                name: float(np.asarray(vals, dtype=np.float64).ravel()[i])
                for name, vals in terminals.items()
            }
            if _cv_values_in_basin(cv_row, cv_ranges):
                hit = True
                break
        if hit:
            discovered += 1
    return discovered


def first_passage_kmc_times(
    terminal_stream: list[tuple[int, dict[str, float], bool]],
    basin_defs: dict[str, dict[str, tuple[float, float] | list[float]]],
) -> dict[str, int | None]:
    """First accepted-terminal kMC step when each basin is first entered.

    Parameters
    ----------
    terminal_stream:
        Sequence of ``(mc_step, cv_values, accepted)`` proposal records.
        Only entries with ``accepted=True`` contribute to first-passage times.
    basin_defs:
        Mapping ``basin_name -> {cv_name: (lo, hi)}`` box constraints (ANDed).

    Returns
    -------
    dict
        ``basin_name -> mc_step`` for discovered basins, else ``None``.
    """
    basins = _normalize_basin_ranges(basin_defs)
    first: dict[str, int | None] = {name: None for name in basins}
    for mc_step, cv_values, accepted in terminal_stream:
        if not accepted:
            continue
        for basin_name, cv_ranges in basins.items():
            if first[basin_name] is not None:
                continue
            if _cv_values_in_basin(cv_values, cv_ranges):
                first[basin_name] = int(mc_step)
    return first


def _basin_bounds(
    basin: dict,
    cv_x: str,
    cv_y: str,
) -> tuple[tuple[float, float], tuple[float, float]]:
    x_bounds = basin.get(cv_x, [-np.inf, np.inf])
    y_bounds = basin.get(cv_y, [-np.inf, np.inf])
    return (float(x_bounds[0]), float(x_bounds[1])), (
        float(y_bounds[0]),
        float(y_bounds[1]),
    )


def _basin_populations_from_fes(
    fes: np.ndarray,
    x_centres: np.ndarray,
    y_centres: np.ndarray,
    basins: dict[str, dict],
    cv_x: str,
    cv_y: str,
) -> np.ndarray:
    """Convert F/kBT grid to normalized Boltzmann weights and sum per basin."""
    p = np.exp(-np.asarray(fes, dtype=np.float64))
    p[~np.isfinite(p)] = 0.0
    p_sum = float(np.sum(p))
    if p_sum <= 0.0:
        return np.full(len(basins), np.nan, dtype=np.float64)
    p = p / p_sum

    xx, yy = np.meshgrid(x_centres, y_centres, indexing="xy")
    # meshgrid xy gives shape (len(y), len(x)) matching fes row=y, col=x
    basin_names = sorted(basins.keys())
    pops = np.empty(len(basin_names), dtype=np.float64)
    for i, name in enumerate(basin_names):
        (x_lo, x_hi), (y_lo, y_hi) = _basin_bounds(basins[name], cv_x, cv_y)
        in_box = (xx >= x_lo) & (xx <= x_hi) & (yy >= y_lo) & (yy <= y_hi)
        pops[i] = float(np.sum(p[in_box]))
    return pops


def population_js_from_fes(
    model: OpesKernelFesResult,
    ref_npz: Path | str,
    basins: dict[str, dict],
) -> float:
    """Jensen-Shannon divergence of basin populations derived from FES grids.

    Reference FES is interpolated onto the model grid.  Grid cells are assigned
    Boltzmann weight ``p \\propto \\exp(-F)`` (F in kBT) and summed over each
    basin box.

    Parameters
    ----------
    model:
        OPES kernel FES result.
    ref_npz:
        Path to reference FES NPZ.
    basins:
        Mapping ``basin_name -> {cv_name: [lo, hi], ...}``.

    Returns
    -------
    float
        JS divergence (nats) between model and reference basin populations.
    """
    model_fes, ref_fes = _load_ref_fes_on_model_grid(model, ref_npz)
    x_centres = np.asarray(model.x_centres, dtype=np.float64)
    y_centres = np.asarray(model.y_centres, dtype=np.float64)
    model_pops = _basin_populations_from_fes(
        model_fes, x_centres, y_centres, basins, model.cv_x, model.cv_y
    )
    ref_pops = _basin_populations_from_fes(
        ref_fes, x_centres, y_centres, basins, model.cv_x, model.cv_y
    )
    return _jensen_shannon(model_pops, ref_pops)


def estimate_metad_fes_from_hills(
    hills_path: Path | str,
    target_name: str,
    cv_x: str,
    cv_y: str,
    *,
    kbt: float,
    biasfactor: float | None = None,
    n_grid_points: int = 80,
    mintozero: bool = True,
) -> OpesKernelFesResult:
    """Build a 2-D FES from a PLUMED METAD HILLS file (WT-MetaD rescaling)."""
    from tps_cofolding.physics.bias.plumed_hills import metad_bias_on_grid, read_plumed_hills

    hills = read_plumed_hills(hills_path)
    bf = biasfactor if biasfactor is not None else hills.biasfactor
    cvs = hills.centers
    lo = np.min(cvs, axis=0)
    hi = np.max(cvs, axis=0)
    pad = 0.1 * (hi - lo + 1e-6)
    x_centres = np.linspace(lo[0] - pad[0], hi[0] + pad[0], n_grid_points)
    y_centres = np.linspace(lo[1] - pad[1], hi[1] + pad[1], n_grid_points) if hills.ndim >= 2 else np.array([0.0])
    if hills.ndim == 1:
        grid = x_centres.reshape(-1, 1)
        v_final = metad_bias_on_grid(hills, grid, t_max=float(np.max(hills.times)))
        fes_1d_kbt = v_final / float(kbt)
        if mintozero:
            fes_1d_kbt = fes_1d_kbt - np.min(fes_1d_kbt)
        return OpesKernelFesResult(
            target_name=target_name,
            cv_x=cv_x,
            cv_y=cv_y,
            x_centres=x_centres,
            y_centres=y_centres,
            fes_2d_kbt=fes_1d_kbt.reshape(-1, 1),
            fes_x_kbt=fes_1d_kbt,
            fes_y_kbt=np.zeros_like(y_centres),
            kbt=float(kbt),
            n_kernels=hills.n_hills,
            method="metad_hills",
            biasfactor=bf,
        )

    gx, gy = np.meshgrid(x_centres, y_centres, indexing="ij")
    grid = np.column_stack([gx.ravel(), gy.ravel()])
    v_final = metad_bias_on_grid(hills, grid, t_max=float(np.max(hills.times)))
    if bf is not None and math.isfinite(bf) and bf > 1.0:
        fes_energy = -(bf / (bf - 1.0)) * v_final
    else:
        fes_energy = -v_final
    fes_2d_kbt = (fes_energy / float(kbt)).reshape(len(x_centres), len(y_centres))
    if mintozero:
        fes_2d_kbt = fes_2d_kbt - np.min(fes_2d_kbt)
    fes_x_kbt = -np.log(np.sum(np.exp(-fes_2d_kbt), axis=1))
    fes_y_kbt = -np.log(np.sum(np.exp(-fes_2d_kbt), axis=0))
    if mintozero:
        fes_x_kbt -= np.min(fes_x_kbt)
        fes_y_kbt -= np.min(fes_y_kbt)
    return OpesKernelFesResult(
        target_name=target_name,
        cv_x=cv_x,
        cv_y=cv_y,
        x_centres=x_centres,
        y_centres=y_centres,
        fes_2d_kbt=fes_2d_kbt,
        fes_x_kbt=fes_x_kbt,
        fes_y_kbt=fes_y_kbt,
        kbt=float(kbt),
        n_kernels=hills.n_hills,
        method="metad_hills",
        biasfactor=bf,
    )


def estimate_umbrella_fes_from_samples(
    sample_cvs: np.ndarray,
    weights: np.ndarray,
    target_name: str,
    cv_x: str,
    cv_y: str,
    *,
    kbt: float,
    sigma: float | np.ndarray = 0.1,
    n_grid_points: int = 80,
    mintozero: bool = True,
) -> OpesKernelFesResult:
    """Single-window umbrella FES via bias-corrected histogram reweighting."""
    from tps_cofolding.physics.bias.opes_postprocess.fes_reweight import fes_reweight_grid_cpu

    cvs = np.asarray(sample_cvs, dtype=np.float64)
    if cvs.ndim == 1:
        cvs = cvs.reshape(-1, 1)
    w = np.asarray(weights, dtype=np.float64).ravel()
    bias_kbt = np.log(np.maximum(w, 1e-300))

    lo = np.min(cvs, axis=0)
    hi = np.max(cvs, axis=0)
    pad = 0.1 * (hi - lo + 1e-6)
    x_centres = np.linspace(lo[0] - pad[0], hi[0] + pad[0], n_grid_points)
    if cvs.shape[1] >= 2:
        y_centres = np.linspace(lo[1] - pad[1], hi[1] + pad[1], n_grid_points)
        gx, gy = np.meshgrid(x_centres, y_centres, indexing="ij")
        grid = np.column_stack([gx.ravel(), gy.ravel()])
        sig = np.asarray(sigma, dtype=np.float64)
        if sig.size == 1:
            sig = np.full(2, float(sig))
        fes_flat = fes_reweight_grid_cpu(grid, cvs[:, :2], bias_kbt, sig, kbt, mintozero=mintozero)
        fes_2d_kbt = (fes_flat / float(kbt)).reshape(len(x_centres), len(y_centres))
    else:
        y_centres = np.array([0.0])
        grid = x_centres.reshape(-1, 1)
        sig = np.asarray(sigma, dtype=np.float64).reshape(-1)[0]
        fes_1d = fes_reweight_grid_cpu(grid, cvs[:, :1], bias_kbt, np.array([sig]), kbt, mintozero=mintozero)
        fes_2d_kbt = (fes_1d / float(kbt)).reshape(-1, 1)

    if mintozero:
        fes_2d_kbt = fes_2d_kbt - np.min(fes_2d_kbt)
    fes_x_kbt = fes_2d_kbt[:, 0] if fes_2d_kbt.shape[1] == 1 else -np.log(np.sum(np.exp(-fes_2d_kbt), axis=1))
    fes_y_kbt = (
        np.zeros(1)
        if fes_2d_kbt.shape[1] == 1
        else -np.log(np.sum(np.exp(-fes_2d_kbt), axis=0))
    )
    return OpesKernelFesResult(
        target_name=target_name,
        cv_x=cv_x,
        cv_y=cv_y,
        x_centres=x_centres,
        y_centres=y_centres,
        fes_2d_kbt=fes_2d_kbt,
        fes_x_kbt=fes_x_kbt,
        fes_y_kbt=fes_y_kbt,
        kbt=float(kbt),
        n_kernels=int(cvs.shape[0]),
        method="umbrella_reweight",
    )
