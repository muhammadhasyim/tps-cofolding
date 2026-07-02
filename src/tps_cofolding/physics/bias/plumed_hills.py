"""Parse PLUMED METAD HILLS files and evaluate deposited bias on grids."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

__all__ = [
    "MetadHills",
    "metad_bias_at_points",
    "metad_bias_on_grid",
    "read_plumed_hills",
    "tiwary_parrinello_c_t",
]


@dataclass(frozen=True)
class MetadHills:
    """Deposited metadynamics Gaussians from a PLUMED HILLS file."""

    times: np.ndarray
    centers: np.ndarray
    sigmas: np.ndarray
    heights: np.ndarray
    biasfactor: float | None
    field_names: tuple[str, ...]

    @property
    def ndim(self) -> int:
        return int(self.centers.shape[1])

    @property
    def n_hills(self) -> int:
        return int(self.times.shape[0])


def read_plumed_hills(path: Path | str) -> MetadHills:
    """Read a PLUMED HILLS trajectory (``#! FIELDS ...`` header)."""
    path = Path(path)
    with path.open(encoding="utf-8") as fh:
        header = fh.readline().split()
        if len(header) < 3 or header[1] != "FIELDS":
            raise ValueError(f"No FIELDS header in {path}")
        names = tuple(header[2:])
        meta_lines: list[str] = []
        line = fh.readline()
        while line.startswith("#!"):
            meta_lines.append(line)
            line = fh.readline()
        rows: list[list[float]] = []
        if line.strip():
            rows.append([float(x) for x in line.split()])
        for line in fh:
            if line.strip() and not line.startswith("#"):
                rows.append([float(x) for x in line.split()])

    if not rows:
        raise ValueError(f"No HILLS data rows in {path}")

    data = np.asarray(rows, dtype=np.float64)
    name_to_col = {n: i for i, n in enumerate(names)}
    if "time" not in name_to_col:
        raise ValueError(f"HILLS file missing 'time' field: {names}")

    times = data[:, name_to_col["time"]]
    height_col = name_to_col.get("height")
    if height_col is None:
        raise ValueError(f"HILLS file missing 'height' field: {names}")

    bf_col = name_to_col.get("biasfactor")
    biasfactor = float(data[0, bf_col]) if bf_col is not None else None

    reserved = {"time", "height", "biasfactor"}
    cv_cols = [
        i for i, n in enumerate(names) if n not in reserved and not n.startswith("sigma")
    ]
    sigma_cols = [i for i, n in enumerate(names) if n.startswith("sigma")]
    if not sigma_cols:
        # Fallback: columns after CVs and before height
        n_cv = len([n for n in names if n not in reserved and not n.startswith("sigma")])
        sigma_start = 1 + n_cv
        sigma_cols = list(range(sigma_start, sigma_start + n_cv))

    centers = data[:, cv_cols]
    sigmas = data[:, sigma_cols]
    if centers.ndim == 1:
        centers = centers.reshape(-1, 1)
    if sigmas.ndim == 1:
        sigmas = sigmas.reshape(-1, 1)

    return MetadHills(
        times=times,
        centers=centers,
        sigmas=sigmas,
        heights=data[:, height_col],
        biasfactor=biasfactor,
        field_names=names,
    )


def _gaussian_sum(
    hills: MetadHills,
    points: np.ndarray,
    *,
    t_max: float | None = None,
) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim == 1:
        pts = pts.reshape(1, -1)
    n_pts = pts.shape[0]
    bias = np.zeros(n_pts, dtype=np.float64)
    for idx in range(hills.n_hills):
        t_hill = float(hills.times[idx])
        if t_max is not None and t_hill > t_max + 1e-12:
            continue
        center = hills.centers[idx]
        sigma = hills.sigmas[idx]
        height = float(hills.heights[idx])
        delta = (pts - center) / np.maximum(sigma, 1e-12)
        bias += height * np.exp(-0.5 * np.sum(delta * delta, axis=1))
    return bias


def metad_bias_at_points(
    hills: MetadHills,
    points: np.ndarray,
    *,
    t_max: float | None = None,
) -> np.ndarray:
    """Total metad bias V(s) in energy units at ``points`` up to ``t_max``."""
    return _gaussian_sum(hills, points, t_max=t_max)


def metad_bias_on_grid(
    hills: MetadHills,
    grid: np.ndarray,
    *,
    t_max: float | None = None,
) -> np.ndarray:
    """Evaluate metad bias on a flat ``(P, ndim)`` CV grid."""
    return metad_bias_at_points(hills, grid, t_max=t_max)


def tiwary_parrinello_c_t(
    hills: MetadHills,
    grid: np.ndarray,
    kbt: float,
    biasfactor: float,
    t: float,
) -> float:
    """Tiwary-Parrinello offset ``c(t)`` in energy units for well-tempered metad."""
    if biasfactor <= 1.0 or not np.isfinite(biasfactor):
        raise ValueError(f"biasfactor must be finite and > 1 for T-P reweighting; got {biasfactor}")
    gamma = float(biasfactor)
    grid = np.asarray(grid, dtype=np.float64)
    if grid.ndim == 1:
        grid = grid.reshape(-1, 1)
    t_final = float(np.max(hills.times))
    v_grid_t = metad_bias_on_grid(hills, grid, t_max=t)
    v_grid_final = metad_bias_on_grid(hills, grid, t_max=t_final)
    f_hat = -(gamma / (gamma - 1.0)) * v_grid_final
    beta = 1.0 / float(kbt)
    numer = np.sum(np.exp(beta * v_grid_t))
    denom = np.sum(np.exp(beta * (v_grid_t - f_hat)))
    if denom <= 0.0 or numer <= 0.0:
        return 0.0
    return float(kbt * np.log(numer / denom))
