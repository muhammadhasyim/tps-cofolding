"""OPES kernel STATE FES estimation for TPS+OPES eval (PLUMED FES_from_State parity)."""

from __future__ import annotations

import dataclasses
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import matplotlib.pyplot as plt
import numpy as np
import torch

from tps_cofolding.physics.bias.opes_gpu import TorchOPESBias
from tps_cofolding.physics.bias.opes_postprocess.fes_state import fes_state_grid_2d
from tps_cofolding.physics.bias.opes_postprocess.fes_reweight import fes_reweight_grid_kbt
from tps_cofolding.physics.bias.opes_postprocess.state_io import dump_plumed_state
from tps_cofolding.workflows.viz.opes_fes import cv_axes_from_bias_state

logger = logging.getLogger(__name__)

CvName = str

__all__ = [
    "OpesKernelFesResult",
    "estimate_opes_kernel_fes",
    "estimate_opes_reweight_fes",
    "estimate_oneopes_replica0_reweight_fes",
    "load_opes_kernel_fes_npz",
    "make_live_opes_fes_plot_callback",
    "plot_opes_kernel_fes_compare",
    "plot_opes_kernel_fes_with_native",
    "plot_opes_reference_fes_hybrid",
    "plot_opes_tps_fes_rich",
    "postprocess_opes_kernel_fes_from_dir",
    "postprocess_opes_reweight_fes_from_dir",
    "resolve_cv_axes",
    "resolve_cv_axes_from_state",
    "save_opes_kernel_fes_npz",
    "target_fes_result_from_opes_kernel",
    "write_opes_fes_plot_artifacts",
]


@dataclasses.dataclass(frozen=True)
class OpesKernelFesResult:
    """2-D OPES kernel FES on a regular CV grid."""

    target_name: str
    cv_x: CvName
    cv_y: CvName
    x_centres: np.ndarray
    y_centres: np.ndarray
    fes_2d_kbt: np.ndarray
    fes_x_kbt: np.ndarray
    fes_y_kbt: np.ndarray
    kbt: float
    n_kernels: int
    method: Literal["opes_state", "opes_reweight"] = "opes_state"
    zed: float | None = None
    biasfactor: float | None = None


def _expand_axis_bounds(
    lo: float,
    hi: float,
    values: np.ndarray | None,
    *,
    padding_frac: float,
) -> tuple[float, float]:
    """Expand ``[lo, hi]`` to cover ``values`` with fractional padding if needed."""
    if values is None or len(values) == 0:
        return lo, hi
    vals = np.asarray(values, dtype=np.float64).ravel()
    new_lo = min(lo, float(np.min(vals)))
    new_hi = max(hi, float(np.max(vals)))
    if new_lo < lo or new_hi > hi:
        span = max(new_hi - new_lo, 1e-3)
        new_lo -= padding_frac * span
        new_hi += padding_frac * span
        return new_lo, new_hi
    return lo, hi


def _cv_ranges_overlap(
    lo_a: float,
    hi_a: float,
    lo_b: float,
    hi_b: float,
) -> bool:
    """Return True when two 1-D intervals share at least one point."""
    return hi_a >= lo_b and hi_b >= lo_a


def resolve_cv_axes(
    opes_bias: TorchOPESBias,
    cv_names: tuple[str, str],
    *,
    n_points: int = 80,
    padding_frac: float = 0.15,
    sample_cvs: np.ndarray | None = None,
    native_cv: tuple[float, float] | None = None,
    axis_x_bounds: tuple[float, float] | None = None,
    axis_y_bounds: tuple[float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build OPES FES grid axes from kernel centers (PLUMED ``FES_from_State`` default).

    Axes span deposited kernel min/max (+ padding).  Optionally unioned with
    TPS sample CVs and the native holo marker.  Does **not** use MD reference
    FES axes — reference grids may use a different CV definition or unit scale.

    When ``axis_x_bounds`` / ``axis_y_bounds`` are set, return a fixed linspace on
    those intervals (paper-style 0–20 Å overlays).
    """
    if axis_x_bounds is not None and axis_y_bounds is not None:
        lo_x, hi_x = (float(axis_x_bounds[0]), float(axis_x_bounds[1]))
        lo_y, hi_y = (float(axis_y_bounds[0]), float(axis_y_bounds[1]))
        if hi_x <= lo_x or hi_y <= lo_y:
            raise ValueError(
                f"invalid fixed axis bounds: x={axis_x_bounds!r} y={axis_y_bounds!r}",
            )
        return np.linspace(lo_x, hi_x, n_points), np.linspace(lo_y, hi_y, n_points)

    axis_x, axis_y, _ = cv_axes_from_bias_state(
        opes_bias.state_dict(),
        cv_names=cv_names,
        padding_frac=padding_frac,
        n_points=n_points,
    )
    lo_x, hi_x = float(axis_x[0]), float(axis_x[-1])
    lo_y, hi_y = float(axis_y[0]), float(axis_y[-1])

    if sample_cvs is not None and sample_cvs.size > 0:
        sc = np.asarray(sample_cvs, dtype=np.float64)
        if sc.ndim == 1:
            sc = sc.reshape(-1, 1)
        lo_x, hi_x = _expand_axis_bounds(lo_x, hi_x, sc[:, 0], padding_frac=padding_frac)
        if sc.shape[1] > 1:
            lo_y, hi_y = _expand_axis_bounds(lo_y, hi_y, sc[:, 1], padding_frac=padding_frac)

    if native_cv is not None:
        lo_x, hi_x = _expand_axis_bounds(
            lo_x, hi_x, np.array([native_cv[0]], dtype=np.float64), padding_frac=padding_frac,
        )
        if len(native_cv) > 1:
            lo_y, hi_y = _expand_axis_bounds(
                lo_y, hi_y, np.array([native_cv[1]], dtype=np.float64), padding_frac=padding_frac,
            )

    return np.linspace(lo_x, hi_x, n_points), np.linspace(lo_y, hi_y, n_points)


def resolve_cv_axes_from_state(
    state: dict[str, Any],
    cv_names: tuple[str, str],
    *,
    n_points: int = 80,
    padding_frac: float = 0.15,
    sample_cvs: np.ndarray | None = None,
    native_cv: tuple[float, float] | None = None,
    axis_x_bounds: tuple[float, float] | None = None,
    axis_y_bounds: tuple[float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build OPES FES grid axes from a PLUMED/torch state dict."""
    if axis_x_bounds is not None and axis_y_bounds is not None:
        lo_x, hi_x = (float(axis_x_bounds[0]), float(axis_x_bounds[1]))
        lo_y, hi_y = (float(axis_y_bounds[0]), float(axis_y_bounds[1]))
        if hi_x <= lo_x or hi_y <= lo_y:
            raise ValueError(
                f"invalid fixed axis bounds: x={axis_x_bounds!r} y={axis_y_bounds!r}",
            )
        return np.linspace(lo_x, hi_x, n_points), np.linspace(lo_y, hi_y, n_points)

    axis_x, axis_y, _ = cv_axes_from_bias_state(
        state,
        cv_names=cv_names,
        padding_frac=padding_frac,
        n_points=n_points,
    )
    lo_x, hi_x = float(axis_x[0]), float(axis_x[-1])
    lo_y, hi_y = float(axis_y[0]), float(axis_y[-1])

    if sample_cvs is not None and sample_cvs.size > 0:
        sc = np.asarray(sample_cvs, dtype=np.float64)
        if sc.ndim == 1:
            sc = sc.reshape(-1, 1)
        lo_x, hi_x = _expand_axis_bounds(lo_x, hi_x, sc[:, 0], padding_frac=padding_frac)
        if sc.shape[1] > 1:
            lo_y, hi_y = _expand_axis_bounds(lo_y, hi_y, sc[:, 1], padding_frac=padding_frac)

    if native_cv is not None:
        lo_x, hi_x = _expand_axis_bounds(
            lo_x, hi_x, np.array([native_cv[0]], dtype=np.float64), padding_frac=padding_frac,
        )
        if len(native_cv) > 1:
            lo_y, hi_y = _expand_axis_bounds(
                lo_y, hi_y, np.array([native_cv[1]], dtype=np.float64), padding_frac=padding_frac,
            )

    return np.linspace(lo_x, hi_x, n_points), np.linspace(lo_y, hi_y, n_points)


def _reference_fes_overlap_warning(
    axis_x: np.ndarray,
    axis_y: np.ndarray,
    reference_fes: Path | str,
    *,
    cv_x: str,
    cv_y: str,
) -> str | None:
    """Return a compare-plot subtitle when MD reference axes do not overlap OPES grid."""
    ref_path = Path(reference_fes)
    if not ref_path.is_file():
        return None
    ref = np.load(ref_path)
    ref_x = np.asarray(ref["x_centres"], dtype=np.float64)
    ref_y = np.asarray(ref["y_centres"], dtype=np.float64)
    x_ok = _cv_ranges_overlap(float(axis_x[0]), float(axis_x[-1]), float(ref_x[0]), float(ref_x[-1]))
    y_ok = _cv_ranges_overlap(float(axis_y[0]), float(axis_y[-1]), float(ref_y[0]), float(ref_y[-1]))
    if x_ok and y_ok:
        return None
    parts: list[str] = []
    if not x_ok:
        parts.append(f"{cv_x} ranges disjoint")
    if not y_ok:
        parts.append(f"{cv_y} ranges disjoint")
    msg = (
        "Warning: MD reference axes do not overlap OPES grid "
        f"({'; '.join(parts)}). Compare may reflect different CV definitions."
    )
    logger.warning(msg)
    return msg


def _marginals_from_2d_kbt(
    fes_2d_kbt: np.ndarray,
    *,
    mintozero: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Boltzmann marginalization (shape ``(ny, nx)`` grid from meshgrid xy)."""
    fes_x_kbt = -np.logaddexp.reduce(-fes_2d_kbt, axis=0)
    fes_y_kbt = -np.logaddexp.reduce(-fes_2d_kbt, axis=1)
    if mintozero:
        fes_x_kbt = fes_x_kbt - np.min(fes_x_kbt)
        fes_y_kbt = fes_y_kbt - np.min(fes_y_kbt)
    return fes_x_kbt, fes_y_kbt


def estimate_opes_kernel_fes(
    opes_bias: TorchOPESBias,
    target_name: str,
    cv_x: str,
    cv_y: str,
    *,
    output_dir: Path | str | None = None,
    cv_names: tuple[str, str] | None = None,
    reference_fes: Path | str | None = None,
    n_grid_points: int = 80,
    min_kernels: int = 1,
    mintozero: bool = True,
    device: torch.device | str | None = None,
    sample_cvs: np.ndarray | None = None,
    native_cv: tuple[float, float] | None = None,
    axis_x_bounds: tuple[float, float] | None = None,
    axis_y_bounds: tuple[float, float] | None = None,
    cv_period: np.ndarray | None = None,
) -> OpesKernelFesResult:
    """Primary TPS+OPES FES from deposited OPES kernels (PLUMED FES_from_State)."""
    if opes_bias is None:
        raise ValueError("opes_bias is required for kernel STATE FES")
    n_kernels = int(opes_bias.n_kernels)
    if n_kernels < min_kernels:
        raise RuntimeError(
            f"OPES kernel STATE FES requires at least {min_kernels} deposited kernels; "
            f"got {n_kernels}. Increase --n-mc-steps and/or set --opes-pace 1."
        )

    names = cv_names if cv_names is not None else (cv_x, cv_y)
    axis_x, axis_y = resolve_cv_axes(
        opes_bias,
        (str(names[0]), str(names[1])),
        n_points=n_grid_points,
        sample_cvs=sample_cvs,
        native_cv=native_cv,
        axis_x_bounds=axis_x_bounds,
        axis_y_bounds=axis_y_bounds,
    )
    if reference_fes is not None:
        _reference_fes_overlap_warning(axis_x, axis_y, reference_fes, cv_x=cv_x, cv_y=cv_y)
    dev = device if device is not None else opes_bias.device
    fes_2d_kbt = fes_state_grid_2d(
        opes_bias,
        axis_x,
        axis_y,
        device=dev,
        mintozero=mintozero,
        cv_period=cv_period,
    )
    fes_x_kbt, fes_y_kbt = _marginals_from_2d_kbt(fes_2d_kbt)
    kbt = float(opes_bias.kbt)
    state = opes_bias.state_dict()
    result = OpesKernelFesResult(
        target_name=target_name,
        cv_x=str(cv_x),
        cv_y=str(cv_y),
        x_centres=axis_x,
        y_centres=axis_y,
        fes_2d_kbt=fes_2d_kbt,
        fes_x_kbt=fes_x_kbt,
        fes_y_kbt=fes_y_kbt,
        kbt=kbt,
        n_kernels=n_kernels,
        method="opes_state",
        zed=float(state.get("zed", 0.0)),
        biasfactor=float(state.get("biasfactor", 0.0))
        if state.get("biasfactor") != "inf"
        else None,
    )

    if output_dir is not None:
        _save_opes_kernel_artifacts(
            result,
            opes_bias,
            Path(output_dir),
            cv_names=list(names),
        )
    return result


def estimate_opes_reweight_fes(
    colvar_path: Path | str,
    cv_names: tuple[str, str],
    target_name: str,
    cv_x: str,
    cv_y: str,
    *,
    axis_x: np.ndarray,
    axis_y: np.ndarray,
    sigma: np.ndarray | float,
    kbt: float,
    output_dir: Path | str | None = None,
    mintozero: bool = True,
    device: torch.device | str = "cpu",
    period: np.ndarray | None = None,
    bias_in_energy_units: bool = False,
) -> OpesKernelFesResult:
    """Optional diagnostic FES from COLVAR reweighting (PLUMED FES_from_Reweighting)."""
    from tps_cofolding.physics.bias.opes_postprocess.colvar import read_plumed_colvar
    from tps_cofolding.physics.bias.opes_postprocess.fes_state import meshgrid_2d

    colvar = read_plumed_colvar(
        Path(colvar_path),
        cv_names=list(cv_names),
        kbt=kbt,
        bias_in_energy_units=bias_in_energy_units,
    )
    sample_cv = torch.as_tensor(colvar["cv"], device=device, dtype=torch.float64)
    bias_kbt = torch.as_tensor(colvar["bias_kbt"], device=device, dtype=torch.float64)
    flat, shape = meshgrid_2d(axis_x, axis_y)
    grid_t = torch.as_tensor(flat, device=device, dtype=torch.float64)
    sig_t = torch.as_tensor(sigma, device=device, dtype=torch.float64)
    period_t = (
        torch.as_tensor(period, device=device, dtype=torch.float64)
        if period is not None
        else None
    )
    fes_flat = fes_reweight_grid_kbt(
        grid_t,
        sample_cv,
        bias_kbt,
        sig_t,
        mintozero=mintozero,
        period=period_t,
    )
    fes_2d_kbt = fes_flat.detach().cpu().numpy().reshape(shape)
    fes_x_kbt, fes_y_kbt = _marginals_from_2d_kbt(fes_2d_kbt)
    result = OpesKernelFesResult(
        target_name=target_name,
        cv_x=str(cv_x),
        cv_y=str(cv_y),
        x_centres=axis_x,
        y_centres=axis_y,
        fes_2d_kbt=fes_2d_kbt,
        fes_x_kbt=fes_x_kbt,
        fes_y_kbt=fes_y_kbt,
        kbt=float(kbt),
        n_kernels=int(sample_cv.shape[0]),
        method="opes_reweight",
    )
    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        stem = f"opes_fes_reweight_{cv_x}_{cv_y}"
        np.savez_compressed(
            out / f"{stem}.npz",
            x_centres=result.x_centres,
            y_centres=result.y_centres,
            fes_2d_kbt=result.fes_2d_kbt,
            fes_x_kbt=result.fes_x_kbt,
            fes_y_kbt=result.fes_y_kbt,
            kbt=result.kbt,
            method=result.method,
            n_samples=result.n_kernels,
        )
    return result


def estimate_oneopes_replica0_reweight_fes(
    colvar_path: Path | str,
    cv_names: tuple[str, str],
    target_name: str,
    cv_x: str,
    cv_y: str,
    *,
    axis_x: np.ndarray,
    axis_y: np.ndarray,
    sigma: np.ndarray | float,
    kbt: float,
    burnin_fraction: float = 0.1,
    period: np.ndarray | None = None,
    output_dir: Path | str | None = None,
    device: torch.device | str = "cpu",
    bias_in_energy_units: bool = False,
) -> OpesKernelFesResult:
    """Replica-0 COLVAR reweight FES discarding the first ``burnin_fraction`` (paper ΔF)."""
    import math

    from tps_cofolding.physics.bias.opes_postprocess.colvar import read_plumed_colvar

    colvar = read_plumed_colvar(
        Path(colvar_path),
        cv_names=list(cv_names),
        kbt=kbt,
        bias_in_energy_units=bias_in_energy_units,
    )
    cv = np.asarray(colvar["cv"], dtype=np.float64)
    bias = np.asarray(colvar["bias_kbt"], dtype=np.float64)
    n = cv.shape[0]
    start = min(n, max(0, int(math.ceil(float(burnin_fraction) * n))))
    if start >= n:
        raise ValueError(
            f"burn-in discard ({burnin_fraction:.0%}) leaves no samples from {n} rows",
        )
    cv = cv[start:]
    bias = bias[start:]
    tmp_path = Path(output_dir) / "_replica0_burnin_colvar.tmp" if output_dir else None
    if tmp_path is not None:
        from tps_cofolding.physics.bias.opes_postprocess.colvar import (
            append_plumed_colvar_rows,
            write_plumed_colvar_header,
        )

        tmp_path.parent.mkdir(parents=True, exist_ok=True)
        write_plumed_colvar_header(tmp_path, list(cv_names), extra_fields=["opes.bias"])
        rows = np.column_stack(
            [np.arange(cv.shape[0], dtype=np.float64), cv, bias],
        )
        append_plumed_colvar_rows(tmp_path, rows, append=False)
        colvar_path = tmp_path
    else:
        import tempfile

        with tempfile.NamedTemporaryFile("w", suffix=".colvar", delete=False) as fh:
            from tps_cofolding.physics.bias.opes_postprocess.colvar import (
                append_plumed_colvar_rows,
                write_plumed_colvar_header,
            )

            tmp = Path(fh.name)
            write_plumed_colvar_header(tmp, list(cv_names), extra_fields=["opes.bias"])
            rows = np.column_stack(
                [np.arange(cv.shape[0], dtype=np.float64), cv, bias],
            )
            append_plumed_colvar_rows(tmp, rows, append=False)
            colvar_path = tmp

    return estimate_opes_reweight_fes(
        colvar_path,
        cv_names,
        target_name,
        cv_x,
        cv_y,
        axis_x=axis_x,
        axis_y=axis_y,
        sigma=sigma,
        kbt=kbt,
        output_dir=output_dir,
        period=period,
        device=device,
        bias_in_energy_units=False,
    )


def _save_opes_kernel_artifacts(
    result: OpesKernelFesResult,
    opes_bias: TorchOPESBias,
    output_dir: Path,
    *,
    cv_names: list[str],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    dump_plumed_state(opes_bias, output_dir / "opes_state.dat", cv_names=cv_names)
    stem = f"opes_fes_{result.cv_x}_{result.cv_y}"
    np.savez_compressed(
        output_dir / f"{stem}.npz",
        x_centres=result.x_centres,
        y_centres=result.y_centres,
        fes_2d_kbt=result.fes_2d_kbt,
        fes_x_kbt=result.fes_x_kbt,
        fes_y_kbt=result.fes_y_kbt,
        fes_2d=result.fes_2d_kbt * result.kbt,
        fes_x=result.fes_x_kbt * result.kbt,
        fes_y=result.fes_y_kbt * result.kbt,
        kbt=result.kbt,
        method=result.method,
        n_kernels=result.n_kernels,
        zed=result.zed if result.zed is not None else np.nan,
        biasfactor=result.biasfactor if result.biasfactor is not None else np.nan,
    )
    logger.info(
        "Wrote OPES kernel FES (%d kernels) -> %s",
        result.n_kernels,
        output_dir / f"{stem}.npz",
    )


def target_fes_result_from_opes_kernel(
    opes_result: OpesKernelFesResult,
    *,
    n_frames: int = 0,
) -> Any:
    """Adapt :class:`OpesKernelFesResult` to ``TargetFesResult`` for legacy plot helpers."""
    kbt = opes_result.kbt
    common = dict(
        target_name=opes_result.target_name,
        cv_x=opes_result.cv_x,
        cv_y=opes_result.cv_y,
        x_centres=opes_result.x_centres,
        y_centres=opes_result.y_centres,
        fes_2d=opes_result.fes_2d_kbt * kbt,
        fes_x=opes_result.fes_x_kbt * kbt,
        fes_y=opes_result.fes_y_kbt * kbt,
        kbt=kbt,
        n_frames=n_frames,
    )
    try:
        if opes_result.cv_x in ("ligand_rmsd", "ligand_contacts"):
            from tps_cofolding.evaluation.mdd_fes import TargetFesResult as MddResult

            return MddResult(**common)  # type: ignore[arg-type]
    except ImportError:
        pass
    from tps_cofolding.evaluation.fes_reference import TargetFesResult as Gb99Result

    return Gb99Result(**common)  # type: ignore[arg-type]


def plot_opes_kernel_fes_with_native(
    result: OpesKernelFesResult,
    png_path: Path | str,
    *,
    native_cv: tuple[float, float] | None = None,
) -> None:
    """2-D OPES kernel FES with optional native-structure marker."""
    png_path = Path(png_path)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    xx, yy = np.meshgrid(result.x_centres, result.y_centres)
    im = axes[0].pcolormesh(
        xx, yy, result.fes_2d_kbt, shading="auto", cmap="viridis",
    )
    axes[0].set_xlabel(result.cv_x)
    axes[0].set_ylabel(result.cv_y)
    axes[0].set_title(f"{result.target_name}: OPES kernel FES")
    fig.colorbar(im, ax=axes[0], label="F / kBT")
    if native_cv is not None:
        axes[0].plot(native_cv[0], native_cv[1], "w*", ms=12, mec="k")

    axes[1].plot(result.x_centres, result.fes_x_kbt, color="C0")
    axes[1].set_xlabel(result.cv_x)
    axes[1].set_ylabel("F / kBT")
    if native_cv is not None:
        axes[1].axvline(native_cv[0], color="k", ls="--", lw=0.8)

    axes[2].plot(result.y_centres, result.fes_y_kbt, color="C1")
    axes[2].set_xlabel(result.cv_y)
    axes[2].set_ylabel("F / kBT")
    if native_cv is not None:
        axes[2].axvline(native_cv[1], color="k", ls="--", lw=0.8)

    fig.tight_layout()
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=150)
    plt.close(fig)


def _reference_gpr_fields(
    ref: dict[str, np.ndarray | float | str],
    *,
    source: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return GPR FES arrays from a reference NPZ; raise if missing."""
    from tps_cofolding.evaluation.fes_reference import _require_gpr_fields

    return _require_gpr_fields(ref, source=source)


def plot_opes_kernel_fes_compare(
    result: OpesKernelFesResult,
    ref_npz_path: Path | str,
    png_path: Path | str,
    *,
    opes_bias: TorchOPESBias | None = None,
    native_cv: tuple[float, float] | None = None,
    overlap_warning: str | None = None,
    reference_method: Literal["gpr", "histogram"] = "gpr",
    model_panel_title: str = "TPS+OPES",
    dpi: int = 150,
    marginal_ylim_kbt: float | None = None,
) -> None:
    """Side-by-side TPS+OPES kernel FES vs MD reference (hybrid poster layout)."""
    plot_opes_reference_fes_hybrid(
        result,
        ref_npz_path,
        png_path,
        opes_bias=opes_bias,
        native_cv=native_cv,
        overlap_warning=overlap_warning,
        reference_method=reference_method,
        model_panel_title=model_panel_title,
        dpi=dpi,
        show_marginal_legend=True,
        show_kernel_legend=False,
        marginal_ylim_kbt=marginal_ylim_kbt,
    )


def _kernel_centres_from_bias(
    opes_bias: TorchOPESBias | None,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Return (centres_x, centres_2d) from deposited OPES kernels."""
    if opes_bias is None or int(getattr(opes_bias, "n_kernels", 0)) <= 0:
        return None, None
    kernels: list[dict[str, Any]]
    if hasattr(opes_bias, "state_dict"):
        kernels = opes_bias.state_dict().get("kernels") or []
    else:
        from tps_cofolding.physics.bias.plumed_state import read_plumed_kernels_state

        kernels_path = getattr(opes_bias, "kernels_file", None)
        if kernels_path is None or not Path(kernels_path).is_file():
            return None, None
        kernels = read_plumed_kernels_state(kernels_path).get("kernels") or []
    if not kernels:
        return None, None
    centers = np.asarray([k["center"] for k in kernels], dtype=np.float64)
    if centers.ndim == 1:
        centers = centers.reshape(-1, 1)
    centres_x = centers[:, 0]
    centres_2d = centers[:, :2] if centers.shape[1] >= 2 else None
    return centres_x, centres_2d


def _configure_hybrid_plot_style() -> None:
    """Poster-friendly serif / Computer Modern styling for hybrid FES figures."""
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Computer Modern Roman", "DejaVu Serif", "Times New Roman"],
            "mathtext.fontset": "cm",
            "axes.labelsize": 10,
            "axes.titlesize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8,
        },
    )


def _fes_kbt_limits(
    ref_2d_kbt: np.ndarray,
    *,
    floor: float = 0.0,
) -> tuple[float, float]:
    """Return (vmin, vmax) from finite MD reference 2-D FES values only."""
    finite = ref_2d_kbt[np.isfinite(ref_2d_kbt)]
    if finite.size == 0:
        raise ValueError("no finite MD reference 2-D FES values to plot")
    vmin = max(float(np.min(finite)), floor)
    vmax = float(np.max(finite))
    if vmax <= vmin:
        vmax = vmin + 1.0
    return vmin, vmax


TPS_OPES_PLATEAU_MARGIN_KBT = 0.15


def _mask_tps_opes_plateau(
    fes_kbt: np.ndarray,
    *,
    margin_kbt: float = TPS_OPES_PLATEAU_MARGIN_KBT,
) -> np.ndarray:
    """Hide TPS+OPES values within ``margin_kbt`` of the finite maximum (white)."""
    masked = np.array(fes_kbt, dtype=np.float64, copy=True)
    finite = np.isfinite(masked)
    if not finite.any():
        return masked
    ceiling = float(np.max(masked[finite]))
    masked[finite & (masked >= ceiling - margin_kbt)] = np.nan
    if not np.isfinite(masked).any():
        return np.array(fes_kbt, dtype=np.float64, copy=True)
    return masked


def _fes_kbt_limits_from_array(
    fes_kbt: np.ndarray,
    *,
    floor: float = 0.0,
) -> tuple[float, float]:
    """Return (vmin, vmax) from finite 2-D or 1-D FES values."""
    finite = fes_kbt[np.isfinite(fes_kbt)]
    if finite.size == 0:
        raise ValueError("no finite FES values to plot")
    vmin = max(float(np.min(finite)), floor)
    vmax = float(np.max(finite))
    if vmax <= vmin:
        vmax = vmin + 1.0
    return vmin, vmax


def _fes_support_panel_limits(
    x_centres: np.ndarray,
    y_centres: np.ndarray,
    fes_2d_kbt: np.ndarray,
    *,
    extra_xy: np.ndarray | None = None,
    expand_cells: int = 1,
    padding_frac: float = 0.08,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Tight (xlim, ylim) around finite 2-D FES cells and optional extra points."""
    x_centres = np.asarray(x_centres, dtype=np.float64)
    y_centres = np.asarray(y_centres, dtype=np.float64)
    fes = np.asarray(fes_2d_kbt, dtype=np.float64)
    yy_idx, xx_idx = np.where(np.isfinite(fes))
    if xx_idx.size == 0 and extra_xy is not None and extra_xy.size > 0:
        extra = np.asarray(extra_xy, dtype=np.float64).reshape(-1, 2)
        xlo, xhi = float(extra[:, 0].min()), float(extra[:, 0].max())
        ylo, yhi = float(extra[:, 1].min()), float(extra[:, 1].max())
    elif xx_idx.size == 0:
        return (
            (float(x_centres[0]), float(x_centres[-1])),
            (float(y_centres[0]), float(y_centres[-1])),
        )
    else:
        ix_lo = max(0, int(xx_idx.min()) - expand_cells)
        ix_hi = min(len(x_centres) - 1, int(xx_idx.max()) + expand_cells)
        iy_lo = max(0, int(yy_idx.min()) - expand_cells)
        iy_hi = min(len(y_centres) - 1, int(yy_idx.max()) + expand_cells)
        dx = float(np.median(np.diff(x_centres))) if len(x_centres) > 1 else 0.0
        dy = float(np.median(np.diff(y_centres))) if len(y_centres) > 1 else 0.0
        xlo = float(x_centres[ix_lo]) - 0.5 * dx
        xhi = float(x_centres[ix_hi]) + 0.5 * dx
        ylo = float(y_centres[iy_lo]) - 0.5 * dy
        yhi = float(y_centres[iy_hi]) + 0.5 * dy
        if extra_xy is not None and extra_xy.size > 0:
            extra = np.asarray(extra_xy, dtype=np.float64).reshape(-1, 2)
            xlo = min(xlo, float(extra[:, 0].min()))
            xhi = max(xhi, float(extra[:, 0].max()))
            ylo = min(ylo, float(extra[:, 1].min()))
            yhi = max(yhi, float(extra[:, 1].max()))
    xspan = max(xhi - xlo, 1e-3)
    yspan = max(yhi - ylo, 1e-3)
    return (
        (xlo - padding_frac * xspan, xhi + padding_frac * xspan),
        (ylo - padding_frac * yspan, yhi + padding_frac * yspan),
    )


def _md_ref_panel_limits(
    ref_x: np.ndarray,
    ref_y: np.ndarray,
    ref_2d_kbt: np.ndarray,
    ref_x_kbt: np.ndarray,
    ref_y_kbt: np.ndarray,
    *,
    expand_cells: int = 2,
    padding_frac: float = 0.06,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Panel limits for MD GPR: union of 2-D patch and 1-D marginal support."""
    xlim_2d, ylim_2d = _fes_support_panel_limits(
        ref_x,
        ref_y,
        ref_2d_kbt,
        expand_cells=expand_cells,
        padding_frac=0.0,
    )
    xlo, xhi = xlim_2d
    ylo, yhi = ylim_2d
    ref_x = np.asarray(ref_x, dtype=np.float64)
    ref_y = np.asarray(ref_y, dtype=np.float64)
    fx = np.isfinite(ref_x_kbt)
    fy = np.isfinite(ref_y_kbt)
    if fx.any():
        xlo = min(xlo, float(ref_x[fx].min()))
        xhi = max(xhi, float(ref_x[fx].max()))
    if fy.any():
        ylo = min(ylo, float(ref_y[fy].min()))
        yhi = max(yhi, float(ref_y[fy].max()))
    xspan = max(xhi - xlo, 1e-3)
    yspan = max(yhi - ylo, 1e-3)
    return (
        (xlo - padding_frac * xspan, xhi + padding_frac * xspan),
        (ylo - padding_frac * yspan, yhi + padding_frac * yspan),
    )


def _marginal_fes_kbt_from_2d(
    fes_2d_kbt: np.ndarray,
    *,
    axis: int,
) -> np.ndarray:
    """1-D marginal as min over the other CV on the 2-D GPR grid."""
    return np.nanmin(np.asarray(fes_2d_kbt, dtype=np.float64), axis=axis)


def _plot_ref_gpr_contour(
    ax: plt.Axes,
    fig: plt.Figure,
    *,
    ref_x: np.ndarray,
    ref_y: np.ndarray,
    ref_2d_kbt: np.ndarray,
    cmap: Any,
    vmin: float,
    vmax: float,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    xlab: str,
    ylab: str,
    title: str,
    n_levels: int = 14,
) -> None:
    """GPR reference FES on its native grid; NaNs stay white (no triangulation)."""
    import numpy.ma as ma

    ax.set_facecolor("white")
    xx_grid, yy_grid = np.meshgrid(ref_x, ref_y)
    ref_plot = ma.masked_invalid(ref_2d_kbt)
    levels = np.linspace(vmin, vmax, n_levels)
    cf = ax.contourf(
        xx_grid,
        yy_grid,
        ref_plot,
        levels=levels,
        cmap=cmap,
        extend="max",
    )
    ax.contour(
        xx_grid,
        yy_grid,
        ref_plot,
        levels=levels,
        colors="k",
        linewidths=0.25,
        alpha=0.35,
    )
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.margins(0)
    cbar = fig.colorbar(cf, ax=ax, location="top", pad=0.02, fraction=0.04, shrink=0.9)
    cbar.set_label(r"$F/k_\mathrm{B}T$", labelpad=2, fontsize=8)
    cbar.ax.tick_params(labelsize=7)
    cbar.locator = plt.MaxNLocator(nbins=4)
    cbar.update_ticks()
    ax.set_xlabel(xlab)
    ax.set_ylabel(ylab)
    ax.set_title(title)


def _plot_opes_fes_contour_kernels(
    ax: plt.Axes,
    fig: plt.Figure,
    *,
    ax_x: np.ndarray,
    ax_y: np.ndarray,
    fes_2d_kbt: np.ndarray,
    kernel_centres_2d: np.ndarray | None,
    native_cv: tuple[float, float] | None,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    xlab: str,
    ylab: str,
    show_kernel_legend: bool = False,
    n_levels: int = 14,
    vmin: float | None = None,
    vmax: float | None = None,
    cmap: Any | None = None,
    plateau_margin_kbt: float = TPS_OPES_PLATEAU_MARGIN_KBT,
) -> None:
    """2-D OPES kernel FES as contourf with optional kernel-centre markers."""
    import numpy.ma as ma

    ax.set_facecolor("white")
    xx, yy = np.meshgrid(ax_x, ax_y)
    plot_fes = _mask_tps_opes_plateau(
        np.asarray(fes_2d_kbt, dtype=np.float64),
        margin_kbt=plateau_margin_kbt,
    )
    if vmin is None or vmax is None:
        plot_vmin, plot_vmax = _fes_kbt_limits_from_array(plot_fes)
        if vmin is None:
            vmin = plot_vmin
        if vmax is None:
            vmax = plot_vmax
    levels = np.linspace(vmin, vmax, n_levels)
    plot_masked = ma.masked_invalid(plot_fes)
    contour_cmap = cmap if cmap is not None else "viridis"
    cf = ax.contourf(
        xx,
        yy,
        plot_masked,
        levels=levels,
        cmap=contour_cmap,
        extend="max",
    )
    ax.contour(
        xx,
        yy,
        plot_masked,
        levels=levels,
        colors="k",
        linewidths=0.25,
        alpha=0.35,
    )
    cbar = fig.colorbar(cf, ax=ax, location="top", pad=0.02, fraction=0.04, shrink=0.9)
    cbar.set_label(r"$F/k_\mathrm{B}T$", labelpad=2, fontsize=8)
    cbar.ax.tick_params(labelsize=7)
    cbar.locator = plt.MaxNLocator(nbins=4)
    cbar.update_ticks()
    if kernel_centres_2d is not None and kernel_centres_2d.size > 0:
        ax.scatter(
            kernel_centres_2d[:, 0],
            kernel_centres_2d[:, 1],
            s=14,
            c="none",
            edgecolors="orange",
            linewidths=0.8,
            zorder=5,
        )
        if show_kernel_legend:
            ax.scatter(
                [],
                [],
                s=14,
                c="none",
                edgecolors="orange",
                linewidths=0.8,
                label=f"kernel $c_k$ ({len(kernel_centres_2d)})",
            )
            ax.legend(fontsize=6, loc="upper right", markerscale=0.8)
    if native_cv is not None:
        ax.plot(native_cv[0], native_cv[1], "w*", ms=12, mec="k", zorder=6)
    ax.set_xlabel(xlab)
    ax.set_ylabel(ylab)
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)


def plot_opes_reference_fes_hybrid(
    result: OpesKernelFesResult,
    ref_npz_path: Path | str,
    png_path: Path | str,
    *,
    opes_bias: TorchOPESBias | None = None,
    native_cv: tuple[float, float] | None = None,
    overlap_warning: str | None = None,
    reference_method: Literal["gpr", "histogram"] = "gpr",
    model_panel_title: str | None = None,
    dpi: int = 200,
    show_marginal_legend: bool = True,
    show_kernel_legend: bool = False,
    marginal_ylim_kbt: float | None = None,
    ref_panel_xlim: tuple[float, float] | None = None,
    ref_panel_ylim: tuple[float, float] | None = None,
) -> None:
    """Hybrid 2×2 poster compare: GPR MD reference vs TPS+OPES kernel STATE.

    Top-left: MD reference GPR on its native support (own color scale).
    Top-right: TPS+OPES kernel FES with its own scale; values within
    ``TPS_OPES_PLATEAU_MARGIN_KBT`` of the maximum are hidden (white).
    Bottom row: overlaid 1-D marginals for each CV.
    """
    from tps_cofolding.evaluation.fes_reference import (
        _viridis_cmap_with_bad,
        load_reference_fes_npz,
    )

    _configure_hybrid_plot_style()
    ref = load_reference_fes_npz(ref_npz_path)
    ref_x = np.asarray(ref["x_centres"], dtype=np.float64)
    ref_y = np.asarray(ref["y_centres"], dtype=np.float64)
    ref_kbt = float(ref["kbt"])

    if overlap_warning is None:
        overlap_warning = _reference_fes_overlap_warning(
            result.x_centres,
            result.y_centres,
            ref_npz_path,
            cv_x=result.cv_x,
            cv_y=result.cv_y,
        )

    model_x = result.x_centres
    model_y = result.y_centres
    model_2d_kbt = result.fes_2d_kbt
    model_fes_x_kbt = result.fes_x_kbt
    model_fes_y_kbt = result.fes_y_kbt

    ref_method_label = reference_method
    if reference_method == "gpr":
        try:
            ref_x, ref_y, ref_fes_2d, ref_fes_x, ref_fes_y = _reference_gpr_fields(
                ref, source=str(ref_npz_path),
            )
        except KeyError as exc:
            logger.warning(
                "GPR reference unavailable (%s); falling back to histogram FES.", exc,
            )
            ref_method_label = "histogram"
            ref_fes_2d = np.asarray(ref["fes_2d"], dtype=np.float64)
            ref_fes_x = np.asarray(ref["fes_x"], dtype=np.float64)
            ref_fes_y = np.asarray(ref["fes_y"], dtype=np.float64)
    else:
        ref_fes_2d = np.asarray(ref["fes_2d"], dtype=np.float64)
        ref_fes_x = np.asarray(ref["fes_x"], dtype=np.float64)
        ref_fes_y = np.asarray(ref["fes_y"], dtype=np.float64)

    ref_2d_kbt = ref_fes_2d / ref_kbt
    ref_x_kbt = ref_fes_x / ref_kbt
    ref_y_kbt = ref_fes_y / ref_kbt

    ref_vmin, ref_vmax = _fes_kbt_limits(ref_2d_kbt)
    model_2d_plot = _mask_tps_opes_plateau(model_2d_kbt)
    model_vmin, model_vmax = _fes_kbt_limits_from_array(model_2d_plot)
    model_panel = model_panel_title if model_panel_title is not None else "TPS+OPES"
    marginal_model_label = "TPS+OPES"

    xlab = _pretty_cv_label(result.cv_x)
    ylab = _pretty_cv_label(result.cv_y)
    cmap = _viridis_cmap_with_bad(bad_color="#ffffff")
    _, kernel_centres_2d = _kernel_centres_from_bias(opes_bias)

    ref_xlim, ref_ylim = _md_ref_panel_limits(
        ref_x,
        ref_y,
        ref_2d_kbt,
        _marginal_fes_kbt_from_2d(ref_2d_kbt, axis=0),
        _marginal_fes_kbt_from_2d(ref_2d_kbt, axis=1),
    )
    # Keep data-computed limits for marginal x-axes before applying any panel overrides.
    ref_xlim_data = ref_xlim
    ref_ylim_data = ref_ylim
    if ref_panel_xlim is not None:
        ref_xlim = ref_panel_xlim
    if ref_panel_ylim is not None:
        ref_ylim = ref_panel_ylim
    model_xlim, model_ylim = _fes_support_panel_limits(
        model_x,
        model_y,
        model_2d_plot,
        extra_xy=kernel_centres_2d,
    )

    fig, axes = plt.subplots(2, 2, figsize=(6.4, 6.4), squeeze=False, layout="constrained")
    ax_ref_2d, ax_model_2d = axes[0, 0], axes[0, 1]
    ax_x, ax_y = axes[1, 0], axes[1, 1]

    _plot_ref_gpr_contour(
        ax_ref_2d,
        fig,
        ref_x=ref_x,
        ref_y=ref_y,
        ref_2d_kbt=ref_2d_kbt,
        cmap=cmap,
        vmin=ref_vmin,
        vmax=ref_vmax,
        xlim=ref_xlim,
        ylim=ref_ylim,
        xlab=xlab,
        ylab=ylab,
        title=rf"MD reference ({ref_method_label.upper()})",
    )

    _plot_opes_fes_contour_kernels(
        ax_model_2d,
        fig,
        ax_x=model_x,
        ax_y=model_y,
        fes_2d_kbt=model_2d_kbt,
        kernel_centres_2d=kernel_centres_2d,
        native_cv=None,
        xlim=model_xlim,
        ylim=model_ylim,
        xlab=xlab,
        ylab=ylab,
        show_kernel_legend=show_kernel_legend,
        vmin=model_vmin,
        vmax=model_vmax,
        cmap=cmap,
    )
    ax_model_2d.set_title(model_panel)

    ref_x_plot = _marginal_fes_kbt_from_2d(ref_2d_kbt, axis=0)
    model_x_plot = _mask_tps_opes_plateau(
        np.where(np.isfinite(model_fes_x_kbt), model_fes_x_kbt, np.nan),
    )
    ref_y_plot = _marginal_fes_kbt_from_2d(ref_2d_kbt, axis=1)
    model_y_plot = _mask_tps_opes_plateau(
        np.where(np.isfinite(model_fes_y_kbt), model_fes_y_kbt, np.nan),
    )
    if marginal_ylim_kbt is not None:
        marg_vmax = float(marginal_ylim_kbt)
    else:
        marg_vmax = max(
            ref_vmax,
            float(np.nanmax(model_x_plot)) if np.isfinite(model_x_plot).any() else ref_vmax,
            float(np.nanmax(model_y_plot)) if np.isfinite(model_y_plot).any() else ref_vmax,
        ) * 1.05

    ax_x.plot(
        ref_x,
        ref_x_plot,
        color="C1",
        ls="--",
        label=rf"MD ref ({ref_method_label.upper()})",
    )
    ax_x.plot(model_x, model_x_plot, color="C0", label=marginal_model_label)
    ax_x.set_xlim(ref_xlim_data)
    ax_x.set_ylim(ref_vmin, marg_vmax)
    ax_x.set_xlabel(xlab)
    ax_x.set_ylabel(r"$F/k_\mathrm{B}T$")
    ax_x.set_title(rf"1-D marginal (${_latex_cv_name(result.cv_x)}$)")
    if show_marginal_legend:
        ax_x.legend(fontsize=8)

    ax_y.plot(
        ref_y,
        ref_y_plot,
        color="C1",
        ls="--",
        label=rf"MD ref ({ref_method_label.upper()})",
    )
    ax_y.plot(model_y, model_y_plot, color="C0", label=marginal_model_label)
    ax_y.set_xlim(ref_ylim_data)
    ax_y.set_ylim(ref_vmin, marg_vmax)
    ax_y.set_xlabel(ylab)
    ax_y.set_ylabel(r"$F/k_\mathrm{B}T$")
    ax_y.set_title(rf"1-D marginal (${_latex_cv_name(result.cv_y)}$)")
    if show_marginal_legend:
        ax_y.legend(fontsize=8)

    title = rf"{result.target_name}: MD reference vs TPS+OPES"
    if overlap_warning is not None:
        title += f"\n{overlap_warning}"
    fig.suptitle(title, fontsize=10)
    png_path = Path(png_path)
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=dpi)
    plt.close(fig)
    logger.info("Hybrid FES compare plot -> %s", png_path)


def _shared_plot_limits(
    ax_x: np.ndarray,
    ax_y: np.ndarray,
    *,
    kernel_centres_2d: np.ndarray | None = None,
    sample_cvs: np.ndarray | None = None,
    native_cv: tuple[float, float] | None = None,
    padding_frac: float = 0.02,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Compute consistent (xlim, ylim) spanning grid, kernels, samples, and native marker."""
    xlo, xhi = float(ax_x[0]), float(ax_x[-1])
    ylo, yhi = float(ax_y[0]), float(ax_y[-1])

    xs: list[np.ndarray] = [np.array([xlo, xhi], dtype=np.float64)]
    ys: list[np.ndarray] = [np.array([ylo, yhi], dtype=np.float64)]
    if kernel_centres_2d is not None and kernel_centres_2d.size > 0:
        xs.append(kernel_centres_2d[:, 0])
        ys.append(kernel_centres_2d[:, 1])
    if sample_cvs is not None and sample_cvs.size > 0:
        sc = np.asarray(sample_cvs, dtype=np.float64)
        if sc.ndim == 1:
            sc = sc.reshape(-1, 1)
        xs.append(sc[:, 0])
        if sc.shape[1] > 1:
            ys.append(sc[:, 1])
    if native_cv is not None:
        xs.append(np.array([native_cv[0]], dtype=np.float64))
        if len(native_cv) > 1:
            ys.append(np.array([native_cv[1]], dtype=np.float64))

    xlo = float(np.min([np.min(a) for a in xs]))
    xhi = float(np.max([np.max(a) for a in xs]))
    ylo = float(np.min([np.min(a) for a in ys]))
    yhi = float(np.max([np.max(a) for a in ys]))
    xspan = max(xhi - xlo, 1e-3)
    yspan = max(yhi - ylo, 1e-3)
    return (
        (xlo - padding_frac * xspan, xhi + padding_frac * xspan),
        (ylo - padding_frac * yspan, yhi + padding_frac * yspan),
    )


def plot_opes_tps_fes_rich(
    result: OpesKernelFesResult,
    png_path: Path | str,
    *,
    opes_bias: "TorchOPESBias | None" = None,
    sample_cvs: np.ndarray | None = None,
    native_cv: tuple[float, float] | None = None,
    cv_labels: tuple[str, str] | None = None,
    dpi: int = 160,
) -> None:
    """6-panel OPES+TPS FES diagnostic plot.

    Top row (1-D along cv_x / ligand RMSD):
        (a) OPES kernel probability density P̂_OPES(s) with kernel center ticks.
        (b) Biased FES –ln(p̂_OPES/p̂_max) vs unbiased –ln(p̂_sample/p̂_max).
        (c) Raw TPS sample histogram {s_i} vs OPES smooth PDF.

    Bottom row (2-D over cv_x × cv_y):
        (d) 2-D OPES kernel FES contourf with kernel centres (circles) and native (star).
        (e) 2-D OPES probability density P̂_OPES(s1, s2).
        (f) 2-D TPS sample hexbin (log counts) with FES contours overlaid.

    Parameters
    ----------
    result:
        Precomputed OPES kernel FES result.
    png_path:
        Output PNG path.
    opes_bias:
        Live TorchOPESBias; if provided, kernel centres are shown in panels (a) and (d).
    sample_cvs:
        TPS accepted terminal CV values, shape ``(N, 2)`` with columns ``[cv_x, cv_y]``.
    native_cv:
        ``(cv_x_val, cv_y_val)`` for the native/holo structure marker.
    cv_labels:
        Human-readable axis labels overriding ``result.cv_x / cv_y``.
    """
    png_path = Path(png_path)
    png_path.parent.mkdir(parents=True, exist_ok=True)

    xlab = cv_labels[0] if cv_labels else _pretty_cv_label(result.cv_x)
    ylab = cv_labels[1] if cv_labels else _pretty_cv_label(result.cv_y)

    # --- shared geometry --------------------------------------------------
    ax_x = result.x_centres         # shape (nx,)
    ax_y = result.y_centres          # shape (ny,)
    fes_2d = result.fes_2d_kbt       # shape (ny, nx)
    dx = float(ax_x[1] - ax_x[0]) if len(ax_x) > 1 else 1.0
    dy = float(ax_y[1] - ax_y[0]) if len(ax_y) > 1 else 1.0

    # Scale factor: biasfactor for explore-mode, 1 for convergence
    sf = float(result.biasfactor) if result.biasfactor is not None and result.biasfactor > 1 else 1.0

    # OPES 2-D probability (unnormalised Boltzmann weight, then normalise)
    prob_2d_raw = np.exp(-fes_2d / sf)               # shape (ny, nx)
    norm_2d = prob_2d_raw.sum() * dx * dy
    norm_2d = max(norm_2d, np.finfo(np.float64).tiny)
    prob_2d = prob_2d_raw / norm_2d                  # ∫ P̂ ds1 ds2 ≈ 1

    # OPES 1-D marginal probability along cv_x (integrate over cv_y)
    prob_1d_x = prob_2d.sum(axis=0) * dy             # shape (nx,)

    # Kernel centres (1-D projection onto cv_x, for rug ticks)
    kernel_centres_x, kernel_centres_2d = _kernel_centres_from_bias(opes_bias)

    # Sample CVs split by dimension
    samp_x: np.ndarray | None = None
    samp_y: np.ndarray | None = None
    n_samples = 0
    if sample_cvs is not None and sample_cvs.ndim == 2 and sample_cvs.shape[0] > 0:
        samp_x = sample_cvs[:, 0]
        samp_y = sample_cvs[:, 1] if sample_cvs.shape[1] > 1 else None
        n_samples = sample_cvs.shape[0]

    (xlim_lo, xlim_hi), (ylim_lo, ylim_hi) = _shared_plot_limits(
        ax_x,
        ax_y,
        kernel_centres_2d=kernel_centres_2d,
        sample_cvs=sample_cvs,
        native_cv=native_cv,
    )

    fig, axes = plt.subplots(
        2, 3, figsize=(13, 8), constrained_layout=True,
    )

    # -----------------------------------------------------------------------
    # Panel (a): OPES 1-D PDF with kernel ticks
    # -----------------------------------------------------------------------
    ax = axes[0, 0]
    ax.fill_between(ax_x, prob_1d_x, alpha=0.5, color="C0")
    ax.plot(ax_x, prob_1d_x, color="C0", lw=1.5)
    if kernel_centres_x is not None:
        # Draw dashed vertical lines at every kernel centre
        kc_in_range = kernel_centres_x[
            (kernel_centres_x >= ax_x[0]) & (kernel_centres_x <= ax_x[-1])
        ]
        ymax_frac = 0.85
        for xk in kc_in_range:
            ax.axvline(xk, color="orange", lw=0.6, ls="--", alpha=0.7)
        ax.annotate(
            f"kernels: {len(kernel_centres_x)}",
            xy=(0.97, 0.95),
            xycoords="axes fraction",
            ha="right",
            va="top",
            fontsize=7,
            color="darkorange",
        )
    ax.set_xlabel(xlab)
    ax.set_ylabel(r"$\hat{P}_\mathrm{OPES}(s)$")
    ax.set_title("(a)")
    ax.set_xlim(xlim_lo, xlim_hi)

    # -----------------------------------------------------------------------
    # Panel (b): biased vs unbiased 1-D FES
    # -----------------------------------------------------------------------
    ax = axes[0, 1]
    # Biased (OPES) FES: -ln(P̂_OPES / max)
    p_ref_biased = max(float(prob_1d_x.max()), np.finfo(np.float64).tiny)
    biased_fes = -np.log(np.clip(prob_1d_x, np.finfo(np.float64).tiny, None) / p_ref_biased)

    ax.plot(ax_x, biased_fes, color="green", lw=2.0, label=r"Biased: $-\ln(\hat{\rho}/\hat{\rho}_\mathrm{max})$")

    # Unbiased FES from raw TPS samples
    if samp_x is not None and len(samp_x) >= 5:
        hist_counts, hist_edges = np.histogram(
            samp_x, bins=min(40, n_samples // 3 + 1), density=True,
        )
        hist_centres = 0.5 * (hist_edges[:-1] + hist_edges[1:])
        hist_density = hist_counts / max(float(hist_counts.max()), np.finfo(np.float64).tiny)
        unbiased_fes = -np.log(np.clip(hist_density, 1e-10, None))
        unbiased_fes -= unbiased_fes.min()
        # shade region under unbiased curve
        ax.fill_between(hist_centres, unbiased_fes, alpha=0.15, color="red")
        ax.plot(
            hist_centres,
            unbiased_fes,
            color="red",
            lw=2.0,
            label=r"Unbiased: $-\ln(\hat{\rho}/\hat{\rho}_\mathrm{max})$",
        )

    ax.set_xlabel(xlab)
    ax.set_ylabel(r"$-\ln(\hat{\rho}/\hat{\rho}_\mathrm{max})$")
    ax.set_title("(b)")
    ax.legend(fontsize=7, loc="upper right")
    ax.set_xlim(xlim_lo, xlim_hi)

    # -----------------------------------------------------------------------
    # Panel (c): sample histogram vs OPES smooth PDF
    # -----------------------------------------------------------------------
    ax = axes[0, 2]
    if samp_x is not None and len(samp_x) >= 5:
        ax.hist(
            samp_x,
            bins=min(40, n_samples // 3 + 1),
            density=True,
            color="#9B59B6",
            alpha=0.6,
            label=r"$\{s_i\}$" + f" ($N = {n_samples}$)",
        )
    # OPES PDF curve
    ax.plot(ax_x, prob_1d_x, color="C0", lw=2.0, label=r"$\hat{P}_\mathrm{OPES}(s)$")
    ax.set_xlabel(xlab)
    ax.set_ylabel("PDF$(s)$")
    ax.set_title("(c)")
    ax.legend(fontsize=7)
    ax.set_xlim(xlim_lo, xlim_hi)

    # -----------------------------------------------------------------------
    # Panel (d): 2-D FES contourf + kernel centres + native star
    # -----------------------------------------------------------------------
    ax = axes[1, 0]
    _plot_opes_fes_contour_kernels(
        ax,
        fig,
        ax_x=ax_x,
        ax_y=ax_y,
        fes_2d_kbt=fes_2d,
        kernel_centres_2d=kernel_centres_2d,
        native_cv=native_cv,
        xlim=(xlim_lo, xlim_hi),
        ylim=(ylim_lo, ylim_hi),
        xlab=xlab,
        ylab=ylab,
        show_kernel_legend=True,
    )
    ax.set_title("(d)")

    xx, yy = np.meshgrid(ax_x, ax_y)

    # -----------------------------------------------------------------------
    # Panel (e): 2-D OPES probability density
    # -----------------------------------------------------------------------
    ax = axes[1, 1]
    ce = ax.contourf(xx, yy, prob_2d, levels=14, cmap="viridis")
    ax.contour(xx, yy, prob_2d, levels=14, colors="k", linewidths=0.3, alpha=0.4)
    total_prob = float(prob_2d.sum() * dx * dy)
    prob_label = (
        r"$\hat{P}_\mathrm{OPES}(s_1, s_2)$"
        + f"\n(norm \u2248 {total_prob:.2f})"
    )
    fig.colorbar(ce, ax=ax, label=prob_label, fraction=0.046, pad=0.04)
    if native_cv is not None:
        ax.plot(native_cv[0], native_cv[1], "w*", ms=12, mec="k", zorder=6)
    ax.set_xlabel(xlab)
    ax.set_ylabel(ylab)
    ax.set_title("(e)")
    ax.set_xlim(xlim_lo, xlim_hi)
    ax.set_ylim(ylim_lo, ylim_hi)

    # -----------------------------------------------------------------------
    # Panel (f): 2-D sample hexbin (log counts) + FES contours
    # -----------------------------------------------------------------------
    ax = axes[1, 2]
    if samp_x is not None and samp_y is not None and len(samp_x) >= 5:
        gridsize = max(10, min(25, n_samples // 8))
        hb = ax.hexbin(
            samp_x, samp_y,
            gridsize=gridsize,
            cmap="Purples",
            mincnt=1,
            extent=[xlim_lo, xlim_hi, ylim_lo, ylim_hi],
        )
        fig.colorbar(hb, ax=ax, label="counts", fraction=0.046, pad=0.04)
        # Overlay FES contours
        ax.contour(xx, yy, fes_2d, levels=8, colors="#5B9BD5", linewidths=0.8, alpha=0.8)
    else:
        ax.text(
            0.5, 0.5, f"N = {n_samples}\n(too few samples\nfor hexbin)",
            ha="center", va="center", transform=ax.transAxes, fontsize=9,
        )
        ax.contourf(xx, yy, fes_2d, levels=14, cmap="Purples", alpha=0.5)
    if native_cv is not None:
        ax.plot(native_cv[0], native_cv[1], "w*", ms=12, mec="k", zorder=6)
    ax.set_xlabel(xlab)
    ax.set_ylabel(ylab)
    ax.set_title("(f)")
    ax.set_xlim(xlim_lo, xlim_hi)
    ax.set_ylim(ylim_lo, ylim_hi)

    fig.suptitle(
        f"{result.target_name} — OPES+TPS FES  "
        f"({result.n_kernels} kernels, $N_{{\\mathrm{{acc}}}}={n_samples}$)",
        fontsize=11,
    )
    fig.savefig(png_path, dpi=dpi)
    plt.close(fig)
    logger.info("Rich FES plot -> %s", png_path)


def _latex_cv_name(cv_name: str) -> str:
    """Return a LaTeX CV token for titles and legends."""
    _NAMES: dict[str, str] = {
        "ligand_rmsd": r"\mathrm{RMSD}_\mathrm{lig}",
        "ligand_contacts": r"N_\mathrm{contacts}",
        "ligand_pocket_dist": r"d_\mathrm{pocket}",
        "rmsd": r"\mathrm{RMSD}",
        "rg": r"R_g",
    }
    return _NAMES.get(cv_name, cv_name)


def _pretty_cv_label(cv_name: str) -> str:
    """Return a human-readable axis label for a known CV name."""
    _LABELS: dict[str, str] = {
        "ligand_rmsd": r"$\mathrm{RMSD}_\mathrm{lig}$ (nm)",
        "ligand_contacts": r"$N_\mathrm{contacts}$",
        "ligand_pocket_dist": r"$d_\mathrm{pocket}$ (nm)",
        "rmsd": r"$\mathrm{RMSD}$ (nm)",
        "rg": r"$R_g$ (nm)",
    }
    return _LABELS.get(cv_name, cv_name)


def write_opes_fes_plot_artifacts(
    result: OpesKernelFesResult,
    output_dir: Path | str,
    *,
    reference_fes: Path | str | None = None,
    native_cv: tuple[float, float] | None = None,
    opes_bias: "TorchOPESBias | None" = None,
    sample_cvs: np.ndarray | None = None,
) -> None:
    """Write OPES kernel FES PNGs (rich 6-panel + optional MD reference compare)."""
    out = Path(output_dir)
    stem = f"model_fes_{result.cv_x}_{result.cv_y}"
    plot_opes_tps_fes_rich(
        result,
        out / f"{stem}.png",
        opes_bias=opes_bias,
        sample_cvs=sample_cvs,
        native_cv=native_cv,
    )
    if reference_fes is not None:
        plot_opes_kernel_fes_compare(
            result,
            reference_fes,
            out / f"{stem}_compare.png",
            opes_bias=opes_bias,
            native_cv=native_cv,
        )


def make_live_opes_fes_plot_callback(
    opes_bias: TorchOPESBias,
    *,
    target_name: str,
    cv_x: str,
    cv_y: str,
    cv_names: tuple[str, str],
    output_dir: Path | str,
    reference_fes: Path | str | None,
    n_grid_points: int,
    native_cv: tuple[float, float] | None,
    device: torch.device | str | None,
    interval: int,
    sample_cvs_getter: Callable[[], np.ndarray] | None = None,
    axis_x_bounds: tuple[float, float] | None = None,
    axis_y_bounds: tuple[float, float] | None = None,
) -> Callable[[int, dict[str, Any]], None]:
    """Return a TPS ``step_callback`` that refreshes FES PNGs every ``interval`` MC steps.

    Parameters
    ----------
    sample_cvs_getter:
        Zero-arg callable returning the current accepted CV array ``(N, 2)``.
        Called each time the callback fires so the rich plot shows up-to-date samples.
    """
    out = Path(output_dir)
    stem = f"model_fes_{cv_x}_{cv_y}"

    def cb(mc_step: int, _entry: dict[str, Any]) -> None:
        if interval <= 0 or mc_step % interval != 0:
            return
        if int(opes_bias.n_kernels) < 1:
            return
        try:
            current_cvs = sample_cvs_getter() if sample_cvs_getter is not None else None
            opes_fes = estimate_opes_kernel_fes(
                opes_bias,
                target_name,
                cv_x,
                cv_y,
                output_dir=None,
                cv_names=cv_names,
                reference_fes=reference_fes,
                n_grid_points=n_grid_points,
                min_kernels=1,
                device=device,
                sample_cvs=current_cvs,
                native_cv=native_cv,
                axis_x_bounds=axis_x_bounds,
                axis_y_bounds=axis_y_bounds,
            )
            write_opes_fes_plot_artifacts(
                opes_fes,
                out,
                reference_fes=reference_fes,
                native_cv=native_cv,
                opes_bias=opes_bias,
                sample_cvs=current_cvs,
            )
            logger.info(
                "Live FES plot at MC step %d (%s): n_kernels=%d -> %s",
                mc_step,
                target_name,
                opes_fes.n_kernels,
                out / f"{stem}.png",
            )
        except Exception as exc:
            logger.warning(
                "Live FES plot skipped at MC step %d (%s): %s",
                mc_step,
                target_name,
                exc,
            )

    return cb


def _resolve_plumed_state_path(output_dir: Path) -> Path:
    """Pick STATE or KERNELS artifact written during a TPS+OPES run."""
    for name in ("STATE", "KERNELS", "opes_state.dat"):
        candidate = output_dir / name
        if candidate.is_file() and candidate.stat().st_size > 0:
            return candidate
    raise FileNotFoundError(
        f"no PLUMED OPES STATE/KERNELS artifact in {output_dir} "
        "(expected STATE or KERNELS after TPS+OPES sampling)",
    )


def _load_opes_fes_state_from_dir(output_dir: Path) -> dict[str, Any]:
    """Load OPES kernel state for FES post-processing from a TPS output dir.

    PLUMED explore runs write the full deposited kernel list to ``KERNELS`` while
    ``STATE`` / ``bck.last.STATE`` hold accumulator scalars.  Merge both when present.
    """
    from tps_cofolding.physics.bias.plumed_state import read_plumed_kernels_state

    out = Path(output_dir)
    kernels_path = out / "KERNELS"
    scalar_path: Path | None = None
    for name in ("bck.last.STATE", "STATE", "opes_state.dat"):
        candidate = out / name
        if candidate.is_file() and candidate.stat().st_size > 0:
            scalar_path = candidate
            break

    if kernels_path.is_file() and kernels_path.stat().st_size > 0:
        state = read_plumed_kernels_state(kernels_path)
        if scalar_path is not None and scalar_path.resolve() != kernels_path.resolve():
            scalars = read_plumed_kernels_state(scalar_path)
            for key in (
                "zed",
                "counter",
                "sum_weights",
                "sum_weights2",
                "biasfactor",
                "explore",
                "bias_prefactor",
                "kbt",
                "barrier",
                "epsilon",
                "kernel_cutoff",
                "compression_threshold",
            ):
                if key in scalars:
                    state[key] = scalars[key]
            if bool(state.get("explore", False)):
                state["kde_norm"] = float(
                    state.get("counter", len(state.get("kernels") or [])),
                )
            else:
                state["kde_norm"] = float(state.get("sum_weights", 1.0))
        return state

    if scalar_path is None:
        raise FileNotFoundError(
            f"no PLUMED OPES STATE/KERNELS artifact in {out} "
            "(expected KERNELS and/or STATE after TPS+OPES sampling)",
        )
    return read_plumed_kernels_state(scalar_path)


def postprocess_opes_kernel_fes_from_dir(
    output_dir: Path | str,
    *,
    target_name: str,
    cv_x: str,
    cv_y: str,
    cv_names: tuple[str, str] | None = None,
    n_grid_points: int = 80,
    min_kernels: int = 1,
    axis_x_bounds: tuple[float, float] | None = None,
    axis_y_bounds: tuple[float, float] | None = None,
    native_cv: tuple[float, float] | None = None,
    reference_fes: Path | str | None = None,
    device: torch.device | str | None = "cpu",
    write_plots: bool = True,
) -> OpesKernelFesResult:
    """Build OPES kernel STATE FES from saved PLUMED artifacts after MC sampling.

    Use when ``run_tps_fes`` finishes MC steps but FES finalization fails (e.g.
    ``min_kernels`` threshold), or to regenerate plots from an existing run dir.
    """
    from tps_cofolding.physics.bias.opes_postprocess.fes_state import fes_state_grid_2d

    out = Path(output_dir)
    state = _load_opes_fes_state_from_dir(out)
    n_kernels = len(state.get("kernels") or [])
    if n_kernels < min_kernels:
        raise RuntimeError(
            f"OPES kernel STATE FES requires at least {min_kernels} deposited kernels; "
            f"got {n_kernels} in {out}. Increase --n-mc-steps and/or set --opes-pace 1.",
        )

    names = cv_names if cv_names is not None else (cv_x, cv_y)
    ensemble_path = out / "tps_terminal_ensemble.npz"
    sample_cvs: np.ndarray | None = None
    if ensemble_path.is_file():
        try:
            ens = np.load(ensemble_path)
            if "sample_cvs" in ens:
                sample_cvs = np.asarray(ens["sample_cvs"], dtype=np.float64)
        except (OSError, ValueError, Exception):
            sample_cvs = None

    axis_x, axis_y = resolve_cv_axes_from_state(
        state,
        (str(names[0]), str(names[1])),
        n_points=n_grid_points,
        sample_cvs=sample_cvs,
        native_cv=native_cv,
        axis_x_bounds=axis_x_bounds,
        axis_y_bounds=axis_y_bounds,
    )
    if reference_fes is not None:
        _reference_fes_overlap_warning(axis_x, axis_y, reference_fes, cv_x=cv_x, cv_y=cv_y)

    fes_2d_kbt = fes_state_grid_2d(
        state,
        axis_x,
        axis_y,
        device=device if device is not None else "cpu",
        mintozero=True,
        cv_period=np.asarray(state["cv_period"], dtype=np.float64)
        if state.get("cv_period") is not None
        else None,
    )
    fes_x_kbt, fes_y_kbt = _marginals_from_2d_kbt(fes_2d_kbt)
    kbt = float(state.get("kbt", 2.4943398))
    bf = state.get("biasfactor", 0.0)
    import math

    result = OpesKernelFesResult(
        target_name=target_name,
        cv_x=str(cv_x),
        cv_y=str(cv_y),
        x_centres=axis_x,
        y_centres=axis_y,
        fes_2d_kbt=fes_2d_kbt,
        fes_x_kbt=fes_x_kbt,
        fes_y_kbt=fes_y_kbt,
        kbt=kbt,
        n_kernels=n_kernels,
        method="opes_state",
        zed=float(state.get("zed", 0.0)),
        biasfactor=(
            None
            if bf == "inf" or (isinstance(bf, float) and math.isinf(bf))
            else float(bf)
        ),
    )
    stem = f"opes_fes_{result.cv_x}_{result.cv_y}"
    save_opes_kernel_fes_npz(result, out / f"{stem}.npz")
    if write_plots:
        write_opes_fes_plot_artifacts(
            result,
            out,
            reference_fes=reference_fes,
            native_cv=native_cv,
            sample_cvs=sample_cvs,
        )
        plot_opes_kernel_fes_with_native(
            result,
            out / f"{stem}_native.png",
            native_cv=native_cv,
        )
    return result


def _last_kernel_sigma_from_state(state: dict[str, Any]) -> np.ndarray:
    """Return per-dimension bandwidth of the last deposited kernel (PLUMED reweighting)."""
    kernels = state.get("kernels") or []
    if not kernels:
        ndim = int(state.get("ndim", 2))
        return np.full(ndim, 0.5, dtype=np.float64)
    sig = np.asarray(kernels[-1]["sigma"], dtype=np.float64)
    if sig.ndim == 0:
        sig = sig.reshape(1)
    return np.maximum(sig, 1e-3)


def postprocess_opes_reweight_fes_from_dir(
    output_dir: Path | str,
    *,
    target_name: str,
    cv_x: str,
    cv_y: str,
    cv_names: tuple[str, str] | None = None,
    axis_x: np.ndarray | None = None,
    axis_y: np.ndarray | None = None,
    kbt: float | None = None,
    device: torch.device | str | None = "cpu",
    write_plots: bool = True,
    native_cv: tuple[float, float] | None = None,
    reference_fes: Path | str | None = None,
) -> OpesKernelFesResult:
    """Build sample-reweighted FES from saved COLVAR or terminal ensemble.

    When ``opes_colvar.dat`` exists (``--fes-reweight`` runs), uses PLUMED-style
    COLVAR reweighting.  Otherwise falls back to accepted terminal samples in
    ``tps_terminal_ensemble.npz`` with stored importance weights.
    """
    out = Path(output_dir)
    names = cv_names if cv_names is not None else (cv_x, cv_y)
    colvar_path = out / "opes_colvar.dat"
    state = _load_opes_fes_state_from_dir(out)
    kbt_val = float(kbt if kbt is not None else state.get("kbt", 2.4943398))
    sigma = _last_kernel_sigma_from_state(state)
    ensemble_path = out / "tps_terminal_ensemble.npz"
    sample_cvs: np.ndarray | None = None
    if ensemble_path.is_file():
        try:
            ens = np.load(ensemble_path)
            if "sample_cvs" in ens:
                sample_cvs = np.asarray(ens["sample_cvs"], dtype=np.float64)
        except (OSError, ValueError):
            sample_cvs = None

    if axis_x is None or axis_y is None:
        axis_x, axis_y = resolve_cv_axes_from_state(
            state,
            (str(names[0]), str(names[1])),
            n_points=80,
            sample_cvs=sample_cvs,
            native_cv=native_cv,
        )

    if colvar_path.is_file():
        result = estimate_opes_reweight_fes(
            colvar_path,
            (str(names[0]), str(names[1])),
            target_name,
            cv_x,
            cv_y,
            axis_x=axis_x,
            axis_y=axis_y,
            sigma=sigma,
            kbt=kbt_val,
            output_dir=None,
            device=device if device is not None else "cpu",
        )
    else:
        if not ensemble_path.is_file():
            raise FileNotFoundError(
                f"sample reweight FES requires {colvar_path.name} or {ensemble_path.name} in {out}",
            )
        try:
            ens = np.load(ensemble_path)
        except (OSError, ValueError) as exc:
            raise RuntimeError(
                f"cannot read terminal ensemble {ensemble_path} (partial/corrupt checkpoint?); "
                "kernel FES may still be valid from KERNELS/STATE",
            ) from exc
        sample_cvs = np.asarray(ens["sample_cvs"], dtype=np.float64)
        weights = np.asarray(ens["weights"], dtype=np.float64).ravel()
        if sample_cvs.shape[0] != weights.size:
            raise ValueError(
                f"sample_cvs rows {sample_cvs.shape[0]} != weights length {weights.size} in {ensemble_path}",
            )
        if sample_cvs.shape[0] == 0:
            raise RuntimeError(f"terminal ensemble in {ensemble_path} has zero accepted samples")

        from tps_cofolding.physics.bias.opes_postprocess.fes_state import meshgrid_2d

        flat, shape = meshgrid_2d(axis_x, axis_y)
        grid_t = torch.as_tensor(flat, device=device, dtype=torch.float64)
        sample_t = torch.as_tensor(sample_cvs, device=device, dtype=torch.float64)
        bias_kbt = torch.as_tensor(np.log(np.maximum(weights, 1e-300)), device=device, dtype=torch.float64)
        sig_t = torch.as_tensor(sigma, device=device, dtype=torch.float64)
        fes_flat = fes_reweight_grid_kbt(
            grid_t,
            sample_t,
            bias_kbt,
            sig_t,
            mintozero=True,
        )
        fes_2d_kbt = fes_flat.detach().cpu().numpy().reshape(shape)
        fes_x_kbt, fes_y_kbt = _marginals_from_2d_kbt(fes_2d_kbt)
        result = OpesKernelFesResult(
            target_name=target_name,
            cv_x=str(cv_x),
            cv_y=str(cv_y),
            x_centres=axis_x,
            y_centres=axis_y,
            fes_2d_kbt=fes_2d_kbt,
            fes_x_kbt=fes_x_kbt,
            fes_y_kbt=fes_y_kbt,
            kbt=kbt_val,
            n_kernels=int(sample_cvs.shape[0]),
            method="opes_reweight",
        )

    stem = f"opes_fes_reweight_{result.cv_x}_{result.cv_y}"
    save_opes_kernel_fes_npz(result, out / f"{stem}.npz")
    if write_plots:
        plot_stem = f"model_fes_reweight_{result.cv_x}_{result.cv_y}"
        plot_opes_tps_fes_rich(
            result,
            out / f"{plot_stem}.png",
            sample_cvs=sample_cvs,
            native_cv=native_cv,
        )
        if reference_fes is not None:
            plot_opes_kernel_fes_compare(
                result,
                reference_fes,
                out / f"{plot_stem}_compare.png",
                native_cv=native_cv,
            )
    return result


def save_opes_kernel_fes_npz(result: OpesKernelFesResult, path: Path | str) -> None:
    """Persist an OpesKernelFesResult to a .npz file for later reload (e.g. by ``suite score``).

    Optional ``zed`` / ``biasfactor`` fields are stored as ``np.nan`` when ``None``;
    ``load_opes_kernel_fes_npz`` treats NaN as missing (real OPES values are never NaN).
    """
    out = Path(path)
    zed = np.nan if result.zed is None else float(result.zed)
    biasfactor = np.nan if result.biasfactor is None else float(result.biasfactor)
    np.savez_compressed(
        out,
        target_name=np.array(result.target_name),
        cv_x=np.array(result.cv_x),
        cv_y=np.array(result.cv_y),
        x_centres=result.x_centres,
        y_centres=result.y_centres,
        fes_2d_kbt=result.fes_2d_kbt,
        fes_x_kbt=result.fes_x_kbt,
        fes_y_kbt=result.fes_y_kbt,
        kbt=np.array(result.kbt),
        n_kernels=np.array(result.n_kernels),
        method=np.array(result.method),
        zed=np.array(zed),
        biasfactor=np.array(biasfactor),
    )


def load_opes_kernel_fes_npz(path: Path | str) -> OpesKernelFesResult:
    """Reload an OpesKernelFesResult previously saved by ``save_opes_kernel_fes_npz``."""
    data = np.load(Path(path))
    zed_val = float(data["zed"].item())
    zed = None if np.isnan(zed_val) else zed_val
    biasfactor_val = float(data["biasfactor"].item())
    biasfactor = None if np.isnan(biasfactor_val) else biasfactor_val
    return OpesKernelFesResult(
        target_name=str(data["target_name"].item()),
        cv_x=str(data["cv_x"].item()),
        cv_y=str(data["cv_y"].item()),
        x_centres=np.asarray(data["x_centres"]),
        y_centres=np.asarray(data["y_centres"]),
        fes_2d_kbt=np.asarray(data["fes_2d_kbt"]),
        fes_x_kbt=np.asarray(data["fes_x_kbt"]),
        fes_y_kbt=np.asarray(data["fes_y_kbt"]),
        kbt=float(data["kbt"].item()),
        n_kernels=int(data["n_kernels"].item()),
        method=str(data["method"].item()),
        zed=zed,
        biasfactor=biasfactor,
    )
