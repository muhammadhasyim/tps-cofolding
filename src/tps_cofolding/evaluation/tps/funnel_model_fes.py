"""Model-diagnostic funnel binding FES helpers (OneOPES / FM protocol).

Computes a 1-D binding free-energy profile along the funnel axis and the
funnel-volume standard-state correction, following the integral form used by
``third_party/OneOPES/Trypsin/*/funnel_FES_from_Reweighting.py`` and Eq. (2) of
Raniolo & Limongelli, Nat. Protocols 2020:

    K_b = (π R_cyl² / 1.66 nm³) ∫_site dz exp(-β [W(z) - W_ref])
    ΔG_b⁰ = -k_B T ln K_b

All quantities here are **model-law diagnostics** (score-tempering reweight to
``P_model``), not physical Boltzmann binding free energies.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "KJ_PER_KCAL",
    "STANDARD_VOLUME_NM3",
    "align_and_compare",
    "funnel_binding_dg_reweight",
    "load_plumed_fes",
    "load_reference_fes_z",
]

STANDARD_VOLUME_NM3 = 1.66  # 1 M ≈ 1.66 nm³ (1660 Å³)
KJ_PER_KCAL = 4.184


def funnel_binding_dg_reweight(
    fes_kbt: np.ndarray,
    z_axis_nm: np.ndarray,
    *,
    rfunnel_nm: float,
    bat_nm: float,
    uat_nm: float,
    kbt: float,
) -> dict[str, Any]:
    """Reference-faithful funnel binding ``ΔG`` from a 1-D FES in ``k_B T``.

    Mirrors ``funnel_FES_from_Reweighting.py``:

    1. Shift so the unbound plateau (``z > uat_nm``) averages to zero.
    2. Bound partition: ``Z = Σ_{z < bat} exp(-F/kBT)``, with trapezoid/grid
       spacing ``dx`` absorbed as ``log(dx)``.
    3. Prefactor ``log(π R² / 1.66)`` with ``R`` in nm.
    4. ``ΔG = -kBT ln Z - kBT (prefactor + log dx)`` (negative when binding
       is favorable relative to the unbound plateau).

    Parameters
    ----------
    fes_kbt
        1-D free energy in units of ``k_B T`` on ``z_axis_nm``.
    z_axis_nm
        Funnel-projection grid (nm), same length as ``fes_kbt``.
    rfunnel_nm
        Cylinder radius ``R_cyl`` (nm).
    bat_nm
        Bound-site upper edge: integrate ``z < bat_nm``.
    uat_nm
        Unbound plateau lower edge: ``W_ref = mean(F[z > uat_nm])``.
    kbt
        Thermal energy in kJ/mol.

    Returns
    -------
    dict
        ``dg_kj_mol``, ``dg_kcal_mol``, window diagnostics, and prefactors.
    """
    fes = np.asarray(fes_kbt, dtype=np.float64).ravel()
    z = np.asarray(z_axis_nm, dtype=np.float64).ravel()
    if fes.shape != z.shape:
        raise ValueError("fes_kbt and z_axis_nm must have the same length")
    if z.size < 2:
        raise ValueError("need at least two grid points for funnel ΔG")
    if not np.isfinite(fes).all() or not np.isfinite(z).all():
        raise ValueError("fes_kbt and z_axis_nm must be finite")
    if float(rfunnel_nm) <= 0.0:
        raise ValueError("rfunnel_nm must be positive")
    if float(kbt) <= 0.0:
        raise ValueError("kbt must be positive")

    unbound_mask = z > float(uat_nm)
    bound_mask = z < float(bat_nm)
    if not unbound_mask.any():
        raise ValueError(f"no grid points with z > uat_nm={uat_nm}")
    if not bound_mask.any():
        raise ValueError(f"no grid points with z < bat_nm={bat_nm}")

    w_ref_kbt = float(np.mean(fes[unbound_mask]))
    fes_shifted = fes - w_ref_kbt

    # Uniform grid spacing (PLUMED bins+1 convention: dx = (max-min)/(n-1)).
    dx = float(z[1] - z[0])
    if dx <= 0.0:
        raise ValueError("z_axis_nm must be strictly increasing")

    pref = math.pi * (1.0 / STANDARD_VOLUME_NM3) * float(rfunnel_nm) ** 2
    prefactor = math.log(pref)
    extrafactor = math.log(dx)

    # Bound free energy relative to unbound plateau (in kBT):
    #   A/kBT = -logsumexp(-fes_shifted[bound])
    log_z_bound = float(np.logaddexp.reduce(-fes_shifted[bound_mask]))
    dg_kbt = -log_z_bound - (prefactor + extrafactor)
    dg_kj = float(dg_kbt) * float(kbt)
    dg_kcal = dg_kj / KJ_PER_KCAL

    return {
        "dg_kj_mol": dg_kj,
        "dg_kcal_mol": dg_kcal,
        "dg_kbt": float(dg_kbt),
        "w_ref_kbt": w_ref_kbt,
        "bound_min_kbt": float(np.min(fes_shifted[bound_mask])),
        "unbound_mean_kbt": 0.0,
        "rfunnel_nm": float(rfunnel_nm),
        "bat_nm": float(bat_nm),
        "uat_nm": float(uat_nm),
        "dx_nm": dx,
        "prefactor": prefactor,
        "extrafactor": extrafactor,
        "log_z_bound": log_z_bound,
        "diagnostic_only": True,
    }


def load_reference_fes_z(path: Path | str) -> tuple[np.ndarray, np.ndarray]:
    """Load OneOPES ``fes_z_natcom.dat``-style 2-column FES (z nm, F kJ/mol)."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(p)
    arr = np.loadtxt(p, comments="#", dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 2:
        raise ValueError(f"expected 2+ columns in {p}, got shape {arr.shape}")
    z = np.asarray(arr[:, 0], dtype=np.float64)
    f = np.asarray(arr[:, 1], dtype=np.float64)
    if z.size == 0:
        raise ValueError(f"empty FES file: {p}")
    return z, f


def load_plumed_fes(path: Path | str) -> tuple[np.ndarray, np.ndarray]:
    """Load PLUMED ``sum_hills`` FES with ``#! FIELDS ... file.free`` header.

    Returns ``(x, free)`` where ``free`` is ``file.free`` (kJ/mol) and ``x`` is
    the first CV column (typically ``d1`` in nm for the FM masterclass).
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(p)

    fields: list[str] = []
    data_rows: list[list[float]] = []
    with p.open(encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith("#!"):
                if "FIELDS" in stripped:
                    # e.g. "#! FIELDS d1 file.free der_d1"
                    parts = stripped.split()
                    try:
                        idx = parts.index("FIELDS")
                    except ValueError:
                        continue
                    fields = parts[idx + 1 :]
                continue
            if stripped.startswith("#"):
                continue
            data_rows.append([float(tok) for tok in stripped.split()])

    if not data_rows:
        raise ValueError(f"no data rows in {p}")
    arr = np.asarray(data_rows, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 2:
        raise ValueError(f"expected ≥2 columns in {p}, got shape {arr.shape}")

    if fields and "file.free" in fields:
        free_col = fields.index("file.free")
    else:
        free_col = 1
    if free_col >= arr.shape[1]:
        raise ValueError(f"file.free column {free_col} out of range for {p}")
    return arr[:, 0], arr[:, free_col]


def align_and_compare(
    z_model: np.ndarray,
    w_model: np.ndarray,
    z_ref: np.ndarray,
    w_ref: np.ndarray,
    *,
    unbound_lo_nm: float,
    unbound_hi_nm: float,
    bound_lo_nm: float,
    bound_hi_nm: float,
    kbt: float,
) -> dict[str, Any]:
    """Align model/reference FES on the unbound plateau and compare.

    Both curves are shifted so the mean over
    ``[unbound_lo_nm, unbound_hi_nm]`` is zero (paper ``W(z) - W_ref``), then
    the reference is interpolated onto the model grid for RMSE/MAE in ``kBT``.
    """
    z_m = np.asarray(z_model, dtype=np.float64).ravel()
    w_m = np.asarray(w_model, dtype=np.float64).ravel()
    z_r = np.asarray(z_ref, dtype=np.float64).ravel()
    w_r = np.asarray(w_ref, dtype=np.float64).ravel()
    if z_m.shape != w_m.shape or z_r.shape != w_r.shape:
        raise ValueError("z/w array length mismatch")
    if float(kbt) <= 0.0:
        raise ValueError("kbt must be positive")

    def _plateau_shift(z: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, float]:
        mask = (z >= float(unbound_lo_nm)) & (z <= float(unbound_hi_nm))
        if not mask.any():
            raise ValueError(
                f"unbound window [{unbound_lo_nm}, {unbound_hi_nm}] "
                "does not overlap axis",
            )
        shift = float(np.mean(w[mask]))
        return w - shift, shift

    w_m_al, shift_m = _plateau_shift(z_m, w_m)
    w_r_al, shift_r = _plateau_shift(z_r, w_r)

    # Interpolate reference onto model grid within overlap.
    z_lo = max(float(z_m.min()), float(z_r.min()))
    z_hi = min(float(z_m.max()), float(z_r.max()))
    overlap = (z_m >= z_lo) & (z_m <= z_hi)
    if not overlap.any():
        raise ValueError("model and reference FES grids do not overlap")

    w_r_on_m = np.interp(z_m[overlap], z_r, w_r_al)
    w_m_on = w_m_al[overlap]
    resid_kbt = (w_m_on - w_r_on_m) / float(kbt)
    rmse_kbt = float(np.sqrt(np.mean(resid_kbt**2)))
    mae_kbt = float(np.mean(np.abs(resid_kbt)))

    def _well_depth(z: np.ndarray, w: np.ndarray) -> float:
        mask = (z >= float(bound_lo_nm)) & (z <= float(bound_hi_nm))
        if not mask.any():
            raise ValueError(
                f"bound window [{bound_lo_nm}, {bound_hi_nm}] "
                "does not overlap axis",
            )
        return float(np.min(w[mask]))

    depth_m = _well_depth(z_m, w_m_al)
    depth_r = _well_depth(z_r, w_r_al)

    return {
        "rmse_kbt": rmse_kbt,
        "mae_kbt": mae_kbt,
        "rmse_kj_mol": rmse_kbt * float(kbt),
        "mae_kj_mol": mae_kbt * float(kbt),
        "bound_well_depth_model_kj": depth_m,
        "bound_well_depth_ref_kj": depth_r,
        "delta_well_depth_kj": depth_m - depth_r,
        "shift_model_kj": shift_m,
        "shift_ref_kj": shift_r,
        "n_overlap": int(overlap.sum()),
        "z_overlap_min_nm": z_lo,
        "z_overlap_max_nm": z_hi,
        "w_model_aligned_kj": w_m_al,
        "w_ref_aligned_on_model_kj": np.interp(z_m, z_r, w_r_al),
        "diagnostic_only": True,
    }
