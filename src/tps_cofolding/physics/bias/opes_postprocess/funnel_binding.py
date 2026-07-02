"""Standard-state binding free energy corrections for funnel and sphere restraints.

Shared volume constants follow PLUMED masterclass 22.1 (funnel) and the
VMetaD tutorial (spherical restraint): ``C0 = (1660 Å^3)^-1``.
"""

from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np

STANDARD_VOLUME_A3 = 1660.0

__all__ = [
    "STANDARD_VOLUME_A3",
    "cylinder_volume_a3",
    "rt_log_standard_state_correction",
    "sphere_volume_a3",
    "standard_state_dg_bind",
    "standard_state_dg_sphere",
]


def rt_log_standard_state_correction(v_effective_a3: float, *, kbt: float) -> float:
    """Return ``RT * log(V0 / V_effective)`` in the same energy units as ``kbt``."""
    v_eff = float(v_effective_a3)
    if v_eff <= 0.0:
        raise ValueError("effective sampling volume must be positive")
    return float(kbt) * math.log(STANDARD_VOLUME_A3 / v_eff)


def sphere_volume_a3(rho_s_a: float) -> float:
    """Volume of a sphere with radius ``rho_s_a`` (Å)."""
    r = float(rho_s_a)
    return (4.0 / 3.0) * math.pi * r**3


def cylinder_volume_a3(*, rcyl_a: float, z_max_a: float, zcc_a: float) -> float:
    """Effective funnel cylinder volume ``pi * RCYL^2 * (Z_max - ZCC)`` (Å^3)."""
    height = float(z_max_a) - float(zcc_a)
    if height <= 0.0:
        raise ValueError("cylinder height (z_max - zcc) must be positive")
    return math.pi * float(rcyl_a) ** 2 * height


def standard_state_dg_sphere(
    dg_metad: float,
    *,
    rho_s_a: float,
    v_host_a3: float,
    kbt: float,
) -> float:
    """Apply spherical-restraint standard-state correction (VMetaD tutorial).

    ``dG0 = dG_meta + RT * log(V0 / (V_sphere - V_host))``
    """
    v_sphere = sphere_volume_a3(rho_s_a)
    v_eff = v_sphere - float(v_host_a3)
    if v_eff <= 0.0:
        raise ValueError("V_sphere - V_host must be positive")
    return float(dg_metad) + rt_log_standard_state_correction(v_eff, kbt=kbt)


def standard_state_dg_bind(
    fes_1d_kbt: np.ndarray,
    s_axis: np.ndarray,
    *,
    funnel_params: Mapping[str, Any],
    kbt: float,
) -> float:
    """Binding ``dG0`` from a 1-D funnel-projection FES plus cylinder volume correction."""
    fes = np.asarray(fes_1d_kbt, dtype=np.float64).ravel()
    axis = np.asarray(s_axis, dtype=np.float64).ravel()
    if fes.shape != axis.shape:
        raise ValueError("fes_1d and s_axis must have the same length")

    bound_lo = float(funnel_params.get("bound_lo", 0.0))
    bound_hi = float(funnel_params["bound_hi"])
    unbound_lo = float(funnel_params["unbound_lo"])
    unbound_hi = float(funnel_params["unbound_hi"])

    bound_mask = (axis >= bound_lo) & (axis <= bound_hi)
    unbound_mask = (axis >= unbound_lo) & (axis <= unbound_hi)
    if not bound_mask.any() or not unbound_mask.any():
        raise ValueError("bound/unbound windows do not overlap FES axis")

    dg_meta_kbt = float(np.min(fes[unbound_mask]) - np.min(fes[bound_mask]))
    v_cyl = cylinder_volume_a3(
        rcyl_a=float(funnel_params["rcyl_a"]),
        z_max_a=float(funnel_params["z_max_a"]),
        zcc_a=float(funnel_params["zcc_a"]),
    )
    return dg_meta_kbt * float(kbt) + rt_log_standard_state_correction(v_cyl, kbt=kbt)
