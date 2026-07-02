"""TDD tests for funnel MetaD standard-state binding free energy correction."""

from __future__ import annotations

import math

import numpy as np
import pytest

from tps_cofolding.physics.bias.opes_postprocess.funnel_binding import (
    STANDARD_VOLUME_A3,
    cylinder_volume_a3,
    rt_log_standard_state_correction,
    standard_state_dg_bind,
)


def test_cylinder_volume_plumed_masterclass_formula() -> None:
    rcyl_a, z_max_a, zcc_a = 2.0, 37.0, 18.0
    expected = math.pi * rcyl_a**2 * (z_max_a - zcc_a)
    assert cylinder_volume_a3(rcyl_a=rcyl_a, z_max_a=z_max_a, zcc_a=zcc_a) == pytest.approx(
        expected,
    )


def test_standard_state_dg_bind_mocked_fes() -> None:
    """Mocked 1-D F(s) with known bound/unbound minima plus cylinder correction."""
    s_axis = np.linspace(-0.5, 3.5, 40)
    fes = np.where(s_axis < 1.0, 0.0, 4.0) + 0.1 * np.sin(4.0 * s_axis)
    kbt = 2.4943398
    params = {
        "rcyl_a": 2.0,
        "z_max_a": 37.0,
        "zcc_a": 18.0,
        "bound_lo": -0.5,
        "bound_hi": 0.5,
        "unbound_lo": 2.5,
        "unbound_hi": 3.5,
    }
    dg = standard_state_dg_bind(fes, s_axis, funnel_params=params, kbt=kbt)
    v_cyl = cylinder_volume_a3(**{k: params[k] for k in ("rcyl_a", "z_max_a", "zcc_a")})
    bound_mask = (s_axis >= params["bound_lo"]) & (s_axis <= params["bound_hi"])
    unbound_mask = (s_axis >= params["unbound_lo"]) & (s_axis <= params["unbound_hi"])
    dg_meta_kbt = float(np.min(fes[unbound_mask]) - np.min(fes[bound_mask]))
    expected = dg_meta_kbt * kbt + rt_log_standard_state_correction(v_cyl, kbt=kbt)
    assert dg == pytest.approx(expected)


def test_standard_state_dg_bind_requires_overlapping_windows() -> None:
    fes = np.array([0.0, 1.0, 2.0])
    s_axis = np.array([0.0, 0.5, 1.0])
    params = {
        "rcyl_a": 2.0,
        "z_max_a": 10.0,
        "zcc_a": 4.0,
        "bound_lo": 5.0,
        "bound_hi": 6.0,
        "unbound_lo": 7.0,
        "unbound_hi": 8.0,
    }
    with pytest.raises(ValueError, match="bound/unbound"):
        standard_state_dg_bind(fes, s_axis, funnel_params=params, kbt=1.0)


def test_rt_log_standard_state_uses_v0_1660_a3() -> None:
    kbt = 2.5
    v_cyl = 100.0
    assert rt_log_standard_state_correction(v_cyl, kbt=kbt) == pytest.approx(
        kbt * math.log(STANDARD_VOLUME_A3 / v_cyl),
    )
