"""TDD tests for VMetaD / funnel standard-state binding free energy corrections."""

from __future__ import annotations

import math

import numpy as np
import pytest

from tps_cofolding.physics.bias.opes_postprocess.funnel_binding import (
    STANDARD_VOLUME_A3,
    cylinder_volume_a3,
    rt_log_standard_state_correction,
    sphere_volume_a3,
    standard_state_dg_bind,
    standard_state_dg_sphere,
)


def test_sphere_volume_matches_analytic() -> None:
    rho_a = 3.5
    expected = (4.0 / 3.0) * math.pi * rho_a**3
    assert sphere_volume_a3(rho_a) == pytest.approx(expected)


def test_cylinder_volume_matches_analytic() -> None:
    v = cylinder_volume_a3(rcyl_a=2.0, z_max_a=10.0, zcc_a=4.0)
    assert v == pytest.approx(math.pi * 2.0**2 * 6.0)


def test_standard_state_dg_sphere_adds_volume_term() -> None:
    rho_s_a = 3.5
    v_host_a3 = 50.0
    kbt = 2.4943398
    dg_metad = -5.0
    v_sphere = sphere_volume_a3(rho_s_a)
    expected = dg_metad + kbt * math.log(STANDARD_VOLUME_A3 / (v_sphere - v_host_a3))
    out = standard_state_dg_sphere(
        dg_metad,
        rho_s_a=rho_s_a,
        v_host_a3=v_host_a3,
        kbt=kbt,
    )
    assert out == pytest.approx(expected)


def test_standard_state_dg_bind_cylinder_correction() -> None:
    fes = np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float64)
    s_axis = np.linspace(0.0, 1.0, 4)
    kbt = 2.4943398
    params = {
        "rcyl_a": 2.0,
        "z_max_a": 10.0,
        "zcc_a": 4.0,
        "bound_lo": 0.0,
        "bound_hi": 0.2,
        "unbound_lo": 0.8,
        "unbound_hi": 1.0,
    }
    dg = standard_state_dg_bind(fes, s_axis, funnel_params=params, kbt=kbt)
    v_cyl = cylinder_volume_a3(rcyl_a=2.0, z_max_a=10.0, zcc_a=4.0)
    dg_meta_kbt = 3.0 - 0.0
    assert dg == pytest.approx(dg_meta_kbt * kbt + rt_log_standard_state_correction(v_cyl, kbt=kbt))


def test_rt_log_standard_state_correction_raises_on_nonpositive_volume() -> None:
    with pytest.raises(ValueError, match="positive"):
        rt_log_standard_state_correction(0.0, kbt=1.0)
