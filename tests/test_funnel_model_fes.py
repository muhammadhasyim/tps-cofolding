"""Unit tests for funnel model-FES diagnostics (OneOPES / FM protocol)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from tps_cofolding.evaluation.tps.funnel_model_fes import (
    KJ_PER_KCAL,
    STANDARD_VOLUME_NM3,
    align_and_compare,
    funnel_binding_dg_reweight,
    load_plumed_fes,
    load_reference_fes_z,
)
from tps_cofolding.paths import repo_root

ROOT = repo_root()
ONEOPES_FES_Z = ROOT / "third_party/OneOPES/Trypsin/fes_z_natcom.dat"
FM_FES = (
    ROOT
    / "third_party/plumed_studies/funnel-masterclass-22-1/data/post-processing/fes.dat"
)


def test_funnel_binding_dg_reweight_matches_hand_computation() -> None:
    """Flat unbound + rectangular bound well → closed-form ΔG."""
    kbt = 2.4943398
    rfunnel = 0.2
    bat = 0.8
    uat = 1.8
    z = np.linspace(0.2, 2.0, 181)  # dx = 0.01 nm
    dx = float(z[1] - z[0])
    assert dx == pytest.approx(0.01)

    # Bound well depth 8 kBT below unbound plateau at 0.
    well_depth_kbt = 8.0
    fes = np.zeros_like(z)
    fes[z < bat] = -well_depth_kbt

    out = funnel_binding_dg_reweight(
        fes,
        z,
        rfunnel_nm=rfunnel,
        bat_nm=bat,
        uat_nm=uat,
        kbt=kbt,
    )

    n_bound = int(np.sum(z < bat))
    log_z = math.log(n_bound) + well_depth_kbt  # logsumexp(-fes) on bound
    pref = math.pi * (1.0 / STANDARD_VOLUME_NM3) * rfunnel**2
    expected_dg_kbt = -log_z - (math.log(pref) + math.log(dx))
    expected_dg_kj = expected_dg_kbt * kbt

    assert out["dg_kbt"] == pytest.approx(expected_dg_kbt, rel=1e-12, abs=1e-12)
    assert out["dg_kj_mol"] == pytest.approx(expected_dg_kj, rel=1e-12, abs=1e-12)
    assert out["dg_kcal_mol"] == pytest.approx(expected_dg_kj / KJ_PER_KCAL, rel=1e-12)
    assert out["w_ref_kbt"] == pytest.approx(0.0, abs=1e-12)
    assert out["bound_min_kbt"] == pytest.approx(-well_depth_kbt, abs=1e-12)
    assert out["diagnostic_only"] is True
    # Favorable binding → negative ΔG.
    assert out["dg_kj_mol"] < 0.0


def test_funnel_binding_dg_prefactor_matches_oneopes_script() -> None:
    """Prefactor log(π R² / 1.66) matches funnel_FES_from_Reweighting.py."""
    rfunnel = 0.2
    expected = math.log(math.pi * (1.0 / 1.66) * rfunnel * rfunnel)
    z = np.linspace(0.2, 2.0, 301)
    fes = np.zeros_like(z)
    fes[z < 0.8] = -5.0
    out = funnel_binding_dg_reweight(
        fes,
        z,
        rfunnel_nm=rfunnel,
        bat_nm=0.8,
        uat_nm=1.8,
        kbt=2.4943398,
    )
    assert out["prefactor"] == pytest.approx(expected, rel=1e-12, abs=1e-12)


def test_funnel_binding_dg_rejects_empty_windows() -> None:
    z = np.linspace(0.0, 1.0, 50)
    fes = np.zeros_like(z)
    with pytest.raises(ValueError, match="z > uat"):
        funnel_binding_dg_reweight(
            fes, z, rfunnel_nm=0.2, bat_nm=0.5, uat_nm=2.0, kbt=2.5
        )
    with pytest.raises(ValueError, match="z < bat"):
        funnel_binding_dg_reweight(
            fes, z, rfunnel_nm=0.2, bat_nm=-1.0, uat_nm=0.5, kbt=2.5
        )


@pytest.mark.skipif(not ONEOPES_FES_Z.is_file(), reason="fes_z_natcom.dat missing")
def test_load_reference_fes_z_oneopes() -> None:
    z, f = load_reference_fes_z(ONEOPES_FES_Z)
    assert z.shape == f.shape
    assert z.size == 146
    assert float(z.min()) == pytest.approx(0.0667, abs=1e-4)
    assert float(z.max()) == pytest.approx(2.0, abs=1e-3)
    assert np.all(np.diff(z) > 0.0)
    # File is min-shifted (global min ≈ 0).
    assert float(np.min(f)) == pytest.approx(0.0, abs=0.05)
    assert float(np.min(f)) >= -1e-6


@pytest.mark.skipif(not FM_FES.is_file(), reason="FM masterclass fes.dat missing")
def test_load_plumed_fes_masterclass() -> None:
    x, free = load_plumed_fes(FM_FES)
    assert x.shape == free.shape
    assert x.size >= 1000
    assert float(x.min()) == pytest.approx(0.214296, rel=1e-5)
    assert np.all(np.isfinite(free))


def test_load_plumed_fes_parses_fields_header(tmp_path: Path) -> None:
    path = tmp_path / "toy.dat"
    path.write_text(
        "#! FIELDS d1 file.free der_d1\n"
        "#! SET min_d1 0.0\n"
        "0.0  1.0  0.0\n"
        "0.5  2.0  0.0\n"
        "1.0  3.0  0.0\n",
        encoding="utf-8",
    )
    x, free = load_plumed_fes(path)
    np.testing.assert_allclose(x, [0.0, 0.5, 1.0])
    np.testing.assert_allclose(free, [1.0, 2.0, 3.0])


def test_align_and_compare_identical_curves_zero_rmse() -> None:
    z = np.linspace(0.2, 2.0, 100)
    w = 10.0 * (z - 0.4) ** 2  # arbitrary shape
    # Add a constant offset to "reference"; unbound alignment must remove it.
    w_ref = w + 17.3
    out = align_and_compare(
        z,
        w,
        z,
        w_ref,
        unbound_lo_nm=1.5,
        unbound_hi_nm=2.0,
        bound_lo_nm=0.2,
        bound_hi_nm=0.8,
        kbt=2.4943398,
    )
    assert out["rmse_kbt"] == pytest.approx(0.0, abs=1e-10)
    assert out["mae_kbt"] == pytest.approx(0.0, abs=1e-10)
    assert out["delta_well_depth_kj"] == pytest.approx(0.0, abs=1e-10)


def test_align_and_compare_constant_offset_removed() -> None:
    z = np.linspace(0.0, 2.5, 50)
    w = np.sin(z)
    out = align_and_compare(
        z,
        w,
        z,
        w + 5.0,
        unbound_lo_nm=2.0,
        unbound_hi_nm=2.5,
        bound_lo_nm=0.0,
        bound_hi_nm=0.5,
        kbt=2.5,
    )
    assert out["shift_ref_kj"] - out["shift_model_kj"] == pytest.approx(5.0, abs=1e-10)
    assert out["rmse_kbt"] == pytest.approx(0.0, abs=1e-10)
