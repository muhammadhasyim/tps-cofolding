"""Axis resolution for scripts/plot_shoot_edm_four_fes.py."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

_REPO = Path(__file__).resolve().parents[2]
_SCRIPT = _REPO / "scripts" / "plot_shoot_edm_four_fes.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("plot_shoot_edm_four_fes", _SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def mod():
    return _load_module()


def test_resolve_spec_uses_first_two_dump_cvs_and_grid_edges(mod):
    dump = {
        "dump_cvs": ["rmsd_to_apo", "rg", "rmsd_to_holo"],
        "grid0": [0.015625, 0.046875, 0.078125],
        "grid1": [1.521875, 1.565625, 1.609375],
        "sigma": [0.15, 0.08],
        "burnin_fraction": 0.4,
    }
    spec = mod.resolve_four_fes_spec(dump)
    assert spec.cv_x == "rmsd_to_apo"
    assert spec.cv_y == "rg"
    assert spec.ix == 0
    assert spec.iy == 1
    assert spec.grid_x == pytest.approx((0.0, 0.09375))
    assert spec.grid_y == pytest.approx((1.5, 1.63125))
    assert spec.sigma_1d == pytest.approx(0.15)
    assert spec.sigma_2d == pytest.approx((0.15, 0.08))
    assert spec.burnin == pytest.approx(0.4)


def test_resolve_spec_rejects_short_dump_cvs(mod):
    with pytest.raises(ValueError, match="dump_cvs"):
        mod.resolve_four_fes_spec({"dump_cvs": ["only_one"], "grid0": [0.0, 1.0], "grid1": [0.0, 1.0]})


def test_cell_title_uses_system_and_config(mod):
    run_dir = Path("/tmp/shoot_edm_class_ladder/kinase/steer")
    assert mod.cell_title(run_dir) == "kinase/steer"


def test_grid_bounds_from_centers_even_spacing(mod):
    lo, hi = mod.grid_bounds_from_centers(np.array([2.5203125, 2.5609375, 2.6015625]))
    assert lo == pytest.approx(2.5)
    assert hi == pytest.approx(2.621875)


def test_snis_is_cross_rung_opes_global(mod):
    assert mod.SNIS_POLICY == "opes_global"
    assert mod.SNIS_LABEL == "SNIS (opes_global)"


def test_bias_scale_by_replica_from_ladder(mod):
    dump = {
        "replica_ladder": [
            {"replica_idx": 0, "bias_scale": 1.0},
            {"replica_idx": 2, "bias_scale": 1.6},
        ],
    }
    assert mod.bias_scale_by_replica(dump) == {0: 1.0, 2: 1.6}


def test_bias_scale_by_replica_defaults_empty_ladder(mod):
    assert mod.bias_scale_by_replica({}) == {}


def test_fes_scale_max_uses_finite_peak(mod):
    values = np.array([0.0, 12.5, np.inf, np.nan, 41.0], dtype=np.float64)
    assert mod.fes_scale_max(values) == pytest.approx(41.0)


def test_fes_scale_max_empty_is_none(mod):
    assert mod.fes_scale_max(np.array([np.nan, np.inf])) is None


def test_fes_display_uses_50_kbt_and_finer_grid(mod):
    assert mod.FES_VMAX_KBT == pytest.approx(50.0)
    assert mod.N_BINS_2D >= 80
    assert mod.N_BINS_KERNEL_2D >= 160


def test_fes_contour_levels_span_vmax(mod):
    levels = mod.fes_contour_levels()
    assert levels[0] == pytest.approx(0.0)
    assert levels[-1] == pytest.approx(50.0)
    assert np.all(np.diff(levels) == pytest.approx(2.0))


def test_fes_contour_levels_sub_step_vmax_has_two_levels(mod):
    """Near-flat STATE (vmax < step) must still yield >=2 filled-contour levels."""
    levels = mod.fes_contour_levels(vmax=0.69, step=2.0)
    assert levels.size >= 2
    assert levels[0] == pytest.approx(0.0)
    assert levels[-1] >= 0.69


def test_keep_replicas_upto_drops_hot_rungs(mod):
    class _Row:
        def __init__(self, replica_idx: int) -> None:
            self.replica_idx = replica_idx

    kept = mod.keep_replicas_upto([_Row(0), _Row(1), _Row(2), _Row(1)], max_idx=1)
    assert [row.replica_idx for row in kept] == [0, 1, 1]


def test_filter_replica_ladder_keeps_r0_r1(mod):
    ladder = [{"replica_idx": i, "gamma": 1.0 - 0.01 * i} for i in range(5)]
    assert [row["replica_idx"] for row in mod.filter_replica_ladder(ladder, 1)] == [0, 1]


def test_combine_state_fes_keeps_both_wells(mod):
    well_a = np.array([[0.0, 12.0], [12.0, 12.0]], dtype=np.float64)
    well_b = np.array([[12.0, 12.0], [12.0, 0.0]], dtype=np.float64)
    combined = mod.combine_state_fes_kbt([well_a, well_b])
    assert combined[0, 0] == pytest.approx(0.0, abs=1e-9)
    assert combined[1, 1] == pytest.approx(0.0, abs=1e-9)
    assert combined[0, 1] > 5.0


def test_fes_subdir_r0r1(mod):
    assert mod.fes_subdir(replica_idx_max=None) == "fes_four"
    assert mod.fes_subdir(replica_idx_max=1) == "fes_four_r0r1"


def test_axis_bounds_expand_to_sample_span(mod):
    lo, hi = mod.axis_bounds_from_values(
        np.array([0.8, 7.4, 2.1]),
        pad_frac=0.1,
        min_pad=0.0,
        fallback=(0.0, 2.5),
    )
    assert lo == pytest.approx(0.8 - 0.66)
    assert hi == pytest.approx(7.4 + 0.66)


def test_axis_bounds_fallback_when_empty(mod):
    lo, hi = mod.axis_bounds_from_values(
        np.array([np.nan, np.inf]),
        fallback=(0.0, 5.0),
    )
    assert (lo, hi) == pytest.approx((0.0, 5.0))


def test_fit_spec_to_points_covers_samples_and_pads_sigma(mod):
    dump = {
        "dump_cvs": ["ligand_rmsd", "ligand_contacts"],
        "grid0": [0.125, 0.375, 0.625, 2.375],
        "grid1": [5.0, 15.0, 25.0, 155.0],
        "sigma": [0.15, 5.0],
        "burnin_fraction": 0.4,
    }
    spec = mod.resolve_four_fes_spec(dump)
    points = np.array([[0.6, 10.0], [7.4, 450.0]], dtype=np.float64)
    fitted = mod.fit_spec_to_points(spec, points, pad_frac=0.08)
    span_x = 7.4 - 0.6
    span_y = 450.0 - 10.0
    pad_x = max(0.08 * span_x, 0.5 * 0.15)
    pad_y = max(0.08 * span_y, 0.5 * 5.0)
    assert fitted.grid_x == pytest.approx((0.6 - pad_x, 7.4 + pad_x))
    assert fitted.grid_y == pytest.approx((10.0 - pad_y, 450.0 + pad_y))
    assert fitted.grid_x[1] > spec.grid_x[1]
    assert fitted.grid_y[1] > spec.grid_y[1]


def test_rmsd_basin_occupancy_uses_blog_angstrom_gates_on_nm_samples(mod):
    # OneOPES dumps store ligand_rmsd in nm. Blog B0 is < 0.2 Å; B1/B2 is 0.3–0.8 Å.
    rmsd_nm = np.array([0.007, 0.035, 0.075, 0.110, 1.14], dtype=np.float64)
    occ = mod.rmsd_basin_occupancy(rmsd_nm)
    assert occ["n"] == 5
    assert occ["frac_b0"] == pytest.approx(0.2)
    assert occ["frac_b12"] == pytest.approx(0.4)
    assert occ["occupied_b0"] is True
    assert occ["occupied_b12"] is True
    assert occ["gate_passed"] is True
    assert occ["min_rmsd_a"] == pytest.approx(0.07)
    assert occ["median_rmsd_a"] == pytest.approx(0.75)


def test_rmsd_basin_occupancy_fails_when_native_pose_missing(mod):
    rmsd_nm = np.array([0.091, 0.114, 1.14], dtype=np.float64)
    occ = mod.rmsd_basin_occupancy(rmsd_nm)
    assert occ["occupied_b0"] is False
    assert occ["occupied_b12"] is False
    assert occ["gate_passed"] is False
    assert occ["min_rmsd_a"] == pytest.approx(0.91)


def _unimodal_cloud(n: int = 400, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    cv = rng.normal(0.55, 0.04, size=n)
    log_w = np.zeros(n, dtype=np.float64)
    return cv, log_w


def test_mbar_histogram_fes_has_one_well_at_the_mode(mod):
    cv, log_w = _unimodal_cloud()
    x, fes = mod.weighted_fes_histogram_1d(
        cv, log_w, grid_min=0.25, grid_max=0.95, n_bins=40,
    )
    assert np.isfinite(fes).sum() >= 8
    assert x[int(np.nanargmin(fes))] == pytest.approx(0.55, abs=0.08)
    assert float(np.nanmin(fes)) == pytest.approx(0.0, abs=1e-9)


def test_mbar_scott_kde_is_smoother_than_tiny_plumed_sigma(mod):
    cv, log_w = _unimodal_cloud()
    _x_k, fes_kde = mod.weighted_fes_kde_1d(
        cv, log_w, grid_min=0.25, grid_max=0.95, n_bins=80,
    )
    _x_p, fes_plumed = mod.weighted_fes_plumed_kde_1d(
        cv, log_w, grid_min=0.25, grid_max=0.95, n_bins=80, sigma=0.003,
    )
    kde_rough = float(np.nanmean(np.abs(np.diff(fes_kde, n=2))))
    plumed_rough = float(np.nanmean(np.abs(np.diff(fes_plumed, n=2))))
    assert kde_rough < 0.5 * plumed_rough


def test_mbar_spline_fes_is_smoother_than_histogram(mod):
    cv, log_w = _unimodal_cloud()
    _xh, fes_h = mod.weighted_fes_histogram_1d(
        cv, log_w, grid_min=0.25, grid_max=0.95, n_bins=40,
    )
    xs, fes_s = mod.weighted_fes_spline_1d(
        cv, log_w, grid_min=0.25, grid_max=0.95, n_bins=40,
    )
    hist_rough = float(np.nanmean(np.abs(np.diff(fes_h[np.isfinite(fes_h)], n=2))))
    spline_rough = float(np.nanmean(np.abs(np.diff(fes_s[np.isfinite(fes_s)], n=2))))
    assert spline_rough < hist_rough
    assert xs[int(np.nanargmin(fes_s))] == pytest.approx(0.55, abs=0.08)


def test_panel_vmax_follows_that_surface(mod):
    bowl = np.array([[0.0, 4.0], [4.0, 12.0]], dtype=np.float64)
    assert mod.panel_vmax(bowl) == pytest.approx(12.0)
    needles = np.linspace(0.0, 80.0, 20)
    assert mod.panel_vmax(needles) == pytest.approx(mod.FES_VMAX_KBT)


def test_state_kernel_overlay_is_off(mod):
    assert mod.OVERLAY_STATE_KERNELS is False


def test_warns_when_dump_sigma_is_narrower_than_a_bin(mod):
    dump = {
        "dump_cvs": ["ligand_rmsd", "ligand_pocket_dist"],
        "grid0": [0.125, 0.375, 0.625],
        "grid1": [0.125, 0.375, 0.625],
        "sigma": [0.003, 0.003],
        "burnin_fraction": 0.4,
    }
    spec = mod.resolve_four_fes_spec(dump)
    warnings = mod.sample_density_warnings(spec, n_bins=80)
    assert any("narrower than one grid bin" in msg for msg in warnings)


def test_sample_density_names_are_plumed_histogram_scott(mod):
    assert mod.SAMPLE_DENSITIES == ("plumed", "histogram", "scott")


def test_block_average_summary_converts_kj_to_kbt(mod):
    kbt = 2.4943398
    summary = mod.block_average_summary_from_fes(
        {
            "n_blocks": 5,
            "block_effective_sample_size": 4.0,
            "fes_block_err_kj_mol": [kbt, 2.0 * kbt, 3.0 * kbt],
        },
        kbt=kbt,
    )
    assert summary["n_blocks"] == 5
    assert summary["block_err_median_kbt"] == pytest.approx(2.0)
    assert summary["block_err_max_kbt"] == pytest.approx(3.0)


def test_plot_1d_overlay_draws_all_curves_on_one_axes(mod, tmp_path):
    dump = {
        "dump_cvs": ["ligand_rmsd", "ligand_pocket_dist"],
        "grid0": [0.25, 0.5, 0.75],
        "grid1": [0.05, 0.10, 0.15],
        "sigma": [0.003, 0.003],
        "burnin_fraction": 0.4,
    }
    spec = mod.resolve_four_fes_spec(dump)
    x = np.linspace(0.3, 0.8, 8)
    surfaces = {
        "MBAR histogram": {"grid_cv": x, "fes_kbt": (x - 0.55) ** 2},
        "MBAR Scott KDE": {"grid_cv": x, "fes_kbt": 0.8 * (x - 0.55) ** 2},
        "MBAR spline": {"grid_cv": x, "fes_kbt": 1.1 * (x - 0.55) ** 2},
        "STATE kernels": {"grid_cv": x, "fes_kbt": 0.6 * (x - 0.55) ** 2},
    }
    out = tmp_path / "overlay.png"
    fig = mod._plot_1d_overlay(surfaces, out, "overlay test", spec)
    assert out.is_file()
    assert len(fig.axes) == 1
    labels = [
        line.get_label()
        for line in fig.axes[0].lines
        if not str(line.get_label()).startswith("_")
    ]
    assert labels == list(surfaces)
