"""Axis resolution for scripts/plot_shoot_edm_four_fes.py."""

from __future__ import annotations

import importlib.util
import sys
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch

from tps_cofolding.evaluation.tps.deposit_journal import DepositRecord
from tps_cofolding.evaluation.tps.oneopes_fes import ReplicaCVSample
from tps_cofolding.physics.bias.opes_gpu import TorchOPESBias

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


def test_iter_cv_pairs_lists_every_unordered_pair(mod):
    names = ["ligand_rmsd", "ligand_pocket_dist", "ligand_contacts", "rmsd_to_bound"]
    pairs = mod.iter_cv_pairs(names)
    assert len(pairs) == 6
    assert ("ligand_rmsd", "ligand_contacts") in pairs
    assert ("ligand_contacts", "ligand_rmsd") not in pairs


def test_resolve_spec_can_select_nondefault_cv_pair(mod):
    dump = {
        "dump_cvs": [
            "ligand_rmsd",
            "ligand_pocket_dist",
            "ligand_contacts",
            "ligand_theta",
        ],
        "grid0": [0.0, 1.0, 2.0],
        "grid1": [0.0, 1.0, 2.0],
        "sigma": [0.02, 0.02],
        "burnin_fraction": 0.4,
    }
    sample_cv = np.array(
        [[0.4, 0.1, 20.0, 1.2], [0.5, 0.2, 80.0, 2.4]],
        dtype=np.float64,
    )
    spec = mod.resolve_four_fes_spec(
        dump, cv_x="ligand_contacts", cv_y="ligand_theta", sample_cv=sample_cv,
    )
    assert spec.cv_x == "ligand_contacts"
    assert spec.cv_y == "ligand_theta"
    assert spec.ix == 2
    assert spec.iy == 3
    assert spec.grid_x[0] < 20.0
    assert spec.grid_x[1] > 80.0
    assert spec.sigma_2d[0] == pytest.approx(mod.CV_SIGMA_DEFAULTS["ligand_contacts"])
    assert spec.sigma_2d[1] == pytest.approx(mod.CV_SIGMA_DEFAULTS["ligand_theta"])


def test_balanced_window_only_for_length_cv_pair(mod):
    length = replace(
        mod.resolve_four_fes_spec(
            {
                "dump_cvs": ["ligand_rmsd", "ligand_pocket_dist"],
                "grid0": [0.0, 1.0, 2.0],
                "grid1": [0.0, 1.0, 2.0],
                "sigma": [0.02, 0.02],
            },
        ),
    )
    mixed = replace(length, cv_x="ligand_rmsd", cv_y="ligand_contacts")
    assert mod.spec_uses_balanced_window(length) is True
    assert mod.spec_uses_balanced_window(mixed) is False


def test_fes_subdir_nests_nondefault_cv_pair(mod):
    assert (
        mod.fes_subdir(
            fit_axes_from="balanced",
            cv_x="ligand_rmsd",
            cv_y="ligand_contacts",
        )
        == "fes_four_balanced/cvpairs/ligand_rmsd__ligand_contacts"
    )
    assert (
        mod.fes_subdir(
            fit_axes_from="balanced",
            cv_x="ligand_rmsd",
            cv_y="ligand_pocket_dist",
            default_cv_pair=("ligand_rmsd", "ligand_pocket_dist"),
        )
        == "fes_four_balanced"
    )


def test_project_deposit_records_keeps_selected_cv_pair(mod):
    rec = DepositRecord(
        cv=(0.5, 0.1, 40.0, 1.2),
        sigma=(0.02, 0.02),
        mc_step=1,
        replica_idx=0,
        walker_idx=0,
        path_eps_quadratic=None,
        path_score_linear=None,
        path_score_quadratic=None,
        path_noise_dof=None,
        explore_bias_kbt=0.0,
        bias_scale=1.0,
        score_scale=1.0,
        noise_scale=1.0,
        height_scale_live=None,
        log_path_weight=0.0,
    )
    spec = replace(
        mod.resolve_four_fes_spec(
            {
                "dump_cvs": ["ligand_rmsd", "ligand_pocket_dist", "ligand_contacts", "ligand_theta"],
                "grid0": [0.0, 1.0, 2.0],
                "grid1": [0.0, 1.0, 2.0],
                "sigma": [0.02, 0.02],
            },
        ),
        cv_x="ligand_contacts",
        cv_y="ligand_theta",
        ix=2,
        iy=3,
        sigma_2d=(8.0, 0.15),
    )
    projected = mod.project_deposit_records_to_spec([rec], spec)
    assert projected[0].cv == pytest.approx((40.0, 1.2))
    assert projected[0].sigma == pytest.approx((8.0, 0.15))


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


def test_fes_display_uses_1000_kbt_and_finer_grid(mod):
    assert mod.FES_VMAX_KBT == pytest.approx(1000.0)
    assert mod.N_BINS_2D >= 80
    assert mod.N_BINS_KERNEL_2D >= 160


def test_fes_contour_levels_span_vmax(mod):
    levels = mod.fes_contour_levels()
    assert levels[0] == pytest.approx(0.0)
    assert levels[-1] == pytest.approx(1000.0)
    assert np.all(np.diff(levels) == pytest.approx(5.0))


def test_fes_contour_levels_two_kbt_step(mod):
    levels = mod.fes_contour_levels(vmax=50.0, step=2.0)
    assert levels[0] == pytest.approx(0.0)
    assert levels[-1] == pytest.approx(50.0)
    assert np.all(np.diff(levels) == pytest.approx(2.0))


def test_softmax_log_weights_zeros_nonfinite(mod):
    weights = mod.softmax_log_weights(np.array([0.0, -np.inf, np.nan, 0.0]))
    assert weights[1] == pytest.approx(0.0)
    assert weights[2] == pytest.approx(0.0)
    assert weights[0] == pytest.approx(0.5)
    assert weights[3] == pytest.approx(0.5)
    assert weights.sum() == pytest.approx(1.0)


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


def test_state_bank_groups_always_shared_group0(mod):
    assert mod.state_bank_groups(replica_idx_max=None) == [0]
    assert mod.state_bank_groups(replica_idx_max=1) == [0]
    assert mod.state_bank_groups(replica_idx_max=99) == [0]


def test_significant_kernel_xy_drops_pathweight_dust(mod):
    assert mod.STATE_KERNEL_HEIGHT_RELMIN == pytest.approx(1.0e-8)
    xy = np.array([[0.50, 0.08], [0.62, 0.11], [6.20, 3.80]], dtype=np.float64)
    heights = np.array([45.0, 12.0, 6.0e-12], dtype=np.float64)
    kept = mod.significant_kernel_xy(xy, heights)
    assert kept.shape == (2, 2)
    assert float(np.max(kept[:, 0])) < 1.0


def test_snis_kernel_fes_uses_all_replicas_and_global_norm(mod):
    dump = {
        "dump_cvs": ["ligand_rmsd", "ligand_pocket_dist"],
        "grid0": [0.4, 1.2, 2.0],
        "grid1": [0.2, 0.6, 1.0],
        "sigma": [0.08, 0.08],
        "burnin_fraction": 0.0,
        "tempering_mode": "mw",
        "replica_ladder": [
            {"replica_idx": 0, "bias_scale": 1.0},
            {"replica_idx": 50, "bias_scale": 1.0},
        ],
    }
    spec = replace(mod.resolve_four_fes_spec(dump), n_bins_kernel_2d=40, burnin=0.0)
    rows = [
        ReplicaCVSample(
            replica_idx=0,
            mc_step=10,
            cv=(0.50, 0.10),
            explore_bias_kbt=0.0,
            log_path_weight=0.0,
            tempering_mode="mw",
            replica_score_scale=1.0,
        ),
        ReplicaCVSample(
            replica_idx=50,
            mc_step=10,
            cv=(2.00, 1.00),
            explore_bias_kbt=0.0,
            log_path_weight=20.0,
            tempering_mode="mw",
            replica_score_scale=1.0,
        ),
    ]
    x, y, fes, cv, log_w = mod.snis_reweight_fes_2d(rows, spec, dump=dump)
    assert cv.shape[0] == 2
    assert int(np.isfinite(log_w).sum()) == 2
    iy, ix = np.unravel_index(int(np.nanargmin(fes)), fes.shape)
    assert x[ix] == pytest.approx(2.00, abs=0.35)
    assert y[iy] == pytest.approx(1.00, abs=0.25)


def test_split_plot_specs_state_covers_kernels_hist_stays_on_samples(mod):
    dump = {
        "dump_cvs": ["ligand_rmsd", "ligand_pocket_dist"],
        "grid0": [0.25, 0.55, 0.85],
        "grid1": [0.04, 0.10, 0.16],
        "sigma": [0.05, 0.02],
        "burnin_fraction": 0.4,
    }
    spec = mod.resolve_four_fes_spec(dump)
    samples = np.array([[0.50, 0.08], [0.62, 0.11]], dtype=np.float64)
    kernels = np.array([[0.50, 0.08], [6.20, 3.80]], dtype=np.float64)
    spec_hist, spec_state = mod.split_plot_specs(spec, samples, kernels)
    assert spec_hist.grid_x[1] < 1.5
    assert spec_state.grid_x[1] > 5.5
    assert spec_state.grid_y[1] > 3.0


def test_plot_2d_panel_state_keeps_kernel_limits(mod, tmp_path):
    dump = {
        "dump_cvs": ["ligand_rmsd", "ligand_pocket_dist"],
        "grid0": [0.25, 0.55, 0.85],
        "grid1": [0.04, 0.10, 0.16],
        "sigma": [0.05, 0.02],
        "burnin_fraction": 0.4,
    }
    spec = mod.resolve_four_fes_spec(dump)
    x = np.linspace(0.3, 0.8, 4)
    y = np.linspace(0.05, 0.15, 3)
    fes = np.zeros((3, 4), dtype=np.float64)
    xs = np.linspace(0.0, 7.0, 5)
    ys = np.linspace(0.0, 4.0, 4)
    fes_s = np.zeros((4, 5), dtype=np.float64)
    xy = np.array([[0.5, 0.1]], dtype=np.float64)
    out = tmp_path / "four.png"
    fig = mod._plot_2d_panel(
        [
            ("all-rung normalized", x, y, fes, xy, "samples"),
            (mod.SNIS_LABEL, x, y, fes, xy, "samples"),
            ("STATE kernels", xs, ys, fes_s, xy, "kernels"),
            ("MBAR histogram", x, y, fes, xy, "samples"),
        ],
        out,
        "limits test",
        spec,
        limits_by_label={"STATE kernels": ((0.0, 7.0), (0.0, 4.0))},
        share_axes=False,
    )
    assert out.is_file()
    axes = fig.axes
    state_ax = next(ax for ax in axes if ax.get_title().startswith("STATE kernels"))
    assert state_ax.get_xlim()[1] > 6.0
    hist_ax = next(ax for ax in axes if ax.get_title().startswith("all-rung"))
    assert hist_ax.get_xlim()[1] < 1.5


def test_fes_surface_uses_viridis(mod):
    assert mod.FES_CMAP == "viridis"
    src = Path(mod.__file__).read_text(encoding="utf-8")
    assert src.count("cmap=FES_CMAP") >= 3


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
    assert mod.fes_subdir(replica_idx_max=None, fit_axes_from="all") == "fes_four_full"
    assert mod.fes_subdir(replica_idx_max=1, fit_axes_from="all") == "fes_four_r0r1_full"
    assert mod.fes_subdir(replica_idx_max=None, fit_axes_from="balanced") == "fes_four_balanced"
    assert mod.fes_subdir(replica_idx_max=1, fit_axes_from="balanced") == "fes_four_r0r1_balanced"


def test_clip_spec_to_balanced_window(mod):
    dump = {
        "dump_cvs": ["ligand_rmsd", "ligand_pocket_dist"],
        "grid0": [0.125, 0.375, 0.625, 2.375],
        "grid1": [5.0, 15.0, 25.0, 155.0],
        "sigma": [0.02, 0.02],
        "burnin_fraction": 0.4,
    }
    spec = mod.resolve_four_fes_spec(dump)
    clipped = mod.clip_spec_to_balanced_window(spec)
    assert clipped.grid_x == pytest.approx((0.0, 2.0))
    assert clipped.grid_y == pytest.approx((0.0, 2.0))
    assert spec.grid_x[1] != pytest.approx(2.0)


def test_balanced_plot_limits_crop_to_vmax_primary_basin(mod):
    x = np.linspace(0.0, 2.0, 5)
    y = np.linspace(0.0, 2.0, 5)
    xx, yy = np.meshgrid(x, y, indexing="xy")
    well = (xx - 0.55) ** 2 + (yy - 0.15) ** 2
    near = np.where(well <= 0.04, well * 100.0, 200.0)
    far = np.full_like(well, 200.0)
    panels = [
        ("a", x, y, near, np.zeros((0, 2))),
        ("b", x, y, far, np.zeros((0, 2))),
    ]
    grid_x, grid_y = mod.balanced_plot_limits(panels, vmax=50.0, pad_frac=0.0)
    assert grid_x[1] < 1.5
    assert grid_y[1] < 1.5
    assert grid_x[0] >= 0.0
    assert grid_y[0] >= 0.0


def test_balanced_plot_limits_keep_contact_span_outside_nm_box(mod):
    x = np.linspace(0.0, 1.2, 5)
    y = np.linspace(40.0, 220.0, 7)
    xx, yy = np.meshgrid(x, y, indexing="xy")
    fes = ((xx - 0.5) ** 2) * 20.0 + ((yy - 160.0) / 20.0) ** 2 * 20.0
    panels = [("snis", x, y, fes, np.zeros((0, 2)))]
    grid_x, grid_y = mod.balanced_plot_limits(
        panels,
        vmax=50.0,
        pad_frac=0.0,
        window_x=mod.cv_axis_window("ligand_rmsd"),
        window_y=mod.cv_axis_window("ligand_contacts"),
    )
    assert grid_x[0] >= 0.0
    assert grid_x[1] <= 2.0
    assert grid_y[0] > 2.0
    assert grid_y[1] > 100.0


def test_fit_axes_cli_accepts_balanced(mod):
    args = mod.build_parser().parse_args(["--fit-axes", "balanced", "some/run"])
    assert args.fit_axes == "balanced"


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


def _unimodal_cloud_2d(n: int = 400, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    xy = np.column_stack(
        [
            rng.normal(0.55, 0.04, size=n),
            rng.normal(0.10, 0.015, size=n),
        ]
    )
    return xy, np.zeros(n, dtype=np.float64)


def test_mbar_histogram_fes_has_one_well_at_the_mode(mod):
    cv, log_w = _unimodal_cloud()
    x, fes = mod.weighted_fes_histogram_1d(
        cv, log_w, grid_min=0.25, grid_max=0.95, n_bins=40,
    )
    assert np.isfinite(fes).sum() >= 8
    assert x[int(np.nanargmin(fes))] == pytest.approx(0.55, abs=0.08)
    assert float(np.nanmin(fes)) == pytest.approx(0.0, abs=1e-9)


def test_adaptive_histogram_n_bins_tracks_ess_and_stays_coarse(mod):
    rng = np.random.default_rng(0)
    values = rng.normal(0.55, 0.05, size=2000)
    n_equal = mod.adaptive_histogram_n_bins(
        values, np.ones(values.size), lo=0.25, hi=0.85,
    )
    peaked = np.ones(values.size)
    peaked[0] = 1.0e6
    n_peaked = mod.adaptive_histogram_n_bins(
        values, peaked, lo=0.25, hi=0.85,
    )
    assert mod.HIST_N_BINS_MIN <= n_peaked <= n_equal <= mod.HIST_N_BINS_MAX
    assert n_equal < 80


def test_shared_adaptive_histogram_mesh_uses_unweighted_scott(mod):
    xy, _log_w = _unimodal_cloud_2d(n=600)
    dump = {
        "dump_cvs": ["ligand_rmsd", "ligand_pocket_dist"],
        "grid0": [0.25, 0.55, 0.85],
        "grid1": [0.04, 0.10, 0.16],
        "sigma": [0.05, 0.02],
        "burnin_fraction": 0.4,
    }
    spec = mod.resolve_four_fes_spec(dump)
    n_x, n_y, x_edges, y_edges = mod.shared_adaptive_histogram_mesh(xy, spec)
    n_x_eq = mod.adaptive_histogram_n_bins(
        xy[:, 0], np.ones(xy.shape[0]), lo=spec.grid_x[0], hi=spec.grid_x[1],
    )
    peaked = np.ones(xy.shape[0])
    peaked[0] = 1.0e6
    n_x_peaked = mod.adaptive_histogram_n_bins(
        xy[:, 0], peaked, lo=spec.grid_x[0], hi=spec.grid_x[1],
    )
    assert n_x == n_x_eq
    assert n_x_peaked <= n_x
    assert x_edges.size == n_x + 1
    assert y_edges.size == n_y + 1
    assert np.allclose(x_edges, mod.histogram_bin_edges(spec.grid_x[0], spec.grid_x[1], n_x))


def test_histogram_2d_shared_bins_keep_well_and_align_edges(mod):
    xy, log_w = _unimodal_cloud_2d()
    log_shifted = np.asarray(xy[:, 0], dtype=np.float64) * 8.0
    dump = {
        "dump_cvs": ["ligand_rmsd", "ligand_pocket_dist"],
        "grid0": [0.25, 0.55, 0.85],
        "grid1": [0.04, 0.10, 0.16],
        "sigma": [0.05, 0.02],
        "burnin_fraction": 0.4,
    }
    spec = mod.resolve_four_fes_spec(dump)
    x, y, fes, x_edges, y_edges = mod.weighted_fes_histogram_2d(
        xy, log_w, spec, n_bins_x=10, n_bins_y=8,
    )
    _x2, _y2, fes2, xe2, ye2 = mod.weighted_fes_histogram_2d(
        xy, log_shifted, spec, n_bins_x=10, n_bins_y=8,
    )
    assert fes.shape == (8, 10)
    assert fes2.shape == (8, 10)
    assert np.allclose(x_edges, xe2)
    assert np.allclose(y_edges, ye2)
    assert int(np.isfinite(fes).sum()) >= 4
    assert float(np.nanmin(fes)) == pytest.approx(0.0, abs=1e-9)
    iy, ix = np.unravel_index(int(np.nanargmin(fes)), fes.shape)
    assert x[ix] == pytest.approx(0.55, abs=0.16)
    assert y[iy] == pytest.approx(0.10, abs=0.08)


def test_overlay_histogram_grid_draws_every_edge(mod):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    x_edges = np.linspace(0.0, 1.0, 5)
    y_edges = np.linspace(0.0, 2.0, 4)
    mod._overlay_histogram_grid(ax, x_edges, y_edges)
    xs = {round(float(line.get_xdata()[0]), 9) for line in ax.lines if line.get_xdata()[0] == line.get_xdata()[1]}
    ys = {round(float(line.get_ydata()[0]), 9) for line in ax.lines if line.get_ydata()[0] == line.get_ydata()[1]}
    assert xs == {round(v, 9) for v in (0.0, 0.25, 0.5, 0.75, 1.0)}
    assert ys == {round(v, 9) for v in y_edges}
    plt.close(fig)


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
    assert mod.panel_vmax(needles) == pytest.approx(80.0)
    above_cap = np.linspace(0.0, float(mod.FES_VMAX_KBT) + 80.0, 20)
    assert mod.panel_vmax(above_cap) == pytest.approx(mod.FES_VMAX_KBT)


def test_state_kernel_overlay_matches_sample_markers(mod):
    assert mod.OVERLAY_STATE_KERNELS is True
    xy = np.array([[0.5, 0.1], [0.6, 0.12]], dtype=np.float64)
    fig, ax = plt.subplots()
    mod._overlay_points_2d(ax, xy, kind="kernels")
    kernel_scat = next(c for c in ax.collections)
    plt.close(fig)
    fig, ax = plt.subplots()
    mod._overlay_points_2d(ax, xy, kind="samples")
    sample_scat = next(c for c in ax.collections)
    plt.close(fig)
    assert kernel_scat.get_alpha() == pytest.approx(0.1)
    assert sample_scat.get_alpha() == pytest.approx(0.1)
    assert float(np.max(np.asarray(kernel_scat.get_sizes()))) == pytest.approx(6.0)
    assert float(np.max(np.asarray(sample_scat.get_sizes()))) == pytest.approx(6.0)


def test_replica_overlay_colors_are_saturated_blue_to_red(mod):
    colors = mod.replica_overlay_colors(np.array([0, 1, 3]), n_rungs=4)
    assert colors[0, 2] > colors[0, 0]
    assert colors[2, 0] > colors[2, 2]
    mid = colors[1, :3]
    assert float(np.max(mid) - np.min(mid)) > 0.25
    assert float(np.min(mid)) < 0.85


def test_overlay_points_use_white_halo_on_replica_colors(mod):
    xy = np.array([[0.1, 0.2], [0.3, 0.4]], dtype=np.float64)
    fig, ax = plt.subplots()
    mod._overlay_points_2d(
        ax, xy, kind="samples", replica_idx=np.array([0, 2]), n_rungs=3,
    )
    scats = list(ax.collections)
    plt.close(fig)
    assert len(scats) == 2
    halo = np.asarray(scats[0].get_facecolors())
    face = np.asarray(scats[1].get_facecolors())
    np.testing.assert_allclose(halo[0, :3], [1.0, 1.0, 1.0], atol=1e-5)
    assert face[0, 2] > face[0, 0]
    assert face[1, 0] > face[1, 2]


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


def test_state_kernel_labels(mod):
    assert mod.STATE_HEIGHT_RULES == (
        "live",
        "snis",
        "mbar",
        "equal_rung",
        "path_weight",
        "vanilla",
        "snis_samples",
    )
    assert mod.state_kernel_label("live") == "STATE (live bank)"
    assert mod.state_kernel_label("snis") == "STATE (SNIS kernels)"
    assert mod.state_kernel_label("mbar") == "STATE (MBAR kernels)"
    assert mod.state_kernel_label("equal_rung") == "STATE (equal-rung kernels)"
    assert mod.state_kernel_label("snis_samples") == "STATE (SNIS)"
    assert mod.state_kernel_label("snis", from_samples=True) == "STATE (SNIS samples)"
    assert mod.state_kernel_label("mbar", from_samples=True) == "STATE (MBAR samples)"
    assert mod.state_kernel_label("equal_rung", from_samples=True) == "STATE (equal-rung samples)"


def test_resolve_state_height_rule_defaults_to_live_bank(mod):
    rule, fallback = mod.resolve_state_height_rule(None, has_journal=True)
    assert rule == "live"
    assert fallback is False
    rule, fallback = mod.resolve_state_height_rule(None, has_journal=False)
    assert rule == "live"
    assert fallback is False


def test_resolve_state_height_rule_rejects_journal_rule_without_journal(mod):
    with pytest.raises(ValueError, match="journal"):
        mod.resolve_state_height_rule("mbar", has_journal=False)


@pytest.mark.parametrize("requested", ["snis", "mbar", "equal_rung"])
def test_resolve_state_height_rule_live_bank_falls_back_without_path_weights(mod, requested):
    rule, fallback = mod.resolve_state_height_rule(
        requested,
        has_journal=True,
        journal_is_live_bank=True,
        has_sample_path_weights=False,
    )
    assert rule == "live"
    assert fallback is True
    assert mod.state_kernel_label(rule) == "STATE (live bank)"


@pytest.mark.parametrize("requested", ["snis", "mbar", "equal_rung"])
def test_resolve_state_height_rule_live_bank_keeps_snis_when_samples_have_weights(mod, requested):
    rule, fallback = mod.resolve_state_height_rule(
        requested,
        has_journal=True,
        journal_is_live_bank=True,
        has_sample_path_weights=True,
    )
    assert rule == requested
    assert fallback is False
    assert "samples" in mod.state_kernel_label(rule, from_samples=True)


def test_resolve_state_height_rule_raw_journal_keeps_snis(mod):
    rule, fallback = mod.resolve_state_height_rule(
        "snis", has_journal=True, journal_is_live_bank=False,
    )
    assert rule == "snis"
    assert fallback is False


def test_synthesize_journal_from_samples_uses_dump_sigma_and_path_weights(mod):
    rows = [
        ReplicaCVSample(
            replica_idx=0,
            mc_step=10,
            cv=(0.2, 0.1),
            explore_bias_kbt=0.4,
            log_path_weight=-1.5,
            replica_score_scale=1.0,
            walker_idx=0,
        ),
        ReplicaCVSample(
            replica_idx=1,
            mc_step=10,
            cv=(0.9, 0.3),
            explore_bias_kbt=1.2,
            log_path_weight=0.0,
            replica_score_scale=0.7,
            walker_idx=1,
            multithermal_bias_kbt=2.0,
        ),
    ]
    dump = {
        "sigma": [0.02, 0.03],
        "replica_ladder": [
            {"replica_idx": 0, "bias_scale": 1.0, "score_scale": 1.0, "noise_scale": 1.0},
            {"replica_idx": 1, "bias_scale": 0.8, "score_scale": 0.7, "noise_scale": 1.1},
        ],
    }
    records = mod.synthesize_journal_from_samples(rows, dump)
    assert len(records) == 2
    assert records[0].sigma == (0.02, 0.03)
    assert records[0].log_path_weight == pytest.approx(-1.5)
    assert records[1].bias_scale == pytest.approx(0.8)
    assert records[1].multithermal_bias_kbt == pytest.approx(2.0)
    assert records[0].source == "raw"
    assert mod.use_composite_journal_snis(from_samples=True, has_mt_journal=True) is False
    assert mod.use_composite_journal_snis(from_samples=False, has_mt_journal=True) is True
    assert mod.samples_have_path_weights(rows) is True
    assert mod.samples_have_path_weights(
        [ReplicaCVSample(replica_idx=0, mc_step=1, cv=(0.0,), explore_bias_kbt=0.0)],
    ) is False


def test_copy_opes_to_device_keeps_cpu_bank_on_cpu(mod):
    bias = TorchOPESBias(
        ndim=2,
        kbt=2.4943398,
        barrier=50.0,
        biasfactor=10.0,
        explore=False,
        recursive_merge=False,
        pace=1,
        device="cpu",
    )
    bias._add_kernel(
        torch.tensor([0.55, 0.10], dtype=torch.float64),
        torch.tensor([0.03, 0.02], dtype=torch.float64),
        1.0,
    )
    copied = mod._copy_opes_to_device(bias, "cpu")
    assert str(copied.device) == "cpu"
    assert int(copied.n_kernels) == 1
    np.testing.assert_allclose(
        copied.centers[:1].detach().cpu().numpy(),
        bias.centers[:1].detach().cpu().numpy(),
    )


def test_state_fes_1d_evaluates_on_requested_device(mod, monkeypatch):
    captured: dict[str, object] = {}

    def _fake_estimate(kernel, **kwargs):
        captured["device"] = kwargs.get("device")
        captured["kernel_device"] = str(kernel.device)
        axis = np.linspace(0.0, 1.0, 4)
        fes = np.zeros((4, 4), dtype=np.float64)
        return type(
            "Result",
            (),
            {
                "x_centres": axis,
                "y_centres": axis,
                "fes_x_kbt": np.zeros(4, dtype=np.float64),
                "fes_2d_kbt": fes,
                "n_kernels": 1,
                "kbt": 2.4943398,
                "method": "opes_state",
            },
        )()

    monkeypatch.setattr(mod, "estimate_opes_kernel_fes", _fake_estimate)
    bias = TorchOPESBias(
        ndim=2,
        kbt=2.4943398,
        barrier=50.0,
        biasfactor=10.0,
        explore=False,
        recursive_merge=False,
        pace=1,
        device="cpu",
    )
    bias._add_kernel(
        torch.tensor([0.55, 0.10], dtype=torch.float64),
        torch.tensor([0.03, 0.02], dtype=torch.float64),
        1.0,
    )
    spec = replace(
        mod.resolve_four_fes_spec(
            {
                "dump_cvs": ["ligand_rmsd", "ligand_pocket_dist"],
                "grid0": [0.0, 1.0, 2.0],
                "grid1": [0.0, 1.0, 2.0],
                "sigma": [0.03, 0.02],
                "burnin_fraction": 0.0,
            },
        ),
        n_bins_kernel_2d=8,
    )
    payload = mod._state_fes_1d(bias, spec, target_name="unit", device="cpu")
    assert captured["device"] == "cpu"
    assert captured["kernel_device"] == "cpu"
    assert payload["method"] == "opes_state"


def test_live_state_payload_uses_bank_centers_and_cutoff_mesh(mod):
    bias = TorchOPESBias(
        ndim=2,
        kbt=2.4943398,
        barrier=50.0,
        biasfactor=10.0,
        explore=False,
        recursive_merge=False,
        pace=1,
        device="cpu",
    )
    bias._add_kernel(
        torch.tensor([0.55, 0.10], dtype=torch.float64),
        torch.tensor([0.03, 0.02], dtype=torch.float64),
        1.0,
    )
    dump = {
        "dump_cvs": ["ligand_rmsd", "ligand_pocket_dist"],
        "grid0": [-1.0, 3.5, 8.0],
        "grid1": [-1.0, 2.0, 5.0],
        "sigma": [0.03, 0.02],
        "burnin_fraction": 0.0,
    }
    spec = replace(
        mod.resolve_four_fes_spec(dump),
        grid_x=(-1.0, 8.0),
        grid_y=(-1.0, 5.0),
        n_bins_kernel_2d=32,
    )
    payload, centers = mod.live_state_payload(
        [bias], spec, target_name="unit", vmax_kbt=50.0,
    )
    assert payload["method"] == "opes_state"
    assert payload["height_rule"] == "live"
    assert int(payload["n_kernels"]) == 1
    assert centers.shape[0] == 1
    assert float(centers[0, 0]) == pytest.approx(0.55)
    x = np.asarray(payload["x_centres"])
    assert x.size == 32
    assert float(x[-1] - x[0]) < 2.0


def test_load_run_deposit_journal_prefers_sidecar(mod, tmp_path):
    from tps_cofolding.evaluation.tps.deposit_journal import (
        DepositRecord,
        save_deposit_journal_jsonl,
    )

    rec = DepositRecord(
        cv=(0.1, 0.2),
        sigma=(0.05, 0.02),
        mc_step=4,
        replica_idx=0,
        walker_idx=0,
        path_eps_quadratic=1.0,
        path_score_linear=0.0,
        path_score_quadratic=1.0,
        path_noise_dof=4.0,
        explore_bias_kbt=0.3,
        bias_scale=1.0,
        score_scale=1.0,
        noise_scale=1.0,
        height_scale_live=1.0,
        log_path_weight=0.0,
    )
    state_pt = tmp_path / "rank_000" / "state.pt"
    state_pt.parent.mkdir(parents=True)
    save_deposit_journal_jsonl(state_pt.parent / "deposit_journal.jsonl", [rec])
    loaded = mod.load_run_deposit_journal(state_pt=state_pt, payload={"deposit_journal": []})
    assert loaded == [rec]


def test_weighted_fes_plumed_kde_1d_accepts_device(mod):
    cv = np.linspace(-1.0, 1.0, 20)
    log_w = np.zeros(20, dtype=np.float64)
    grid_cpu, fes_cpu = mod.weighted_fes_plumed_kde_1d(
        cv, log_w, grid_min=-1.0, grid_max=1.0, n_bins=11, sigma=0.2, device="cpu",
    )
    grid_def, fes_def = mod.weighted_fes_plumed_kde_1d(
        cv, log_w, grid_min=-1.0, grid_max=1.0, n_bins=11, sigma=0.2,
    )
    np.testing.assert_allclose(grid_cpu, grid_def)
    np.testing.assert_allclose(fes_cpu, fes_def, rtol=1.0e-10)


def test_journal_mixture_fes_1d_forwards_backend_device(mod):
    recs = [
        DepositRecord(
            cv=(0.0, 0.0),
            sigma=(0.05, 0.05),
            mc_step=1,
            replica_idx=0,
            walker_idx=0,
            path_eps_quadratic=1.0,
            path_score_linear=0.0,
            path_score_quadratic=1.0,
            path_noise_dof=4.0,
            explore_bias_kbt=0.0,
            bias_scale=1.0,
            score_scale=1.0,
            noise_scale=1.0,
            height_scale_live=1.0,
            log_path_weight=0.0,
        ),
    ]
    heights = np.array([1.0], dtype=np.float64)
    axis = np.linspace(-0.2, 0.2, 9)
    numpy_fes = mod._journal_mixture_fes_1d(
        recs, heights, axis, backend="numpy",
    )
    torch_fes = mod._journal_mixture_fes_1d(
        recs, heights, axis, backend="torch", device="cpu",
    )
    np.testing.assert_allclose(torch_fes, numpy_fes, rtol=1.0e-5, atol=1.0e-6)


def test_journal_state_payload_method_and_rule(mod):
    from tps_cofolding.evaluation.tps.deposit_journal import DepositRecord

    recs = [
        DepositRecord(
            cv=(0.0, 0.0),
            sigma=(0.05, 0.05),
            mc_step=1,
            replica_idx=0,
            walker_idx=0,
            path_eps_quadratic=1.0,
            path_score_linear=0.0,
            path_score_quadratic=1.0,
            path_noise_dof=4.0,
            explore_bias_kbt=0.0,
            bias_scale=1.0,
            score_scale=1.0,
            noise_scale=1.0,
            height_scale_live=1.0,
            log_path_weight=0.0,
        ),
        DepositRecord(
            cv=(1.0, 0.0),
            sigma=(0.05, 0.05),
            mc_step=2,
            replica_idx=1,
            walker_idx=0,
            path_eps_quadratic=1.0,
            path_score_linear=0.0,
            path_score_quadratic=1.0,
            path_noise_dof=4.0,
            explore_bias_kbt=0.0,
            bias_scale=1.0,
            score_scale=1.0,
            noise_scale=1.0,
            height_scale_live=1.0,
            log_path_weight=0.0,
        ),
    ]
    dump = {
        "dump_cvs": ["ligand_rmsd", "ligand_pocket_dist"],
        "grid0": [0.0, 0.5, 1.0],
        "grid1": [0.0, 0.1, 0.2],
        "sigma": [0.05, 0.05],
        "burnin_fraction": 0.0,
    }
    spec = mod.resolve_four_fes_spec(dump)
    payload, centers = mod.journal_state_payload(recs, spec, rule="snis")
    assert payload["method"] == "journal_state"
    assert payload["height_rule"] == "snis"
    assert payload["n_deposits"] == 2
    assert payload["n_kernels"] == 2
    assert centers.shape[0] == 2
    assert np.asarray(payload["fes_2d_kbt"]).ndim == 2


def _deposit(mc_step: int, replica_idx: int = 0, walker_idx: int = 0) -> DepositRecord:
    return DepositRecord(
        cv=(0.4 + 0.01 * mc_step, 0.1),
        sigma=(0.05, 0.05),
        mc_step=mc_step,
        replica_idx=replica_idx,
        walker_idx=walker_idx,
        path_eps_quadratic=1.0,
        path_score_linear=0.0,
        path_score_quadratic=1.0,
        path_noise_dof=4.0,
        explore_bias_kbt=0.0,
        bias_scale=1.0,
        score_scale=1.0,
        noise_scale=1.0,
        height_scale_live=1.0,
        log_path_weight=0.0,
    )


def test_burnin_deposit_records_matches_per_rung_sample_cut(mod):
    recs = [_deposit(step, replica_idx=0) for step in range(10)]
    recs.extend(_deposit(step, replica_idx=1) for step in range(10))
    kept = mod.burnin_deposit_records(recs, burnin_fraction=0.4)
    assert [int(r.mc_step) for r in kept if r.replica_idx == 0] == list(range(4, 10))
    assert [int(r.mc_step) for r in kept if r.replica_idx == 1] == list(range(4, 10))
    assert len(kept) == 12


def test_parser_accepts_state_height_rule(mod):
    parser = mod.build_parser()
    args = parser.parse_args(
        ["somedir", "--state-height-rule", "equal_rung", "--state-from-samples"],
    )
    assert args.state_height_rule == "equal_rung"
    assert args.state_from_samples is True


def test_parser_balanced_fes_vmax_kbt(mod):
    parser = mod.build_parser()
    args = parser.parse_args(
        ["somedir", "--fit-axes", "balanced", "--balanced-fes-vmax-kbt", "50"],
    )
    assert args.fit_axes == "balanced"
    assert args.balanced_fes_vmax_kbt == pytest.approx(50.0)


def test_parser_device_panels_parallel_scout(mod):
    parser = mod.build_parser()
    args = parser.parse_args(
        [
            "somedir",
            "--device",
            "auto",
            "--panels",
            "snis,state",
            "--parallel",
            "4",
            "--kernel-scout-bins",
            "64",
        ],
    )
    assert args.device == "auto"
    assert args.panels == "snis,state"
    assert args.parallel == 4
    assert args.kernel_scout_bins == 64


def test_parse_panels_default_all(mod):
    assert mod.parse_panels(None) == frozenset(mod.PANEL_NAMES)
    assert mod.parse_panels("all") == frozenset(mod.PANEL_NAMES)
    assert mod.parse_panels("snis,state") == frozenset({"snis", "state"})


def test_parse_panels_rejects_unknown(mod):
    with pytest.raises(ValueError, match="unknown"):
        mod.parse_panels("snis,foo")


def test_resolve_plot_device_cpu(mod):
    device = mod.resolve_plot_device("cpu")
    assert str(device) == "cpu"


def test_spec_axes_unchanged_true_when_identical(mod):
    dump = {
        "dump_cvs": ["ligand_rmsd", "ligand_pocket_dist"],
        "grid0": [0.0, 1.0, 2.0],
        "grid1": [0.0, 1.0, 2.0],
        "sigma": [0.05, 0.05],
        "burnin_fraction": 0.0,
    }
    spec = replace(mod.resolve_four_fes_spec(dump), n_bins_kernel_2d=32)
    assert mod.spec_axes_unchanged(spec, spec) is True
    other = replace(spec, grid_x=(0.0, 1.5))
    assert mod.spec_axes_unchanged(spec, other) is False


def test_journal_state_payload_skips_refine_when_grid_unchanged(mod):
    recs = [_deposit(1), _deposit(2)]
    dump = {
        "dump_cvs": ["ligand_rmsd", "ligand_pocket_dist"],
        "grid0": [0.0, 1.0, 2.0],
        "grid1": [0.0, 1.0, 2.0],
        "sigma": [0.05, 0.05],
        "burnin_fraction": 0.0,
    }
    spec = replace(mod.resolve_four_fes_spec(dump), n_bins_kernel_2d=24, n_bins_1d=20)
    payload, _centers = mod.journal_state_payload(
        recs, spec, rule="snis", vmax_kbt=1.0e6,
    )
    assert payload["n_refine_passes"] == 0
    assert np.asarray(payload["x_centres"]).size == 24


def test_journal_state_payload_coarse_scout_still_refines_bins(mod):
    recs = [_deposit(1), _deposit(2)]
    dump = {
        "dump_cvs": ["ligand_rmsd", "ligand_pocket_dist"],
        "grid0": [0.0, 1.0, 2.0],
        "grid1": [0.0, 1.0, 2.0],
        "sigma": [0.05, 0.05],
        "burnin_fraction": 0.0,
    }
    spec = replace(mod.resolve_four_fes_spec(dump), n_bins_kernel_2d=24, n_bins_1d=20)
    payload, _centers = mod.journal_state_payload(
        recs, spec, rule="snis", vmax_kbt=1.0e6, scout_n_bins=8,
    )
    assert payload["n_refine_passes"] == 1
    assert np.asarray(payload["x_centres"]).size == 24


def test_run_intra_fes_tasks_returns_three_results_in_order(mod):
    seen: list[str] = []

    def _state() -> str:
        seen.append("state")
        return "state"

    def _sample() -> str:
        seen.append("sample")
        return "sample"

    def _mbar() -> str:
        seen.append("mbar")
        return "mbar"

    state, sample, mbar = mod.run_intra_fes_tasks(
        _state, _sample, _mbar, intra_workers=3,
    )
    assert (state, sample, mbar) == ("state", "sample", "mbar")
    assert set(seen) == {"state", "sample", "mbar"}


def test_run_intra_fes_tasks_serial_when_one_worker(mod):
    order: list[str] = []

    def _state() -> str:
        order.append("state")
        return "state"

    def _sample() -> str:
        order.append("sample")
        return "sample"

    def _mbar() -> str:
        order.append("mbar")
        return "mbar"

    mod.run_intra_fes_tasks(_state, _sample, _mbar, intra_workers=1)
    assert order == ["state", "sample", "mbar"]


def test_resolve_mbar_log_weights_forwards_device(mod, monkeypatch, tmp_path):
    captured: dict[str, object] = {}

    def _fake_mbar(*_args, **kwargs):
        captured.update(kwargs)
        return np.array([0.0, -1.0], dtype=np.float64), {}, None

    monkeypatch.setattr(mod, "mbar_analysis_log_weights", _fake_mbar)
    dump_path = tmp_path / "dump.json"
    dump_path.write_text("{}", encoding="utf-8")
    spec = replace(
        mod.resolve_four_fes_spec(
            {
                "dump_cvs": ["x", "y"],
                "grid0": [0.0, 1.0, 2.0],
                "grid1": [0.0, 1.0, 2.0],
                "sigma": [0.05, 0.05],
                "burnin_fraction": 0.0,
            },
        ),
    )
    log_w, extra, fallback = mod.resolve_mbar_log_weights(
        [],
        dump={"replica_ladder": [{"replica_idx": 0}]},
        dump_path=dump_path,
        spec=spec,
        out_dir=tmp_path,
        reuse=False,
        device="cpu",
        backend="torch",
    )
    assert fallback is None
    assert extra == {}
    np.testing.assert_allclose(log_w, [0.0, -1.0])
    assert captured["device"] == "cpu"
    assert captured["backend"] == "torch"


def test_mbar_cache_roundtrip(mod, tmp_path):
    log_w = np.array([0.0, -1.0, -2.0], dtype=np.float64)
    dump = tmp_path / "dump.json"
    dump.write_text("{}", encoding="utf-8")
    fingerprint = mod.mbar_cache_fingerprint(
        dump_path=dump,
        burnin_fraction=0.4,
        replica_ladder=[{"replica_idx": 0, "gamma": 1.0}],
    )
    path = tmp_path / "mbar_log_weights.npz"
    mod.save_mbar_cache(path, log_w, fingerprint)
    loaded = mod.load_mbar_cache(path, fingerprint)
    assert loaded is not None
    np.testing.assert_allclose(loaded, log_w)
    stale = dict(fingerprint)
    stale["dump_mtime_ns"] = 0
    assert mod.load_mbar_cache(path, stale) is None


def test_shared_axis_from_spans_pads_union_by_20_percent(mod):
    lo, hi = mod.shared_axis_from_spans(
        [(0.50, 0.64), (0.38, 0.66)],
        pad_frac=0.20,
    )
    union_lo, union_hi = 0.38, 0.66
    pad = 0.20 * (union_hi - union_lo)
    assert lo == pytest.approx(union_lo - pad)
    assert hi == pytest.approx(union_hi + pad)


def test_shared_axis_from_spans_rejects_empty(mod):
    with pytest.raises(ValueError, match="span"):
        mod.shared_axis_from_spans([])


def test_plot_state_side_by_side_shares_limits_and_vmax(mod, tmp_path):
    x = np.linspace(0.3, 0.8, 12)
    y = np.linspace(0.02, 0.18, 10)
    xx, yy = np.meshgrid(x, y)
    fes_a = (xx - 0.55) ** 2 + (yy - 0.08) ** 2
    fes_b = 2.0 * ((xx - 0.45) ** 2 + (yy - 0.10) ** 2)
    dump = {
        "dump_cvs": ["ligand_rmsd", "ligand_pocket_dist"],
        "grid0": [0.3, 0.55, 0.8],
        "grid1": [0.02, 0.10, 0.18],
        "sigma": [0.02, 0.02],
        "burnin_fraction": 0.0,
    }
    spec = mod.resolve_four_fes_spec(dump)
    spec = replace(spec, grid_x=(0.25, 0.85), grid_y=(0.00, 0.20))
    out = tmp_path / "state_compare.png"
    fig = mod.plot_state_side_by_side(
        [
            ("Explore", x, y, fes_a, np.array([[0.55, 0.08]])),
            ("Metad", x, y, fes_b, np.array([[0.45, 0.10]])),
        ],
        out,
        spec,
        title="STATE compare",
    )
    assert out.is_file()
    axes = fig.axes[:2]
    assert axes[0].get_xlim() == pytest.approx(spec.grid_x)
    assert axes[1].get_xlim() == pytest.approx(spec.grid_x)
    assert axes[0].get_ylim() == pytest.approx(spec.grid_y)
    assert axes[1].get_ylim() == pytest.approx(spec.grid_y)
    vmax = max(mod.panel_vmax(fes_a), mod.panel_vmax(fes_b))
    for ax in axes:
        mesh = next(c for c in ax.collections if hasattr(c, "get_clim"))
        assert mesh.get_clim() == pytest.approx((0.0, vmax))


def test_plot_state_side_by_side_can_drop_overlay_and_raise_cutoff(mod, tmp_path):
    x = np.linspace(0.0, 1.0, 8)
    y = np.linspace(0.0, 1.0, 8)
    fes = np.linspace(0.0, 80.0, 64).reshape(8, 8)
    dump = {
        "dump_cvs": ["ligand_rmsd", "ligand_pocket_dist"],
        "grid0": [0.0, 0.5, 1.0],
        "grid1": [0.0, 0.5, 1.0],
        "sigma": [0.02, 0.02],
        "burnin_fraction": 0.0,
    }
    spec = mod.resolve_four_fes_spec(dump)
    out = tmp_path / "state_cutoff.png"
    fig = mod.plot_state_side_by_side(
        [
            ("Explore", x, y, fes, np.array([[0.2, 0.2], [0.8, 0.8]])),
            ("Metad", x, y, fes + 10.0, np.array([[0.3, 0.3]])),
        ],
        out,
        spec,
        title="cutoff",
        overlay_points=False,
        vmax_kbt=200.0,
    )
    assert out.is_file()
    for ax in fig.axes[:2]:
        mesh = next(c for c in ax.collections if hasattr(c, "get_clim"))
        assert mesh.get_clim() == pytest.approx((0.0, 200.0))
        assert "kernel" not in ax.get_title().lower()


def test_parser_accepts_compare_state(mod):
    parser = mod.build_parser()
    args = parser.parse_args(
        ["explore_dir", "metad_dir", "--compare-state", "--compare-pad-frac", "0.2"],
    )
    assert args.compare_state is True
    assert args.compare_pad_frac == pytest.approx(0.2)


def test_cutoff_mesh_from_fes_puts_n_grid_on_vmax_span(mod):
    x = np.linspace(-1.0, 8.0, 40)
    y = np.linspace(-1.0, 5.0, 30)
    xx, yy = np.meshgrid(x, y)
    fes = 800.0 * ((xx - 0.55) ** 2 + (yy - 0.10) ** 2)
    axis_x, axis_y, grid_x, grid_y = mod.cutoff_mesh_from_fes(
        x, y, fes, vmax=50.0, n_grid=64, pad_frac=0.20,
    )
    assert axis_x.size == 64
    assert axis_y.size == 64
    assert grid_x[1] - grid_x[0] < 1.5
    assert grid_y[1] - grid_y[0] < 1.0
    assert grid_x[0] < 0.55 < grid_x[1]
    assert grid_y[0] < 0.10 < grid_y[1]
    assert axis_x[0] == pytest.approx(grid_x[0])
    assert axis_x[-1] == pytest.approx(grid_x[1])


def test_refine_spec_to_cutoff_mesh_keeps_bin_count_on_smaller_box(mod):
    dump = {
        "dump_cvs": ["ligand_rmsd", "ligand_pocket_dist"],
        "grid0": [-1.0, 3.5, 8.0],
        "grid1": [-1.0, 2.0, 5.0],
        "sigma": [0.05, 0.02],
        "burnin_fraction": 0.0,
    }
    spec = mod.resolve_four_fes_spec(dump)
    spec = replace(spec, grid_x=(-1.0, 8.0), grid_y=(-1.0, 5.0), n_bins_kernel_2d=48)
    x = np.linspace(*spec.grid_x, 20)
    y = np.linspace(*spec.grid_y, 16)
    xx, yy = np.meshgrid(x, y)
    fes = 800.0 * ((xx - 0.55) ** 2 + (yy - 0.10) ** 2)
    refined = mod.refine_spec_to_cutoff_mesh(
        spec, x, y, fes, vmax=50.0, pad_frac=0.20,
    )
    assert refined.n_bins_kernel_2d == 48
    assert refined.n_bins_2d == 48
    assert refined.grid_x[1] - refined.grid_x[0] < spec.grid_x[1] - spec.grid_x[0]
    assert refined.grid_y[1] - refined.grid_y[0] < spec.grid_y[1] - spec.grid_y[0]


def test_journal_state_payload_refines_mesh_to_cutoff(mod):
    recs = [
        DepositRecord(
            cv=(0.55, 0.10),
            sigma=(0.03, 0.02),
            mc_step=1,
            replica_idx=0,
            walker_idx=0,
            path_eps_quadratic=1.0,
            path_score_linear=0.0,
            path_score_quadratic=1.0,
            path_noise_dof=4.0,
            explore_bias_kbt=0.0,
            bias_scale=1.0,
            score_scale=1.0,
            noise_scale=1.0,
            height_scale_live=1.0,
            log_path_weight=0.0,
        ),
    ]
    dump = {
        "dump_cvs": ["ligand_rmsd", "ligand_pocket_dist"],
        "grid0": [-1.0, 3.5, 8.0],
        "grid1": [-1.0, 2.0, 5.0],
        "sigma": [0.03, 0.02],
        "burnin_fraction": 0.0,
    }
    spec = replace(
        mod.resolve_four_fes_spec(dump),
        grid_x=(-1.0, 8.0),
        grid_y=(-1.0, 5.0),
        n_bins_kernel_2d=32,
    )
    payload, _centers = mod.journal_state_payload(
        recs, spec, rule="snis", vmax_kbt=50.0,
    )
    x = np.asarray(payload["x_centres"])
    y = np.asarray(payload["y_centres"])
    assert x.size == 32
    assert y.size == 32
    assert float(x[-1] - x[0]) < 2.0
    assert float(y[-1] - y[0]) < 2.0


def test_cutoff_span_from_kernels_stays_on_the_dominant_well(mod):
    centers = np.array([[0.55, 0.10], [6.5, 2.5]], dtype=np.float64)
    heights = np.array([1.0, np.exp(-40.0)], dtype=np.float64)
    sigmas = np.array([[0.03, 0.02], [0.03, 0.02]], dtype=np.float64)
    grid_x, grid_y = mod.cutoff_span_from_kernels(
        centers, heights, sigmas, vmax=50.0, pad_frac=0.20,
    )
    assert grid_x[0] < 0.55 < grid_x[1]
    assert grid_y[0] < 0.10 < grid_y[1]
    assert grid_x[1] < 2.0
    assert grid_y[1] < 1.0


def test_fes_surface_span_primary_keeps_only_the_min_basin(mod):
    x = np.array([0.0, 0.5, 6.0, 6.5], dtype=np.float64)
    y = np.array([0.0, 0.2, 2.0], dtype=np.float64)
    fes = np.full((3, 4), 80.0)
    fes[0, 0] = 0.0
    fes[0, 1] = 10.0
    fes[2, 2] = 8.0
    fes[2, 3] = 12.0
    grid_x, grid_y = mod.fes_surface_span(x, y, fes, vmax=50.0, keep="primary")
    assert grid_x == pytest.approx((0.0, 0.5))
    assert grid_y == pytest.approx((0.0, 0.0))
    union_x, union_y = mod.fes_surface_span(x, y, fes, vmax=50.0, keep="all")
    assert union_x == pytest.approx((0.0, 6.5))
    assert union_y == pytest.approx((0.0, 2.0))


def test_fes_surface_span_keeps_cells_at_or_below_vmax(mod):
    x = np.array([0.0, 1.0, 2.0, 8.0], dtype=np.float64)
    y = np.array([0.0, 0.2, 4.0], dtype=np.float64)
    fes = np.full((3, 4), 100.0)
    fes[0, 1] = 5.0
    fes[1, 2] = 20.0
    grid_x, grid_y = mod.fes_surface_span(x, y, fes, vmax=20.0)
    assert grid_x == pytest.approx((1.0, 2.0))
    assert grid_y == pytest.approx((0.0, 0.2))


def test_shared_fes_surface_span_unions_panels_and_pads(mod):
    x = np.linspace(0.0, 8.0, 9)
    y = np.linspace(0.0, 4.0, 5)
    fes_a = np.full((5, 9), 80.0)
    fes_b = np.full((5, 9), 80.0)
    fes_a[0, 1] = 2.0
    fes_b[1, 2] = 10.0
    grid_x, grid_y = mod.shared_fes_surface_span(
        [
            ("a", x, y, fes_a, np.zeros((0, 2))),
            ("b", x, y, fes_b, np.zeros((0, 2))),
        ],
        vmax=20.0,
        pad_frac=0.20,
    )
    expected_x = mod.shared_axis_from_spans([(1.0, 2.0)], pad_frac=0.20)
    expected_y = mod.shared_axis_from_spans([(0.0, 1.0)], pad_frac=0.20)
    assert grid_x == pytest.approx(expected_x)
    assert grid_y == pytest.approx(expected_y)


def test_plot_state_side_by_side_zooms_to_surface_span(mod, tmp_path):
    x = np.linspace(0.0, 8.0, 17)
    y = np.linspace(0.0, 4.0, 9)
    xx, yy = np.meshgrid(x, y)
    fes = 400.0 * ((xx - 0.5) ** 2 + (yy - 0.1) ** 2)
    dump = {
        "dump_cvs": ["ligand_rmsd", "ligand_pocket_dist"],
        "grid0": [0.0, 4.0, 8.0],
        "grid1": [0.0, 2.0, 4.0],
        "sigma": [0.02, 0.02],
        "burnin_fraction": 0.0,
    }
    spec = mod.resolve_four_fes_spec(dump)
    spec = replace(spec, grid_x=(-1.0, 8.0), grid_y=(-1.0, 5.0))
    out = tmp_path / "state_zoom.png"
    fig = mod.plot_state_side_by_side(
        [
            ("Explore", x, y, fes, np.zeros((0, 2))),
            ("Metad", x, y, fes, np.zeros((0, 2))),
        ],
        out,
        spec,
        title="zoom",
        overlay_points=False,
        vmax_kbt=20.0,
        zoom_to_surface=True,
        view_pad_frac=0.20,
    )
    expected_x, expected_y = mod.shared_fes_surface_span(
        [
            ("Explore", x, y, fes, np.zeros((0, 2))),
            ("Metad", x, y, fes, np.zeros((0, 2))),
        ],
        vmax=20.0,
        pad_frac=0.20,
    )
    for ax in fig.axes[:2]:
        assert ax.get_xlim() == pytest.approx(expected_x)
        assert ax.get_ylim() == pytest.approx(expected_y)
        assert ax.get_xlim()[1] - ax.get_xlim()[0] < 2.0
        assert spec.grid_x[1] - spec.grid_x[0] > 8.0


def test_replot_state_compare_from_npz_uses_cutoff(mod, tmp_path):
    x = np.linspace(0.0, 1.0, 6)
    y = np.linspace(0.0, 1.0, 6)
    fes = np.linspace(0.0, 40.0, 36).reshape(6, 6)
    out = tmp_path / "fes_state_compare.png"
    for idx in (0, 1):
        mod._save_2d_npz(out.with_name(f"{out.stem}_{idx}.npz"), x, y, fes)
    dump = {
        "dump_cvs": ["ligand_rmsd", "ligand_pocket_dist"],
        "grid0": [0.0, 0.5, 1.0],
        "grid1": [0.0, 0.5, 1.0],
        "sigma": [0.02, 0.02],
        "burnin_fraction": 0.0,
    }
    spec = mod.resolve_four_fes_spec(dump)
    mod.replot_state_compare_from_npz(
        out,
        spec,
        labels=("Explore STATE (SNIS kernels)", "Metad STATE (SNIS kernels)"),
        title="replot",
        overlay_points=False,
        vmax_kbt=20.0,
    )
    assert out.is_file()


def test_state_axis_xy_all_keeps_low_weight_rungs(mod):
    centers = np.array([[0.5, 0.1], [2.0, 1.0]], dtype=np.float64)
    heights = np.array([1.0, 1.0e-12], dtype=np.float64)
    kept = mod.state_axis_xy(centers, heights, fit_from="significant")
    assert kept.shape[0] == 1
    assert kept[0, 0] == pytest.approx(0.5)
    all_xy = mod.state_axis_xy(centers, heights, fit_from="all")
    assert all_xy.shape[0] == 2
    assert float(np.max(all_xy[:, 0])) == pytest.approx(2.0)


def test_load_2d_fes_npz_reads_saved_surface(mod, tmp_path):
    x = np.linspace(0.0, 1.0, 4)
    y = np.linspace(0.0, 0.5, 3)
    fes = np.arange(12, dtype=np.float64).reshape(3, 4)
    path = tmp_path / "fes_state_2d.npz"
    mod._save_2d_npz(path, x, y, fes)
    loaded = mod.load_2d_fes_npz(path)
    np.testing.assert_allclose(loaded[0], x)
    np.testing.assert_allclose(loaded[1], y)
    np.testing.assert_allclose(loaded[2], fes)


def test_load_saved_state_panel_skips_missing_npz(mod, tmp_path):
    with pytest.raises(FileNotFoundError):
        mod.load_saved_state_panel(tmp_path)


def test_redraw_from_saved_fes_loads_npz_and_skips_state_pt(mod, tmp_path, monkeypatch):
    spec = mod.resolve_four_fes_spec(
        {
            "dump_cvs": ["ligand_rmsd", "ligand_pocket_dist"],
            "grid0": [0.0, 1.0, 2.0],
            "grid1": [0.0, 1.0, 2.0],
            "sigma": [0.05, 0.05],
            "burnin_fraction": 0.0,
        },
    )
    x = np.linspace(0.0, 2.0, 4)
    y = np.linspace(0.0, 2.0, 3)
    fes = np.linspace(0.0, 8.0, 12).reshape(3, 4)
    for name in (
        "fes_all_rung_kernel_2d.npz",
        "fes_snis_kernel_2d.npz",
        "fes_state_2d.npz",
        "fes_mbar_2d.npz",
    ):
        mod._save_2d_npz(tmp_path / name, x, y, fes)
    curve = {"grid_cv": x.tolist(), "fes_kbt": np.linspace(0.0, 4.0, 4).tolist()}
    for name in (
        "fes_all_rung_normalized.json",
        "fes_snis.json",
        "fes_state.json",
        "fes_mbar.json",
    ):
        (tmp_path / name).write_text(__import__("json").dumps(curve), encoding="utf-8")
    (tmp_path / "fes_four_summary.json").write_text(
        __import__("json").dumps(
            {
                "completed_round": 3,
                "mc_step": 3,
                "state_height_rule": "snis",
                "state_n_kernels": 2,
                "snis_n_used": 2,
                "state_grid_x": [0.0, 2.0],
                "state_grid_y": [0.0, 2.0],
                "source_dump": str(tmp_path / "cv_dump.pt"),
            },
        ),
        encoding="utf-8",
    )
    rows = [
        ReplicaCVSample(replica_idx=0, mc_step=1, cv=(0.2, 0.3), explore_bias_kbt=0.0),
        ReplicaCVSample(replica_idx=2, mc_step=1, cv=(1.1, 0.8), explore_bias_kbt=0.0),
    ]
    dump = {"replica_ladder": [{"replica_idx": i} for i in range(3)]}

    def _no_state(*_args, **_kwargs):
        raise AssertionError("plot-only must not rebuild STATE")

    monkeypatch.setattr(mod, "build_state_panel", _no_state)
    monkeypatch.setattr(mod, "_sample_fes_2d", _no_state)
    monkeypatch.setattr(
        mod,
        "resolve_mbar_log_weights",
        lambda *_a, **_k: (np.zeros(len(rows)), {}, None),
    )
    monkeypatch.setattr(
        mod,
        "build_state_mbar_samples_surface",
        lambda *_a, **_k: (x, y, fes),
    )
    meta = mod.redraw_from_saved_fes(
        tmp_path,
        rows=rows,
        dump=dump,
        spec=spec,
        title="plot-only",
        fit_axes_from="balanced",
        balanced_fes_vmax_kbt=20.0,
        fes_vmax_kbt=20.0,
        sample_density="histogram",
        state_height_rule="snis",
    )
    assert meta["completed_round"] == 3
    assert (tmp_path / "fes_2d_four.png").is_file()
    assert (tmp_path / "fes_1d_four.png").is_file()
