"""Tests for ablation 5×11 system FES board helpers."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from scripts.ablation_matrix import ACTIVE_ABLATION_RUN_ROOT, OUTPUT_ROOT, decode_pair
from scripts.plot_ablation_5x11_system_fes import (
    _bin_edges_from_centers,
    apply_run_root,
    DISPLAY_CONTOUR_MIN_AXIS,
    DISPLAY_UPSAMPLE_MAX_FACTOR,
    display_fes_grid,
    display_fes_on_smoothed_isoline,
    display_upsample_factors,
    FES_RELATIVE_SPAN_KBT,
    panel_display_baseline_kbt,
    marginal_fes_kbt_from_2d_grid,
    refine_analysis_spec,
    COMPOSITE_ANALYSIS_REFERENCE_METHOD,
    COMPOSITE_METHODS,
    board_shared_composite_analysis,
    DEFAULT_BANDWIDTH_RULE,
    DEFAULT_COMPOSITE_ESS_MIN,
    DEFAULT_COMPOSITE_REPLICA_IDX_MAX,
    DEFAULT_FES_VMAX_KBT,
    DEFAULT_IID_DENSITY_FLOOR_KBT,
    DEFAULT_IID_MIN_BIN_COUNT,
    LoadedPanel,
    PanelSpec,
    _replica_subset_note,
    fes_spec_from_campaign,
    filter_sample_xy_by_bin_support,
    histogram_bin_counts_from_density,
    histogram_fes_kbt_from_counts,
    histogram_fes_kbt_from_density,
    load_fes_2d_from_cv_dump,
    BOARD_N_COLS,
    _state_marginal_1d,
    panel_layout,
    resolve_board_targets,
    shared_board_color_vmax,
    shared_xy_view_limits,
    visible_fes_axis_bounds,
)


def test_composite_analysis_reference_is_opes_metad() -> None:
    assert COMPOSITE_ANALYSIS_REFERENCE_METHOD == "opes_metad"


def test_board_shared_composite_analysis_matches_metad_panel() -> None:
    yaml_path = Path("data/campaigns/studies/ablation_5x11/oneopes_mek1_fzc_iid.yaml")
    if not yaml_path.is_file():
        pytest.skip("mek1 ablation yaml not in tree")
    spec = fes_spec_from_campaign(yaml_path)
    shared, shared_diag = board_shared_composite_analysis("mek1", spec)
    if shared is None:
        pytest.skip("mek1 OPES Metad outputs not available")
    assert shared_diag is not None
    assert float(shared.sigma_2d[0]) == pytest.approx(float(shared_diag.sigma_used[0]))


def test_default_plot_vmax_is_25_kbt_cap() -> None:
    assert DEFAULT_FES_VMAX_KBT == 25.0
    assert DEFAULT_COMPOSITE_REPLICA_IDX_MAX == 9
    assert DEFAULT_COMPOSITE_ESS_MIN == 0.1
    assert DEFAULT_BANDWIDTH_RULE == "opes_silverman"
    assert DEFAULT_IID_MIN_BIN_COUNT == 5
    assert DEFAULT_IID_DENSITY_FLOOR_KBT == 15.0
    assert "composite_metad" in COMPOSITE_METHODS


def test_replica_subset_note() -> None:
    assert _replica_subset_note("step_0001", None) == "step_0001"
    assert _replica_subset_note("step_0001", 9) == "step_0001 r0-r9"
    assert (
        _replica_subset_note("step_0001", 4, ess_over_n=0.152)
        == "step_0001 r0-r4 ess/n=0.152"
    )


def test_active_ablation_run_root_is_adaptive_sigma_tree() -> None:
    assert ACTIVE_ABLATION_RUN_ROOT == Path("outputs/ablation_5x11_adaptive_sigma")
    assert OUTPUT_ROOT == Path("outputs/ablation_5x11")


def test_apply_run_root_redirects_decode_pair_output_dir() -> None:
    import scripts.ablation_matrix as am

    prev = am.OUTPUT_ROOT
    try:
        apply_run_root(ACTIVE_ABLATION_RUN_ROOT)
        cell = decode_pair("chignolin", "iid")
        assert cell.output_dir == ACTIVE_ABLATION_RUN_ROOT / "chignolin" / "iid"
    finally:
        am.OUTPUT_ROOT = prev


def test_resolve_board_targets_all_targets_with_dumps_filter() -> None:
    targets = resolve_board_targets(
        explicit=None,
        all_boltz=False,
        all_targets=True,
        with_dumps_only=True,
    )
    assert isinstance(targets, list)
    for name in targets:
        assert name in (
            "chignolin",
            "mek1",
            "1a9u",
            "kinase",
            "cryptic",
            "PF0708",
            "OCC_13226",
            "TSIB_1728",
            "TM_1701",
            "mdfA",
            "ptsG",
        )


def test_panel_layout_pairs_reweight_and_state_2x5() -> None:
    rows = panel_layout()
    assert len(rows) == 2
    assert rows[0] == [
        PanelSpec("opes_metad", "reweight"),
        PanelSpec("opes_metad", "state"),
        PanelSpec("opes_explore", "reweight"),
        PanelSpec("opes_explore", "state"),
        PanelSpec("iid", None),
    ]
    assert rows[1] == [
        PanelSpec("composite_metad", "reweight"),
        PanelSpec("composite_metad", "state"),
        PanelSpec("composite_explore", "reweight"),
        PanelSpec("composite_explore", "state"),
    ]
    assert len(rows[0]) == BOARD_N_COLS
    assert len(rows[1]) == BOARD_N_COLS - 1


def test_state_marginal_1d_logsumexp_and_min_to_zero() -> None:
    x = np.array([0.0, 1.0, 2.0])
    y = np.array([10.0, 20.0])
    fes = np.array([[1.0, 3.0, np.inf], [1.0, 5.0, 2.0]])
    gx, fx = _state_marginal_1d(x, y, fes, axis="x")
    np.testing.assert_allclose(gx, x)
    expect_x = -np.logaddexp.reduce(-fes, axis=0)
    np.testing.assert_allclose(fx, expect_x - expect_x.min())
    assert fx.min() == 0.0
    gy, fy = _state_marginal_1d(x, y, fes, axis="y")
    np.testing.assert_allclose(gy, y)
    assert fy.shape == (2,) and fy.min() == 0.0


def test_fes_spec_from_campaign_chignolin_yaml() -> None:
    yaml_path = Path("data/campaigns/studies/ablation_5x11/oneopes_chignolin_iid.yaml")
    spec = fes_spec_from_campaign(yaml_path)
    assert spec.cv_x == "d_asp3n_gly7o"
    assert spec.cv_y == "d_asp3n_thr8o"
    measured = json.loads(
        Path("data/campaigns/studies/ablation_5x11/derived_sigma0.json").read_text(),
    )["targets"]["chignolin"]
    assert spec.grid_x == pytest.approx((measured["grid_min"][0], measured["grid_max"][0]))
    assert spec.grid_y == pytest.approx((measured["grid_min"][1], measured["grid_max"][1]))
    assert spec.n_bins_2d == measured["n_bins"][0]


def test_shared_xy_view_limits_unions_panels_and_samples() -> None:
    x = np.linspace(0.0, 10.0, 11)
    y = np.linspace(0.0, 10.0, 11)
    fes = np.full((11, 11), 100.0)
    fes[4:7, 3:8] = 5.0
    panels = [
        LoadedPanel("a", x, y, fes, note=""),
        LoadedPanel("b", None, None, None, note=""),
    ]
    samples = np.array([[3.0, 4.0], [7.5, 8.0]])
    vx, vy = shared_xy_view_limits(
        panels,
        sample_xy=samples,
        vmax=50.0,
        fallback_x=(0.0, 10.0),
        fallback_y=(0.0, 10.0),
        pad_frac=0.0,
        sample_percentile=(0.0, 100.0),
    )
    assert vx[0] <= 3.0
    assert vx[1] >= 7.5
    assert vy[0] <= 4.0
    assert vy[1] >= 8.0


def test_bin_edges_from_centers_length() -> None:
    c = np.array([1.0, 2.0, 4.0])
    e = _bin_edges_from_centers(c)
    assert e.shape == (4,)
    assert e[0] == 0.5
    assert e[1] == 1.5
    assert e[2] == 3.0
    assert e[3] == 5.0


def test_visible_fes_axis_bounds_respects_vmax() -> None:
    x = np.array([1.0, 2.0, 3.0])
    y = np.array([4.0, 5.0])
    fes = np.array([[60.0, 10.0, 60.0], [60.0, 60.0, 60.0]])
    ext = visible_fes_axis_bounds(x, y, fes, vmax=50.0, relative_span_kbt=15.0)
    assert ext == ((2.0, 2.0), (4.0, 4.0))


def test_shared_board_color_vmax_uses_painted_peak_not_cap() -> None:
    x = np.linspace(0.0, 1.0, 5)
    y = np.linspace(0.0, 1.0, 5)
    fes = np.full((5, 5), 100.0)
    fes[2, 2] = 0.0
    fes[2, 3] = 3.0
    panels = [LoadedPanel("a", x, y, fes, note="")]
    color_top = shared_board_color_vmax(panels, display_cap_kbt=25.0)
    assert color_top <= 25.0
    assert color_top >= 3.0
    assert color_top < 10.0


def test_marginal_fes_kbt_from_2d_grid_along_x() -> None:
    x = np.array([0.0, 1.0, 2.0])
    y = np.array([0.0, 1.0])
    fes = np.array([[0.0, 1.0, 0.0], [2.0, 3.0, 2.0]])
    gx, f1 = marginal_fes_kbt_from_2d_grid(x, y, fes, axis="x")
    np.testing.assert_allclose(gx, x)
    assert f1.shape == (3,)
    assert f1[0] == pytest.approx(0.0)
    assert np.all(np.isfinite(f1))


def test_panel_display_baseline_is_f_min_plus_span() -> None:
    fes = np.full((4, 4), np.nan)
    fes[1:3, 1:3] = np.array([[0.0, 2.0], [3.0, 5.0]])
    baseline = panel_display_baseline_kbt(fes, vmax=50.0, relative_span_kbt=12.0)
    assert baseline == pytest.approx(5.0)
    fes_wide = np.full((4, 4), np.nan)
    fes_wide[1:3, 1:3] = np.array([[0.0, 8.0], [9.0, 18.0]])
    baseline_wide = panel_display_baseline_kbt(
        fes_wide, vmax=50.0, relative_span_kbt=FES_RELATIVE_SPAN_KBT,
    )
    assert baseline_wide == pytest.approx(12.0)


def test_display_upsample_factors_per_axis_not_max_only() -> None:
    fx, fy = display_upsample_factors(
        480,
        32,
        min_axis=DISPLAY_CONTOUR_MIN_AXIS,
        max_factor=DISPLAY_UPSAMPLE_MAX_FACTOR,
    )
    assert fx >= 1
    assert fy > fx
    assert 480 * fx >= min(DISPLAY_CONTOUR_MIN_AXIS, 480 * DISPLAY_UPSAMPLE_MAX_FACTOR)
    assert 32 * fy >= min(DISPLAY_CONTOUR_MIN_AXIS, 32 * DISPLAY_UPSAMPLE_MAX_FACTOR)


def test_display_upsample_factors_still_refines_at_analysis_max_bins() -> None:
    fx, fy = display_upsample_factors(240, 240)
    assert fx == fy
    assert fx > 1


def test_display_fes_on_smoothed_isoline_masks_on_fine_grid() -> None:
    x = np.linspace(0.0, 1.0, 5)
    y = np.linspace(0.0, 1.0, 5)
    fes = np.full((5, 5), 20.0)
    fes[2, 2] = 0.0
    fes[2, 3] = 8.0
    xf, yf, zf = display_fes_on_smoothed_isoline(
        x, y, fes, vmax=50.0, relative_span_kbt=10.0,
    )
    assert zf.shape[0] >= 5 and zf.shape[1] >= 5
    assert np.isfinite(zf).any()
    assert float(np.nanmin(zf)) <= 1.0
    assert float(np.nanmax(zf)) <= 10.5


def test_display_fes_grid_masks_far_tails_not_zero_fill() -> None:
    fes = np.array([[0.0, 40.0], [np.nan, 5.0]])
    z = display_fes_grid(fes, vmax=50.0, relative_span_kbt=10.0)
    assert np.isnan(z[0, 1])
    assert z[0, 0] == 0.0
    assert z[1, 1] == 5.0
    assert np.isnan(z[1, 0])


def test_histogram_fes_kbt_from_density_only_occupied_bins() -> None:
    density = np.zeros((3, 3))
    density[1, 1] = 2.0
    density[1, 2] = 1.0
    fes = histogram_fes_kbt_from_density(density)
    assert np.isnan(fes[0, 0])
    assert fes[1, 1] == 0.0
    assert fes[1, 2] == pytest.approx(np.log(2.0))
    assert np.isnan(fes[2, 2])


def test_histogram_fes_kbt_from_counts_min_bin_count() -> None:
    counts = np.array([[1.0, 10.0], [0.0, 6.0]])
    fes = histogram_fes_kbt_from_counts(counts, min_bin_count=5)
    assert np.isnan(fes[0, 0])
    assert fes[0, 1] == 0.0
    assert fes[1, 1] == pytest.approx(np.log(10.0 / 6.0))


def test_histogram_bin_counts_from_density_scales_with_n_samples() -> None:
    density = np.array([[0.0, 0.5], [0.5, 0.0]])
    counts = histogram_bin_counts_from_density(density, 100, bin_area=0.25)
    np.testing.assert_allclose(counts.sum(), 25.0)


def test_filter_sample_xy_by_bin_support() -> None:
    x = np.array([0.0, 1.0, 2.0])
    y = np.array([0.0, 1.0])
    counts = np.array([[10.0, 1.0, 0.0]])
    xy = np.array([[0.25, 0.0], [1.0, 0.0], [2.0, 0.0]])
    ridx = np.array([0, 1, 2])
    kept_xy, kept_r = filter_sample_xy_by_bin_support(
        xy, ridx, x, y, counts, min_bin_count=5,
    )
    assert kept_xy.shape == (1, 2)
    assert kept_r.tolist() == [0]


def test_load_fes_2d_from_cv_dump_roundtrip(tmp_path: Path) -> None:
    n0, n1 = 8, 9
    g0 = np.linspace(1.0, 2.0, n0)
    g1 = np.linspace(3.0, 4.0, n1)
    fes = np.arange(n0 * n1, dtype=np.float64).reshape(n1, n0)
    payload = {
        "dump_cvs": ["cv_a", "cv_b"],
        "stored_cv_names": ["cv_a", "cv_b"],
        "grid0": g0.tolist(),
        "grid1": g1.tolist(),
        "fes_kbt": fes.tolist(),
        "burnin_fraction": 0.1,
        "sigma": [0.1, 0.1],
    }
    path = tmp_path / "dump.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    x, y, z = load_fes_2d_from_cv_dump(path)
    np.testing.assert_allclose(x, g0)
    np.testing.assert_allclose(y, g1)
    np.testing.assert_allclose(z, fes)


class _CvRow:
    def __init__(self, cv: tuple[float, float]) -> None:
        self.cv = cv


def test_refine_analysis_spec_campaign_is_noop() -> None:
    spec = fes_spec_from_campaign(
        Path("data/campaigns/studies/ablation_5x11/oneopes_mek1_fzc_iid.yaml"),
    )
    rng = np.random.default_rng(0)
    rows = [_CvRow((float(a), float(b))) for a, b in rng.normal(size=(40, 2)) * 0.02 + 0.5]
    log_w = np.zeros(40)
    out, diag = refine_analysis_spec(spec, rows, log_w, bandwidth_rule="campaign")
    assert out is spec
    assert diag is None


def test_refine_analysis_spec_silverman_shrinks_and_crops() -> None:
    spec = fes_spec_from_campaign(
        Path("data/campaigns/studies/ablation_5x11/oneopes_mek1_fzc_iid.yaml"),
    )
    rng = np.random.default_rng(1)
    rows = [
        _CvRow((float(a), float(b)))
        for a, b in rng.normal(loc=[0.5, 0.08], scale=[0.02, 0.003], size=(80, 2))
    ]
    log_w = np.zeros(80)
    out, diag = refine_analysis_spec(spec, rows, log_w, bandwidth_rule="opes_silverman")
    assert diag is not None
    assert out.sigma_2d[0] < spec.sigma_2d[0] or out.sigma_2d[0] < 0.02
    assert out.grid_x[1] - out.grid_x[0] < spec.grid_x[1] - spec.grid_x[0]
