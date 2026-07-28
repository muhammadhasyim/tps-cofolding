"""Tests for chignolin IID vs OneOPES Hill-plane comparison plots."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from scripts.plot_chignolin_iid_vs_oneopes_hill import (
    fes_from_hist2d,
    inlier_mask_sigma,
    load_opes_hill_fes_json,
    tight_limits_from_samples,
    write_comparison_figures,
)


def test_tight_limits_from_samples_pads_around_cloud() -> None:
    rng = np.random.default_rng(0)
    xy = np.column_stack(
        [
            6.37 + 0.02 * rng.standard_normal(200),
            2.77 + 0.02 * rng.standard_normal(200),
        ]
    )
    # One extreme outlier should not dominate the zoom box.
    xy = np.vstack([xy, np.asarray([[6.37, 20.0]])])
    (xmin, xmax), (ymin, ymax) = tight_limits_from_samples(xy[:, 0], xy[:, 1], pad_frac=0.25)
    assert xmin < 6.37 < xmax
    assert ymin < 2.77 < ymax
    assert (xmax - xmin) < 1.0
    assert (ymax - ymin) < 1.0
    assert ymax < 5.0


def test_inlier_mask_sigma_drops_far_outliers() -> None:
    rng = np.random.default_rng(3)
    x = 6.37 + 0.02 * rng.standard_normal(500)
    y = 2.77 + 0.02 * rng.standard_normal(500)
    x = np.append(x, 6.37)
    y = np.append(y, 4.5)
    keep = inlier_mask_sigma(x, y, n_sigma=2.5)
    assert keep[:-1].mean() > 0.95
    assert not keep[-1]


def test_fes_from_hist2d_masks_singleton_bins() -> None:
    x = np.asarray([6.4, 6.4, 6.4, 6.4, 6.1], dtype=np.float64)
    y = np.asarray([2.8, 2.8, 2.8, 2.8, 2.5], dtype=np.float64)
    _, _, fes = fes_from_hist2d(
        x,
        y,
        grid_min=(6.0, 2.4),
        grid_max=(6.8, 3.2),
        n_bins=(8, 8),
        min_count=3,
    )
    # Singleton outlier bin must be masked.
    assert np.isnan(fes).any()
    assert np.isfinite(fes).any()


def test_fes_from_hist2d_has_minimum_near_mode() -> None:
    rng = np.random.default_rng(1)
    x = 6.4 + 0.03 * rng.standard_normal(500)
    y = 2.8 + 0.03 * rng.standard_normal(500)
    xc, yc, fes = fes_from_hist2d(
        x,
        y,
        grid_min=(6.0, 2.4),
        grid_max=(6.8, 3.2),
        n_bins=(40, 40),
    )
    iy, ix = np.unravel_index(np.nanargmin(fes), fes.shape)
    assert abs(xc[ix] - 6.4) < 0.15
    assert abs(yc[iy] - 2.8) < 0.15


def test_write_comparison_figures_three_variants(tmp_path: Path) -> None:
    rng = np.random.default_rng(2)
    iid = np.column_stack(
        [
            6.37 + 0.02 * rng.standard_normal(300),
            2.77 + 0.015 * rng.standard_normal(300),
        ]
    )
    gx = np.linspace(0.0, 50.0, 51)
    gy = np.linspace(0.0, 50.0, 51)
    XX, YY = np.meshgrid(gx, gy, indexing="xy")
    # Synthetic OPES FES: broad well near (7, 3.5)
    fes_op = 0.02 * ((XX - 7.0) ** 2 + (YY - 3.5) ** 2)
    fes_op = fes_op - fes_op.min()
    opes_json = tmp_path / "model_fes_2d_hill_plane.json"
    opes_json.write_text(
        json.dumps(
            {
                "cv_x": "d_asp3n_gly7o",
                "cv_y": "d_asp3n_thr8o",
                "grid_x": gx.tolist(),
                "grid_y": gy.tolist(),
                "fes_kbt": fes_op.tolist(),
            }
        ),
        encoding="utf-8",
    )
    opes = load_opes_hill_fes_json(opes_json)
    out_dir = tmp_path / "figs"
    paths = write_comparison_figures(
        iid_xy=iid,
        opes=opes,
        out_dir=out_dir,
        cv_names=("d_asp3n_gly7o", "d_asp3n_thr8o"),
        iid_n_bins=(32, 32),
        vmax=12.0,
        dpi=80,
    )
    assert paths["v1_iid_zoom"].is_file()
    assert paths["v2_shared_zoom"].is_file()
    assert paths["v3_zoom_out"].is_file()
    meta = json.loads((out_dir / "comparison_summary.json").read_text(encoding="utf-8"))
    assert meta["variants"]["v2"]["shared_zoom_axes"] is True
    assert meta["variants"]["v2"]["shared_vmax"] == meta["zoom_vmax"]
    assert meta["variants"]["v3"]["shared_opes_axes"] is True
    assert meta["variants"]["v3"]["vmax"] == meta["vmax"]
    assert meta["n_in_zoom_box"] >= 250
    # Zoom box must be much smaller than OPES full box.
    z = meta["iid_zoom_limits"]
    o = meta["opes_full_limits"]
    assert (z["x"][1] - z["x"][0]) < 0.25 * (o["x"][1] - o["x"][0])
    # v2 uses the IID zoom window on both panels.
    assert meta["variants"]["v2"]["panels"] == ["iid_zoom", "opes_same_zoom"]
