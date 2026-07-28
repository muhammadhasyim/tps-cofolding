"""Tests for auto-scaled FES grids, bandwidths, and density-floor masking."""

from __future__ import annotations

import numpy as np

from tps_cofolding.evaluation.tps.model_cv_fes import (
    compute_model_fes_1d,
    compute_model_fes_2d,
    resolve_effective_grid_and_sigma,
)
from tps_cofolding.evaluation.tps.oneopes_fes import ReplicaCVSample


def test_resolve_effective_grid_shrinks_when_configured_too_wide() -> None:
    samples = np.array([[0.2], [0.25], [0.3], [0.22], [0.28]], dtype=np.float64)
    out = resolve_effective_grid_and_sigma(
        samples,
        grid_min=[0.0],
        grid_max=[6.0],
        n_bins=[50],
        sigma=[0.15],
        width_ratio_threshold=3.0,
    )
    assert out["grid_was_auto_scaled"] is True
    assert (out["grid_max"][0] - out["grid_min"][0]) < 1.0
    assert out["grid_max"][0] < 1.0
    assert out["configured_grid_min"] == [0.0]
    assert out["configured_grid_max"] == [6.0]


def test_resolve_effective_sigma_uses_silverman_when_too_small() -> None:
    rng = np.random.default_rng(0)
    samples = rng.normal(loc=1.0, scale=0.2, size=(200, 1))
    out = resolve_effective_grid_and_sigma(
        samples,
        grid_min=[0.0],
        grid_max=[2.0],
        n_bins=[100],
        sigma=[0.001],  # << bin width
        width_ratio_threshold=100.0,  # do not shrink grid
    )
    assert out["sigma_was_auto_scaled"] is True
    assert out["sigma"][0] > 0.01
    assert out["configured_sigma"] == [0.001]


def test_compute_model_fes_1d_masks_empty_regions() -> None:
    rows = [
        ReplicaCVSample(
            replica_idx=0,
            mc_step=i + 1,
            cv=(0.2 + 0.01 * (i % 3),),
            explore_bias_kbt=0.1,
            log_path_weight=0.0,
            replica_score_scale=1.0,
            tempering_mode="score_tempering",
        )
        for i in range(40)
    ]
    out = compute_model_fes_1d(
        rows,
        cv_name="x",
        stored_cv_names=["x"],
        kbt=2.5,
        grid_min=0.0,
        grid_max=6.0,
        n_bins=80,
        sigma=0.05,
        burnin_fraction=0.0,
        tempering_mode="score_tempering",
        auto_scale_grid=True,
        density_floor_kbt=20.0,
    )
    assert out["grid_was_auto_scaled"] is True
    assert np.isfinite(out["fes_kbt"]).any()
    assert np.isnan(out["fes_kbt"]).any() or float(np.nanmax(out["fes_kbt"])) <= 20.0 + 1e-6
    assert "configured_grid_min" in out
    assert "effective_sigma" in out or "sigma" in out


def test_compute_model_fes_2d_reports_configured_vs_effective() -> None:
    rows = [
        ReplicaCVSample(
            replica_idx=i % 2,
            mc_step=i + 1,
            cv=(0.5 + 0.02 * (i % 5), 0.8 + 0.02 * (i % 4)),
            explore_bias_kbt=0.2,
            log_path_weight=0.0,
            replica_score_scale=1.0 if i % 2 == 0 else 0.9,
            tempering_mode="score_tempering",
        )
        for i in range(60)
    ]
    out = compute_model_fes_2d(
        rows,
        cv_x="a",
        cv_y="b",
        stored_cv_names=["a", "b"],
        kbt=2.5,
        grid_min=[0.0, 0.0],
        grid_max=[6.0, 6.0],
        n_bins=[40, 40],
        sigma=[0.001, 0.001],
        burnin_fraction=0.0,
        tempering_mode="score_tempering",
        auto_scale_grid=True,
        density_floor_kbt=20.0,
    )
    assert out["grid_was_auto_scaled"] is True
    assert out["sigma_was_auto_scaled"] is True
    assert out["configured_grid_max"] == [6.0, 6.0]
    assert out["sigma"][0] > 0.001
