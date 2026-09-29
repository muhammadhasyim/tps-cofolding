"""Tests for OPES/Silverman analysis bandwidth selection."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from tps_cofolding.evaluation.tps.fes_bandwidth import (
    analysis_bandwidth_from_samples,
    analysis_grid_from_samples,
    opes_silverman_bandwidth,
    weighted_cv_std,
    weights_from_log_w,
)
from tps_cofolding.physics.bias.opes_gpu import TorchOPESBias
from tps_cofolding.physics.bias.opes_postprocess.fes_reweight import (
    effective_sample_size_np,
    fes_reweight_grid_kbt,
)
from tps_cofolding.physics.bias.opes_postprocess.fes_state import meshgrid_2d


def test_opes_silverman_bandwidth_d2_is_n_to_minus_one_sixth() -> None:
    sigma0 = np.array([0.12, 0.08], dtype=np.float64)
    n_eff = 10_000.0
    expected = sigma0 * (n_eff * (2.0 + 2.0) / 4.0) ** (-1.0 / 6.0)
    got = opes_silverman_bandwidth(sigma0, n_eff=n_eff, ndim=2)
    np.testing.assert_allclose(got, expected)


def test_opes_silverman_matches_torch_opes_rescale() -> None:
    sigma0 = np.array([0.12, 0.12], dtype=np.float64)
    n_eff = 2_500.0
    kernel = TorchOPESBias(
        ndim=2,
        barrier=10.0,
        biasfactor=10.0,
        pace=1,
        adaptive_sigma=False,
        fixed_sigma=sigma0.tolist(),
        sigma_min=0.0,
        sigma_max=0.0,
        device=torch.device("cpu"),
    )
    kernel.sum_weights = torch.tensor(n_eff - 1.0, dtype=kernel.dtype)
    kernel.sum_weights2 = torch.tensor(1.0, dtype=kernel.dtype)
    # ((1+sw)^2)/(1+sw2) = n_eff^2 / 2 when sw2=1 and 1+sw = n_eff.
    # Force size == n_eff via explore=False path: set sw2 so (1+sw)^2/(1+sw2)=n_eff.
    sw = n_eff - 1.0
    kernel.sum_weights = torch.tensor(sw, dtype=kernel.dtype)
    kernel.sum_weights2 = torch.tensor((1.0 + sw) ** 2 / n_eff - 1.0, dtype=kernel.dtype)
    kernel.sigma_min = torch.zeros(2, dtype=kernel.dtype)
    kernel.sigma_max = torch.zeros(2, dtype=kernel.dtype)
    ref = kernel._silverman_rescale(torch.as_tensor(sigma0, dtype=kernel.dtype))
    got = opes_silverman_bandwidth(sigma0, n_eff=n_eff, ndim=2)
    np.testing.assert_allclose(got, ref.detach().cpu().numpy(), rtol=1e-6)


def test_weighted_cv_std_uniform_matches_np() -> None:
    rng = np.random.default_rng(0)
    cv = rng.normal(size=(200, 2))
    log_w = np.zeros(200)
    std = weighted_cv_std(cv, log_w)
    np.testing.assert_allclose(std, cv.std(axis=0, ddof=0), rtol=1e-12)


def test_analysis_bandwidth_applies_span_floor() -> None:
    cv = np.array([[0.0, 0.0], [1e-6, 1e-6]], dtype=np.float64)
    log_w = np.zeros(2)
    sigma, diag = analysis_bandwidth_from_samples(
        cv, log_w, ndim=2, floor_frac_of_span=0.1,
    )
    span = np.array([1e-6, 1e-6])
    assert np.all(sigma >= 0.1 * span - 1e-18)
    assert diag.n_eff == pytest.approx(2.0)
    assert diag.sigma_used.shape == (2,)


def test_analysis_grid_resolves_sigma() -> None:
    rng = np.random.default_rng(1)
    cv = rng.normal(loc=[0.5, 2.3], scale=[0.01, 0.02], size=(500, 2))
    log_w = np.zeros(500)
    sigma, _diag = analysis_bandwidth_from_samples(cv, log_w, ndim=2)
    grid_x, grid_y, n_bins = analysis_grid_from_samples(cv, log_w, sigma)
    bin_x = (grid_x[1] - grid_x[0]) / n_bins
    bin_y = (grid_y[1] - grid_y[0]) / n_bins
    assert bin_x <= float(sigma[0]) / 3.0 + 1e-12
    assert bin_y <= float(sigma[1]) / 3.0 + 1e-12
    lo = np.percentile(cv[:, 0], 0.5)
    hi = np.percentile(cv[:, 0], 99.5)
    assert grid_x[0] < lo
    assert grid_x[1] > hi


def test_silverman_resolves_bimodal_campaign_does_not() -> None:
    rng = np.random.default_rng(2)
    left = rng.normal(loc=[-0.4, 0.0], scale=0.04, size=(400, 2))
    right = rng.normal(loc=[0.4, 0.0], scale=0.04, size=(400, 2))
    cv = np.vstack([left, right])
    log_w = np.zeros(cv.shape[0])
    sigma_good, _diag = analysis_bandwidth_from_samples(cv, log_w, ndim=2)
    sigma_bad = np.array([0.6, 0.6], dtype=np.float64)
    axis = np.linspace(-1.0, 1.0, 81)
    flat, shape = meshgrid_2d(axis, axis)
    grid_t = torch.as_tensor(flat, dtype=torch.float64)
    sample_t = torch.as_tensor(cv, dtype=torch.float64)
    bias_t = torch.zeros(cv.shape[0], dtype=torch.float64)

    fes_good = fes_reweight_grid_kbt(
        grid_t, sample_t, bias_t, torch.as_tensor(sigma_good, dtype=torch.float64),
    ).numpy().reshape(shape)
    fes_bad = fes_reweight_grid_kbt(
        grid_t, sample_t, bias_t, torch.as_tensor(sigma_bad, dtype=torch.float64),
    ).numpy().reshape(shape)

    mid = 40
    left_i, right_i = 24, 56
    # Along y=0 row (mid), two wells should be deeper than the barrier.
    barrier_good = float(fes_good[mid, mid])
    well_good = min(float(fes_good[mid, left_i]), float(fes_good[mid, right_i]))
    barrier_bad = float(fes_bad[mid, mid])
    well_bad = min(float(fes_bad[mid, left_i]), float(fes_bad[mid, right_i]))
    assert barrier_good - well_good > 1.5
    assert barrier_bad - well_bad < 0.5


def test_sigma0_from_iid_dump_is_machine_readable() -> None:
    from scripts.derive_oneopes_sigma_from_checkpoints import sigma0_from_iid_dump

    rng = np.random.default_rng(3)
    samples = []
    for xy in rng.normal(loc=[0.5, 0.8], scale=[0.01, 0.02], size=(80, 2)):
        samples.append({"cv": [float(xy[0]), float(xy[1])], "replica_idx": 0, "mc_step": 1})
    rec = sigma0_from_iid_dump(
        {"dump_cvs": ["cv_x", "cv_y"], "samples": samples},
    )
    assert rec["cv_names"] == ["cv_x", "cv_y"]
    assert rec["sigma0"][0] == pytest.approx(0.01, rel=0.4)
    assert rec["sigma_min"][0] == pytest.approx(0.2 * rec["sigma0"][0])
    assert rec["n_bins"][0] >= 32
    assert rec["grid_min"][0] < 0.5 < rec["grid_max"][0]


def test_weights_from_log_w_drops_nonfinite() -> None:
    log_w = np.array([0.0, -np.inf, np.nan, 1.0])
    w = weights_from_log_w(log_w)
    assert w.shape == (4,)
    assert w[1] == 0.0
    assert w[2] == 0.0
    assert effective_sample_size_np(w[w > 0]) == pytest.approx(2.0, rel=0.2)
