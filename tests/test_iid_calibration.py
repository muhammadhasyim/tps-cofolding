"""Tests for i.i.d. CV summary and OPES calibration helpers."""

from __future__ import annotations

import math

import numpy as np
import pytest

from scripts.sample_boltz_iid_cvs import append_cv_samples, resolve_sample_target
from tps_cofolding.physics.bias.calibration import (
    apply_calibration_to_campaign,
    build_iid_cv_summary,
    check_broken_rmsd_to_state_references,
    derive_opes_calibration,
    dump_sigma_from_grid,
    grid_from_percentiles,
    hottest_score_scale_from_campaign,
    recommended_opes_production_params,
    sigma_from_std,
)
from tps_cofolding.physics.bias.opes_gpu import TorchOPESBias


def test_build_iid_cv_summary_percentiles() -> None:
    rng = np.random.default_rng(0)
    arr = rng.normal(loc=[1.0, 2.0], scale=[0.1, 0.2], size=(1000, 2))
    summary = build_iid_cv_summary(
        arr,
        cv_names=["a", "b"],
        yaml="/tmp/test.yaml",
        elapsed_s=1.5,
        seed=42,
        device="cpu",
        n_target=1000,
        score_scale=0.6,
    )
    assert summary["n_samples"] == 1000
    assert summary["cv_names"] == ["a", "b"]
    assert "cv_percentiles" in summary
    for level in (1, 5, 50, 95, 99):
        key = f"p{level}"
        assert key in summary["cv_percentiles"]
        assert len(summary["cv_percentiles"][key]) == 2
    assert summary["score_scale"] == pytest.approx(0.6)
    assert summary["cv_std"][0] == pytest.approx(float(arr[:, 0].std()), rel=1e-6)


def test_sigma_from_std_and_grid_from_percentiles() -> None:
    sigma, sigma_min = sigma_from_std([0.02, 0.05], sigma_min_frac=0.3)
    assert sigma == pytest.approx([0.02, 0.05])
    assert sigma_min == pytest.approx([0.006, 0.015])

    gmin, gmax = grid_from_percentiles([0.5, 1.0], [2.5, 3.0], pad=0.2)
    assert gmin == pytest.approx([0.3, 0.8])
    assert gmax == pytest.approx([2.7, 3.2])

    ds = dump_sigma_from_grid(gmin, gmax, [80, 80])
    assert ds[0] == pytest.approx((2.7 - 0.3) / 80.0)
    assert ds[1] == pytest.approx((3.2 - 0.8) / 80.0)


def test_broken_reference_guard() -> None:
    msg = check_broken_rmsd_to_state_references(
        ["rmsd_to_state1", "rmsd_to_state2"],
        [5.0, 5.1],
    )
    assert msg is not None
    assert "broken" in msg.lower()

    ok = check_broken_rmsd_to_state_references(
        ["rmsd_to_state1", "rmsd_to_state2"],
        [5.0, 0.5],
    )
    assert ok is None


def test_derive_opes_calibration_happy_path() -> None:
    calib = derive_opes_calibration(
        cv_names=["d_a", "d_b"],
        narrow_std=[0.019, 0.037],
        broad_percentiles={
            "p1": [4.9, 2.6],
            "p50": [6.3, 2.8],
            "p99": [6.9, 6.9],
        },
        biasfactor=8.0,
        pad=0.2,
    )
    assert calib["bias"]["sigma"] == pytest.approx([0.019, 0.037])
    assert calib["fes"]["dump_grid_min"] == pytest.approx([4.7, 2.4])
    assert calib["diagnostics"]["effective_sigma_sqrt_gamma"][0] == pytest.approx(
        0.019 * math.sqrt(8.0),
    )


def test_derive_opes_calibration_raises_on_broken_refs() -> None:
    with pytest.raises(ValueError, match="broken"):
        derive_opes_calibration(
            cv_names=["rmsd_to_state1", "rmsd_to_state2"],
            narrow_std=[0.5, 0.5],
            broad_percentiles={
                "p1": [4.5, 4.5],
                "p50": [5.0, 5.0],
                "p99": [5.5, 5.5],
            },
            biasfactor=8.0,
        )


def test_apply_calibration_injects_nlist_production_defaults() -> None:
    campaign = {
        "bias": {
            "params": {"barrier": 40.0, "biasfactor": 8.0},
        },
        "study": {"fes": {"dump_cvs": ["a", "b"]}},
    }
    calib = derive_opes_calibration(
        cv_names=["a", "b"],
        narrow_std=[0.02, 0.03],
        broad_percentiles={
            "p1": [0.5, 0.6],
            "p50": [1.0, 1.1],
            "p99": [2.0, 2.1],
        },
        biasfactor=8.0,
    )
    patched = apply_calibration_to_campaign(campaign, calib)
    params = patched["bias"]["params"]
    assert params["nlist"] is True
    assert params["nlist_parameters"] == [3.0, 0.5]
    assert params["sigma"] == calib["bias"]["sigma"]


def test_recommended_opes_production_params() -> None:
    params = recommended_opes_production_params()
    assert params["nlist"] is True
    assert params["nlist_parameters"] == [3.0, 0.5]


def test_hottest_score_scale_from_campaign() -> None:
    campaign = {
        "replicas": {
            "configs": [
                {"kbt": 2.5, "score_scale": 1.0},
                {"kbt": 2.5, "score_scale": 0.6},
            ],
        },
    }
    assert hottest_score_scale_from_campaign(campaign) == pytest.approx(0.6)


def test_explore_sigma_gamma_contract() -> None:
    """YAML sigma is raw basin std; explore mode scales by sqrt(gamma) internally."""
    raw = 0.12
    gamma = 8.0
    bias = TorchOPESBias(
        ndim=2,
        kbt=2.4943398,
        barrier=40.0,
        biasfactor=gamma,
        fixed_sigma=[raw, raw],
        explore=True,
        device="cpu",
    )
    expected = raw * math.sqrt(gamma)
    assert float(bias.sigma_0[0].item()) == pytest.approx(expected)
    assert float(bias.sigma_0[1].item()) == pytest.approx(expected)


def test_append_cv_samples_creates_and_resumes(tmp_path) -> None:
    path = tmp_path / "cv_samples.npy"
    first = np.asarray([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64)
    stacked = append_cv_samples(path, first)
    assert stacked.shape == (2, 2)
    second = np.asarray([[5.0, 6.0]], dtype=np.float64)
    stacked2 = append_cv_samples(path, second)
    assert stacked2.shape == (3, 2)


def test_resolve_sample_target_zero_means_unbounded() -> None:
    assert resolve_sample_target(0) is None
    assert resolve_sample_target(-1) is None
    assert resolve_sample_target(128) == 128
