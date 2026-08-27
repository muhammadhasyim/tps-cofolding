"""Tests for OPES kernel-FES quality metrics and decision gate."""

from __future__ import annotations

import math

import numpy as np
import pytest

from tps_cofolding.evaluation.tps.opes_kernel_fes_quality import (
    PrimaryBranch,
    SecondaryBranch,
    classify_kernel_fes_decision_gate,
    compute_epsilon_plateau_metrics,
    compute_kde_norm_consistency,
    kernel_fes_is_quasistatic,
    occupancy_growth_rate,
    occupancy_is_rising,
)


def _synthetic_bias_state(
    *,
    epsilon: float = 0.1,
    centers: list[list[float]] | None = None,
    heights: list[float] | None = None,
) -> dict:
    centers = centers or [[0.2], [0.8]]
    heights = heights or [100.0, 100.0]
    kernels = [
        {"center": c, "sigma": [0.05], "height": h}
        for c, h in zip(centers, heights, strict=True)
    ]
    return {
        "ndim": 1,
        "epsilon": epsilon,
        "zed": 1.0,
        "kde_norm": 200.0,
        "counter": 200.0,
        "biasfactor": 8.0,
        "explore": True,
        "kernel_cutoff": 6.0,
        "fixed_sigma": [0.05],
        "kernels": kernels,
    }


def test_epsilon_plateau_fraction_on_floor_region() -> None:
    state = _synthetic_bias_state(epsilon=1.0, centers=[], heights=[])
    state["kernels"] = []
    state["zed"] = 1.0
    state["kde_norm"] = 1.0
    grid = np.linspace(0.0, 1.0, 5).reshape(-1, 1)
    metrics = compute_epsilon_plateau_metrics(state, grid, tol=1e-2)
    assert metrics["eps_plateau_fraction"] == pytest.approx(1.0, abs=0.05)
    assert metrics["eps_plateau_ceiling_kbt"] == pytest.approx(0.0, abs=1e-6)


def test_epsilon_plateau_fraction_partial_support() -> None:
    state = _synthetic_bias_state(
        epsilon=1e-6,
        centers=[[0.5]],
        heights=[1.0e6],
    )
    grid = np.linspace(0.0, 1.0, 101).reshape(-1, 1)
    metrics = compute_epsilon_plateau_metrics(state, grid, tol=1e-2)
    assert 0.0 < float(metrics["eps_plateau_fraction"]) < 1.0
    assert float(metrics["eps_plateau_ceiling_kbt"]) > 0.0


def test_kde_norm_consistency_near_one_for_hand_built_kernels() -> None:
    state = _synthetic_bias_state(
        centers=[[0.3], [0.7]],
        heights=[100.0, 100.0],
    )
    ratio = compute_kde_norm_consistency(state)
    assert ratio == pytest.approx(1.0, rel=1e-6)


def test_kde_norm_consistency_scales_with_heights() -> None:
    state = _synthetic_bias_state(
        centers=[[0.3], [0.7]],
        heights=[200.0, 200.0],
    )
    ratio = compute_kde_norm_consistency(state)
    assert ratio == pytest.approx(2.0, rel=1e-6)


def test_occupancy_growth_rate_and_rising_flag() -> None:
    steps = [1800, 1900, 2000, 2100]
    occ = [0.05, 0.08, 0.10, 0.13]
    slope = occupancy_growth_rate(steps, occ)
    assert slope > 0.0
    assert occupancy_is_rising(steps, occ)
    flat = [0.10, 0.1005, 0.1002, 0.1001]
    assert not occupancy_is_rising(steps, flat)


def test_kernel_fes_quasistatic_classifier() -> None:
    drifting = [0.1, 0.5, 1.2, 2.0]
    flat = [0.05, 0.06, 0.055, 0.052]
    assert not kernel_fes_is_quasistatic(drifting, min_points=3, tol_kbt=0.5)
    assert kernel_fes_is_quasistatic(flat, min_points=3, tol_kbt=0.5)


@pytest.mark.parametrize(
    ("kwargs", "primary", "secondary"),
    [
        (
            {
                "kernel_fes_quasistatic": False,
                "occupancy_rising": True,
                "occupancy_plateaued": False,
                "eps_plateau_fraction": 0.01,
                "kernel_mbar_max_abs_df": 5.0,
                "kde_norm_consistency": 1.0,
            },
            PrimaryBranch.EXPLORATION_LIMITED,
            SecondaryBranch.NONE,
        ),
        (
            {
                "kernel_fes_quasistatic": False,
                "occupancy_rising": False,
                "occupancy_plateaued": False,
                "eps_plateau_fraction": 0.01,
                "kernel_mbar_max_abs_df": 5.0,
                "kde_norm_consistency": 1.0,
            },
            PrimaryBranch.STUCK,
            SecondaryBranch.NONE,
        ),
        (
            {
                "kernel_fes_quasistatic": True,
                "occupancy_rising": False,
                "occupancy_plateaued": True,
                "eps_plateau_fraction": 0.20,
                "kernel_mbar_max_abs_df": 1.0,
                "kde_norm_consistency": 1.0,
            },
            PrimaryBranch.PHASE_2A_FREEZE,
            SecondaryBranch.RAISE_BARRIER,
        ),
        (
            {
                "kernel_fes_quasistatic": True,
                "occupancy_rising": True,
                "occupancy_plateaued": False,
                "eps_plateau_fraction": 0.01,
                "kernel_mbar_max_abs_df": 4.0,
                "kde_norm_consistency": 1.0,
            },
            PrimaryBranch.BIAS_STATIC_STILL_EXPLORING,
            SecondaryBranch.PHASE_2B_PER_GROUP,
        ),
        (
            {
                "kernel_fes_quasistatic": True,
                "occupancy_rising": False,
                "occupancy_plateaued": True,
                "eps_plateau_fraction": 0.01,
                "kernel_mbar_max_abs_df": 1.0,
                "kde_norm_consistency": 1.0,
            },
            PrimaryBranch.PHASE_2A_FREEZE,
            SecondaryBranch.KERNEL_FES_DEFENSIBLE,
        ),
    ],
)
def test_decision_gate_classifier(
    kwargs: dict,
    primary: PrimaryBranch,
    secondary: SecondaryBranch,
) -> None:
    result = classify_kernel_fes_decision_gate(**kwargs)
    assert result.primary == primary
    assert result.secondary == secondary
    assert result.rationale
