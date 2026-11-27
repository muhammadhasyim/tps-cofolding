"""TorchOPESBias against stored PLUMED OPES outputs.

The ``*_torch_vs_golden`` tests drive the torch OPES with a fixed CV stream and compare its bias with the bias a
live PLUMED run of the same scenario returned, stored as ``bias_grid`` in ``golden/*.npz``. Nothing here needs
PLUMED at run time.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from tps_cofolding.enhanced.opes.bias import TorchOPESBias

from tests.parity.opes_reference_utils import (
    TOL_BIAS,
    TOL_KDE,
    TOL_SCALAR,
    ParityScenario,
    assert_arrays_close,
    assert_scalars_close,
    bias_grid_torch,
    build_torch_bias,
    default_scenarios,
    drive_cv_stream_torch,
    golden_path,
    load_golden,
    make_bias_grid_1d,
    plant_kernels_torch,
    scalars_torch,
)

pytestmark = [pytest.mark.parity]


def _scenario(name: str) -> ParityScenario:
    for sc in default_scenarios():
        if sc.name == name:
            return sc
    raise KeyError(name)


@pytest.mark.parametrize("ndim", [1, 2])
def test_stage_a_frozen_kernel_kde_parity(ndim: int) -> None:
    """Stage A: identical planted kernels -> bias grid near bit-exact."""
    if ndim == 1:
        centers = [(0.2,), (0.5,), (0.75,)]
        sigmas = [(0.08,), (0.1,), (0.09,)]
    else:
        centers = [(0.3, 1.0), (0.6, 0.8)]
        sigmas = [(0.1, 0.1), (0.12, 0.08)]
    heights = [1.0] * len(centers)

    bias = TorchOPESBias(ndim=ndim, kbt=2.4943398, barrier=5.0, biasfactor=10.0, device="cpu")
    plant_kernels_torch(bias, centers, sigmas, heights)

    if ndim == 1:
        grid = make_bias_grid_1d(0.0, 1.0, 51)
    else:
        xs = torch.linspace(0.2, 0.8, 7)
        ys = torch.linspace(0.7, 1.3, 7)
        gx, gy = torch.meshgrid(xs, ys, indexing="ij")
        grid = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=1)

    v = bias_grid_torch(bias, grid)
    # Self-consistency: bias_grid vs evaluate at grid points.
    direct = np.array([float(bias.evaluate(grid[i]).item()) for i in range(grid.shape[0])])
    assert_arrays_close(v, direct, label="bias_grid vs evaluate", **TOL_KDE)


@pytest.mark.skipif(not golden_path("stage_b_fixed_sigma_no_zed").is_file(), reason="golden missing")
def test_stage_b_torch_vs_golden() -> None:
    """Stage B regression lock without live PLUMED."""
    import json

    scenario = _scenario("stage_b_fixed_sigma_no_zed")
    golden = load_golden(golden_path(scenario.name))
    torch_bias = build_torch_bias(scenario)
    drive_cv_stream_torch(torch_bias, scenario)
    grid = make_bias_grid_1d(0.05, 0.45, 41)
    v_torch = bias_grid_torch(torch_bias, grid)
    assert_arrays_close(v_torch, golden["bias_grid"], label="golden bias grid", **TOL_BIAS)
    ref_scalars = golden.get("scalars", {})
    if isinstance(ref_scalars, str):
        import json
        ref_scalars = json.loads(ref_scalars)
    assert_scalars_close(scalars_torch(torch_bias), ref_scalars, **TOL_SCALAR)


@pytest.mark.skipif(not golden_path("stage_c_adaptive_zed_metad").is_file(), reason="golden missing")
def test_stage_c_torch_vs_golden() -> None:
    """Stage C regression lock without live PLUMED."""
    scenario = _scenario("stage_c_adaptive_zed_metad")
    golden = load_golden(golden_path(scenario.name))
    torch_bias = build_torch_bias(scenario)
    drive_cv_stream_torch(torch_bias, scenario)
    v_torch = bias_grid_torch(torch_bias, make_bias_grid_1d(0.05, 0.45, 41))
    assert_arrays_close(v_torch, golden["bias_grid"], label="golden bias grid stage_c", **TOL_BIAS)


@pytest.mark.skipif(not golden_path("stage_d_explore_adaptive").is_file(), reason="golden missing")
def test_stage_d_torch_vs_golden() -> None:
    """Stage D golden regression (relaxed explore merge/Zed tolerance)."""
    scenario = _scenario("stage_d_explore_adaptive")
    golden = load_golden(golden_path(scenario.name))
    torch_bias = build_torch_bias(scenario)
    drive_cv_stream_torch(torch_bias, scenario)
    v_torch = bias_grid_torch(torch_bias, make_bias_grid_1d(0.05, 0.45, 41))
    assert_arrays_close(
        v_torch,
        golden["bias_grid"],
        label="golden bias grid stage_d",
        **TOL_BIAS,
    )


@pytest.mark.skipif(not golden_path("stage_b_2d_fixed_sigma").is_file(), reason="golden missing")
def test_stage_b_2d_torch_vs_golden() -> None:
    """Stage B on two CVs, on the grid points stored with the PLUMED bias."""
    scenario = _scenario("stage_b_2d_fixed_sigma")
    golden = load_golden(golden_path(scenario.name))
    torch_bias = build_torch_bias(scenario)
    drive_cv_stream_torch(torch_bias, scenario)
    grid = torch.as_tensor(golden["grid"], dtype=torch.float64)
    v_torch = bias_grid_torch(torch_bias, grid)
    assert_arrays_close(v_torch, golden["bias_grid"], label="golden bias grid stage_b_2d", **TOL_BIAS)


def test_default_biasfactor_is_barrier_over_kbt() -> None:
    """Default biasfactor matches PLUMED OPESmetad.cpp:388 (BARRIER/kBT)."""
    kbt = 2.4943398
    barrier = 5.0
    bias = TorchOPESBias(barrier=barrier, kbt=kbt, device="cpu")
    assert bias.biasfactor == pytest.approx(barrier / kbt, rel=1e-6, abs=1e-3)


def test_merge_kernel_at_uses_min_image_for_periodic_cvs() -> None:
    """Periodic merge uses min-image center (PLUMED OPESmetad.cpp:1685-1697)."""
    import math

    bias = TorchOPESBias(
        ndim=1,
        kbt=1.0,
        biasfactor=10.0,
        compression_threshold=2.0,
        cv_period=2 * math.pi,
        device="cpu",
    )
    c_near_pi = torch.tensor([math.pi - 0.05], dtype=torch.float64)
    c_near_neg_pi = torch.tensor([-math.pi + 0.05], dtype=torch.float64)
    sigma = torch.tensor([0.5], dtype=torch.float64)
    bias._add_kernel(c_near_pi, sigma, 1.0)
    bias._merge_kernel_at(0, c_near_neg_pi, sigma, 1.0)
    merged = float(bias.centers[0, 0])
    assert abs(merged - (math.pi - 0.05)) < 0.15 or abs(merged + (math.pi - 0.05)) < 0.15


def test_fixed_sigma_no_shrink_skips_silverman() -> None:
    """FIXED_SIGMA skips Silverman rescaling (PLUMED OPESmetad.cpp:1081-1091)."""
    bias = TorchOPESBias(
        ndim=1,
        kbt=1.0,
        barrier=5.0,
        biasfactor=10.0,
        fixed_sigma=0.2,
        fixed_sigma_no_shrink=True,
        device="cpu",
    )
    sigma = bias._deposition_sigma()
    assert float(sigma[0]) == pytest.approx(0.2, rel=1e-6, abs=1e-9)


def test_save_load_roundtrip_adaptive_state(tmp_path: Path) -> None:
    """Adaptive sigma accumulators survive save/load restart."""
    bias = TorchOPESBias(
        ndim=1,
        kbt=2.4943398,
        barrier=5.0,
        biasfactor=10.0,
        adaptive_sigma=True,
        device="cpu",
    )
    for step, cv_val in enumerate([0.1, 0.2, 0.25, 0.3], start=1):
        bias.update(torch.tensor([cv_val], dtype=torch.float64), step)
    assert bias.adaptive_counter > 0
    assert float(bias.av_M2.sum()) > 0.0
    sigma_before = bias.sigma_0.clone()

    path = tmp_path / "adaptive_state.json"
    bias.save_state(path)
    restored = TorchOPESBias.load_state(path, device="cpu")
    assert restored.adaptive_counter == bias.adaptive_counter
    torch.testing.assert_close(restored.av_cv, bias.av_cv)
    torch.testing.assert_close(restored.av_M2, bias.av_M2)
    assert restored.sigma_0.tolist() == pytest.approx(sigma_before.tolist())


def test_golden_files_committed() -> None:
    """Every stored PLUMED reference is in the tree, so no comparison above can skip."""
    missing = [sc.name for sc in default_scenarios() if not golden_path(sc.name).is_file()]
    assert not missing, f"stored PLUMED references missing: {missing}"
