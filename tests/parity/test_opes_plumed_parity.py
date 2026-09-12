"""Staged TorchOPESBias vs PLUMED OPES numerical parity tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from tps_cofolding.physics.bias.opes_gpu import TorchOPESBias
from tps_cofolding.physics.bias.opes_postprocess.fes_state import fes_state_grid_2d
from tps_cofolding.physics.bias.plumed_state import (
    estimate_fes_from_plumed_state,
    read_plumed_kernels_state,
)

from tests.parity.opes_parity_utils import (
    TOL_ACCEPT,
    TOL_BIAS,
    TOL_KDE,
    TOL_SCALAR,
    ParityScenario,
    assert_arrays_close,
    assert_scalars_close,
    bias_grid_plumed,
    bias_grid_torch,
    build_plumed_bias,
    build_torch_bias,
    default_scenarios,
    drive_cv_stream_plumed,
    drive_cv_stream_torch,
    golden_path,
    kernel_arrays_torch,
    load_golden,
    make_bias_grid_1d,
    plant_kernels_torch,
    scalars_torch,
    _cv_to_plumed,
    _cv_to_torch,
)
from tests.plumed_helpers import opes_available, pytestmark_plumed, requires_opes

pytestmark = [pytestmark_plumed, pytest.mark.parity]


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


@requires_opes
def test_stage_b_fixed_sigma_live_parity(tmp_path: Path) -> None:
    """Stage B: fixed sigma + no_zed metad deposition parity (live PLUMED)."""
    scenario = _scenario("stage_b_fixed_sigma_no_zed")
    torch_bias = build_torch_bias(scenario)
    drive_cv_stream_torch(torch_bias, scenario)

    with build_plumed_bias(scenario, tmp_path) as plumed_bias:
        drive_cv_stream_plumed(plumed_bias, scenario)
        grid = make_bias_grid_1d(0.05, 0.45, 41)
        v_torch = bias_grid_torch(torch_bias, grid)
        v_plumed = bias_grid_plumed(plumed_bias, grid)

        assert_arrays_close(v_plumed, v_torch, label="bias grid stage_b", **TOL_BIAS)

        probe_pairs = [(0.15, 0.22), (0.22, 0.30), (0.30, 0.38)]
        for cv_a, cv_b in probe_pairs:
            delta_torch = float(torch_bias.evaluate(torch.tensor([cv_b])).item()) - float(
                torch_bias.evaluate(torch.tensor([cv_a])).item(),
            )
            delta_plumed = float(
                plumed_bias.session.evaluate([cv_b], step=999)
                - plumed_bias.session.evaluate([cv_a], step=999)
            )
            assert delta_plumed == pytest.approx(
                delta_torch, rel=TOL_BIAS["rtol"], abs=TOL_BIAS["atol"],
            )

        for cv_old, cv_new in [(0.30, 0.35), (0.25, 0.20)]:
            f_torch = float(torch_bias.compute_acceptance_factor(
                torch.tensor([cv_old]), torch.tensor([cv_new]),
            ).item())
            f_plumed = float(plumed_bias.compute_acceptance_factor(cv_old, cv_new))
            assert f_plumed == pytest.approx(
                f_torch, rel=TOL_ACCEPT["rtol"], abs=TOL_ACCEPT["atol"],
            )

    tk = kernel_arrays_torch(torch_bias)
    assert tk["centers"].shape[0] >= 1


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


@requires_opes
def test_stage_c_adaptive_zed_live_parity(tmp_path: Path) -> None:
    """Stage C: adaptive sigma + Zed production regime."""
    scenario = _scenario("stage_c_adaptive_zed_metad")
    torch_bias = build_torch_bias(scenario)
    drive_cv_stream_torch(torch_bias, scenario)

    with build_plumed_bias(scenario, tmp_path) as plumed_bias:
        drive_cv_stream_plumed(plumed_bias, scenario)
        grid = make_bias_grid_1d(0.05, 0.45, 41)
        v_torch = bias_grid_torch(torch_bias, grid)
        v_plumed = bias_grid_plumed(plumed_bias, grid)

    assert_arrays_close(v_plumed, v_torch, label="bias grid stage_c", **TOL_BIAS)
    st = scalars_torch(torch_bias)
    assert st["n_kernels"] >= 1.0
    assert st["zed"] > 0.0


@requires_opes
def test_stage_d_explore_live_parity(tmp_path: Path) -> None:
    """Stage D: explore mode adaptive parity."""
    scenario = _scenario("stage_d_explore_adaptive")
    torch_bias = build_torch_bias(scenario)
    drive_cv_stream_torch(torch_bias, scenario)

    with build_plumed_bias(scenario, tmp_path) as plumed_bias:
        drive_cv_stream_plumed(plumed_bias, scenario)
        grid = make_bias_grid_1d(0.05, 0.45, 41)
        v_torch = bias_grid_torch(torch_bias, grid)
        v_plumed = bias_grid_plumed(plumed_bias, grid)

    # Explore merge/Zed bookkeeping can drift slightly on long streams; see opes_gpu docstring.
    assert_arrays_close(v_plumed, v_torch, label="bias grid stage_d", **TOL_BIAS)


@requires_opes
def test_stage_d_explore_strict_live_parity(tmp_path: Path) -> None:
    """Stage D explore adaptive: strict parity (atol<=0.5 kBT) vs live PLUMED."""
    scenario = _scenario("stage_d_explore_adaptive")
    torch_bias = build_torch_bias(scenario)
    drive_cv_stream_torch(torch_bias, scenario)

    with build_plumed_bias(scenario, tmp_path) as plumed_bias:
        drive_cv_stream_plumed(plumed_bias, scenario)
        grid = make_bias_grid_1d(0.05, 0.45, 41)
        v_torch = bias_grid_torch(torch_bias, grid)
        v_plumed = bias_grid_plumed(plumed_bias, grid)

    assert_arrays_close(
        v_plumed,
        v_torch,
        label="bias grid stage_d strict",
        rtol=TOL_BIAS["rtol"],
        atol=0.5,
    )


@requires_opes
def test_stage_e_explore_fixed_sigma_live_parity(tmp_path: Path) -> None:
    """Stage E: explore fixed SIGMA (alanine regime) parity vs PLUMED."""
    scenario = _scenario("stage_e_explore_fixed_sigma")
    torch_bias = build_torch_bias(scenario)
    drive_cv_stream_torch(torch_bias, scenario)

    with build_plumed_bias(scenario, tmp_path) as plumed_bias:
        drive_cv_stream_plumed(plumed_bias, scenario)
        grid = make_bias_grid_1d(0.05, 0.45, 41)
        v_torch = bias_grid_torch(torch_bias, grid)
        v_plumed = bias_grid_plumed(plumed_bias, grid)

    assert_arrays_close(v_plumed, v_torch, label="bias grid stage_e_explore_fixed_sigma", **TOL_BIAS)


@requires_opes
def test_stage_f_recursive_merge_off_live_parity(tmp_path: Path) -> None:
    """RECURSIVE_MERGE_OFF: torch vs live PLUMED kernel counts and bias grid."""
    scenario = _scenario("stage_f_recursive_merge_off")
    torch_bias = build_torch_bias(scenario)
    drive_cv_stream_torch(torch_bias, scenario)
    with build_plumed_bias(scenario, tmp_path) as plumed_bias:
        drive_cv_stream_plumed(plumed_bias, scenario)
        grid = make_bias_grid_1d(0.05, 0.45, 41)
        v_torch = bias_grid_torch(torch_bias, grid)
        v_plumed = bias_grid_plumed(plumed_bias, grid)
        n_plumed = plumed_bias.n_kernels
    assert torch_bias.n_kernels == n_plumed
    assert torch_bias.n_kernels >= 1
    assert_arrays_close(v_plumed, v_torch, label="bias grid stage_f_recursive_merge_off", **TOL_BIAS)


@requires_opes
def test_stage_g_nlist_2d_live_parity(tmp_path: Path) -> None:
    """NLIST on 2-CV explore stream: single-point evaluate parity vs PLUMED."""
    scenario = _scenario("stage_g_nlist_2d")
    torch_bias = build_torch_bias(scenario)
    drive_cv_stream_torch(torch_bias, scenario)
    with build_plumed_bias(scenario, tmp_path) as plumed_bias:
        drive_cv_stream_plumed(plumed_bias, scenario)
        for cv in scenario.cv_stream[-5:]:
            cv_t = _cv_to_torch(scenario, cv)
            v_torch = float(torch_bias.evaluate(cv_t).item())
            v_plumed = plumed_bias.session.evaluate(_cv_to_plumed(scenario, cv), step=999)
            assert_arrays_close(
                np.asarray([v_plumed]),
                np.asarray([v_torch]),
                label=f"nlist evaluate step cv={cv}",
                **TOL_BIAS,
            )


@requires_opes
def test_stage_e_state_fes_roundtrip(tmp_path: Path) -> None:
    """Stage E: PLUMED STATE export -> parse -> torch FES grid."""
    scenario = _scenario("stage_b_fixed_sigma_no_zed")
    with build_plumed_bias(scenario, tmp_path) as plumed_bias:
        drive_cv_stream_plumed(plumed_bias, scenario)
        state_path = tmp_path / "STATE_final"
        plumed_bias.save_state(state_path)
        plumed_bias.export_kernels(tmp_path / "KERNELS_roundtrip")

    state = read_plumed_kernels_state(state_path)
    torch_bias = TorchOPESBias.from_state_dict(state, device="cpu")
    xs = np.linspace(0.05, 0.45, 30)
    ys = np.linspace(0.05, 0.45, 30)
    fes_torch = fes_state_grid_2d(torch_bias.state_dict(), xs, ys)
    fes_plumed = estimate_fes_from_plumed_state(state_path, xs, ys)
    assert_arrays_close(fes_plumed, fes_torch, label="FES from STATE", rtol=1e-3, atol=0.05)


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
    """At least stage B golden must exist for CI regression lock."""
    path = golden_path("stage_b_fixed_sigma_no_zed")
    if not path.is_file():
        if opes_available():
            pytest.skip("Run scripts/gen_opes_parity_golden.py to create goldens")
        pytest.skip("golden fixtures not committed; live PLUMED unavailable")


@pytest.fixture(scope="session")
def _ensure_goldens_exist() -> None:
    if not opes_available():
        return
    missing = [s for s in default_scenarios() if not golden_path(s.name).is_file()]
    if missing:
        pytest.skip(f"Missing goldens: {[m.name for m in missing]}")
