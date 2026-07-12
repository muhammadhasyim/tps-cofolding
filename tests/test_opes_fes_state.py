"""Tests for OPES FES-from-state (PLUMED parity, GPU vs CPU)."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from tps_cofolding.physics.bias.opes_gpu import TorchOPESBias
from tps_cofolding.physics.bias.opes_postprocess.fes_state import (
    fes_state_grid,
    fes_state_grid_cpu,
    prob_grid_from_state_cpu,
)
from tps_cofolding.physics.bias.opes_postprocess.state_io import (
    dump_plumed_state,
    load_plumed_state,
)


from tps_cofolding.evaluation.tps.opes_fes_estimate import _marginals_from_2d_kbt, _last_kernel_sigma_from_state


def test_marginals_from_2d_use_boltzmann_not_min() -> None:
    """1-D marginals marginalize exp(-F), not min-projection."""
    fes_2d = np.array([[0.0, 4.0], [4.0, 0.0]], dtype=np.float64)
    fes_x, fes_y = _marginals_from_2d_kbt(fes_2d, mintozero=False)
    expected_x = -np.logaddexp.reduce(-fes_2d, axis=0)
    expected_y = -np.logaddexp.reduce(-fes_2d, axis=1)
    assert not np.allclose(fes_x, np.min(fes_2d, axis=0))
    assert fes_x == pytest.approx(expected_x)
    assert fes_y == pytest.approx(expected_y)


def test_last_kernel_sigma_uses_final_deposit() -> None:
    state = {
        "ndim": 2,
        "kernels": [
            {"center": [0.0, 0.0], "sigma": [0.5, 0.5], "height": 1.0},
            {"center": [1.0, 1.0], "sigma": [0.2, 0.3], "height": 1.0},
        ],
    }
    sig = _last_kernel_sigma_from_state(state)
    assert sig.tolist() == pytest.approx([0.2, 0.3])


def _explore_bias(**kwargs) -> TorchOPESBias:
    defaults = dict(
        ndim=2,
        kbt=1.0,
        barrier=5.0,
        biasfactor=10.0,
        explore=True,
        adaptive_sigma=True,
        device="cpu",
    )
    defaults.update(kwargs)
    bias = TorchOPESBias(**defaults)
    cv_a = torch.tensor([7.0, 10.0], dtype=torch.float64)
    cv_b = torch.tensor([9.0, 12.0], dtype=torch.float64)
    bias.batch_update(torch.stack([cv_a, cv_b]), torch.ones(2), base_height=1.0)
    return bias


def test_gpu_cpu_fes_state_parity() -> None:
    bias = _explore_bias()
    grid = np.array([[7.5, 10.5], [8.0, 11.0], [9.5, 11.5]], dtype=np.float64)
    cpu = fes_state_grid_cpu(bias.state_dict(), grid)
    gpu = fes_state_grid(bias, torch.as_tensor(grid)).detach().cpu().numpy()
    np.testing.assert_allclose(cpu, gpu, rtol=1e-5, atol=1e-6)


def test_fes_mintozero_minimum_is_zero() -> None:
    bias = _explore_bias()
    axis = np.linspace(6.0, 11.0, 12)
    xx, yy = np.meshgrid(axis, axis)
    flat = np.stack([xx.ravel(), yy.ravel()], axis=1)
    fes = fes_state_grid(bias, torch.as_tensor(flat))
    assert float(fes.min().item()) == pytest.approx(0.0, abs=1e-5)


def test_plumed_state_roundtrip(tmp_path) -> None:
    bias = _explore_bias()
    p = tmp_path / "STATE"
    dump_plumed_state(bias, p, cv_names=["rmsd", "rg"])
    state = load_plumed_state(p)
    assert state["explore"] is True
    assert len(state["kernels"]) >= 1
    loaded = TorchOPESBias(
        ndim=int(state["ndim"]),
        kbt=float(state["kbt"]),
        barrier=float(state["barrier"]),
        biasfactor=float(state["biasfactor"]),
        epsilon=float(state["epsilon"]),
        kernel_cutoff=float(state["kernel_cutoff"]),
        explore=True,
        device="cpu",
        dtype=torch.float64,
    )
    loaded.load_state_dict(state)
    assert loaded.n_kernels == len(state["kernels"])
    cv = torch.tensor([8.0, 11.0], dtype=torch.float64)
    assert torch.isfinite(loaded.evaluate(cv))


def test_fes_state_periodic_min_image() -> None:
    """Periodic CV min-image in CPU STATE FES reference."""
    import math

    state = {
        "ndim": 1,
        "explore": False,
        "biasfactor": 5.0,
        "zed": 1.0,
        "kde_norm": 1.0,
        "epsilon": 1e-10,
        "kernel_cutoff": 6.0,
        "kernels": [
            {"center": [0.0], "sigma": [0.2], "height": 1.0},
        ],
    }
    period = np.array([2.0 * math.pi])
    grid = np.array([[0.1], [2.0 * math.pi - 0.1]], dtype=np.float64)
    fes = fes_state_grid_cpu(state, grid, period=period, mintozero=True)
    assert float(fes[0]) == pytest.approx(float(fes[1]), abs=0.05)


def test_explore_sf_is_gamma() -> None:
    bias = _explore_bias()
    state = bias.state_dict()
    grid = np.array([[8.0, 11.0]], dtype=np.float64)
    prob = prob_grid_from_state_cpu(state, grid)
    sf = 10.0
    fes = -sf * math.log(prob[0] / prob.max())
    gpu = float(fes_state_grid(bias, torch.as_tensor(grid)).item())
    assert gpu == pytest.approx(fes, rel=1e-5)


def test_live_opes_fes_plot_callback_writes_png(tmp_path) -> None:
    from tps_cofolding.evaluation.tps.opes_fes_estimate import make_live_opes_fes_plot_callback

    bias = _explore_bias()
    ref_x = np.linspace(6.0, 11.0, 5)
    ref_y = np.linspace(9.0, 14.0, 5)
    ref_path = tmp_path / "ref.npz"
    ref_fes_2d = np.zeros((5, 5))
    ref_fes_x = np.zeros(5)
    ref_fes_y = np.zeros(5)
    np.savez_compressed(
        ref_path,
        x_centres=ref_x,
        y_centres=ref_y,
        fes_2d=ref_fes_2d,
        fes_x=ref_fes_x,
        fes_y=ref_fes_y,
        fes_2d_gpr=ref_fes_2d,
        fes_x_gpr=ref_fes_x,
        fes_y_gpr=ref_fes_y,
        kbt=1.0,
        methods="histogram,kde,gpr",
    )
    cb = make_live_opes_fes_plot_callback(
        bias,
        target_name="toy",
        cv_x="rmsd",
        cv_y="rg",
        cv_names=("rmsd", "rg"),
        output_dir=tmp_path,
        reference_fes=ref_path,
        n_grid_points=5,
        native_cv=(8.0, 11.0),
        device="cpu",
        interval=1,
    )
    cb(1, {"accepted": True})
    assert (tmp_path / "model_fes_rmsd_rg.png").is_file()
    assert (tmp_path / "model_fes_rmsd_rg_compare.png").is_file()
    cb(2, {"accepted": False})
    cb(3, {"accepted": True})


def test_plot_opes_tps_fes_rich_writes_png(tmp_path) -> None:
    """Rich 6-panel plot writes PNG and contains sample CVs panels."""
    from tps_cofolding.evaluation.tps.opes_fes_estimate import (
        estimate_opes_kernel_fes,
        plot_opes_tps_fes_rich,
    )

    bias = _explore_bias()
    opes_fes = estimate_opes_kernel_fes(
        bias, "toy", "rmsd", "rg",
        cv_names=("rmsd", "rg"),
        n_grid_points=8,
        min_kernels=1,
        device="cpu",
    )
    rng = np.random.default_rng(42)
    sample_cvs = np.column_stack([
        rng.uniform(6.0, 11.0, 50),
        rng.uniform(9.0, 14.0, 50),
    ])
    out_png = tmp_path / "rich_fes.png"
    plot_opes_tps_fes_rich(
        opes_fes,
        out_png,
        opes_bias=bias,
        sample_cvs=sample_cvs,
        native_cv=(8.0, 11.0),
    )
    assert out_png.is_file()
    assert out_png.stat().st_size > 1000


def test_plot_opes_reference_fes_hybrid_writes_png(tmp_path) -> None:
    from tps_cofolding.evaluation.tps.opes_fes_estimate import (
        estimate_opes_kernel_fes,
        plot_opes_reference_fes_hybrid,
    )

    bias = _explore_bias()
    ref_x = np.linspace(6.0, 11.0, 8)
    ref_y = np.linspace(9.0, 14.0, 8)
    ref_path = tmp_path / "ref.npz"
    ref_fes_2d = np.random.default_rng(0).random((8, 8)) * 2.0
    ref_fes_x = ref_fes_2d.min(axis=0)
    ref_fes_y = ref_fes_2d.min(axis=1)
    np.savez_compressed(
        ref_path,
        x_centres=ref_x,
        y_centres=ref_y,
        fes_2d=ref_fes_2d,
        fes_x=ref_fes_x,
        fes_y=ref_fes_y,
        fes_2d_gpr=ref_fes_2d,
        fes_x_gpr=ref_fes_x,
        fes_y_gpr=ref_fes_y,
        kbt=1.0,
        methods="histogram,kde,gpr",
    )
    opes_fes = estimate_opes_kernel_fes(
        bias, "toy", "rmsd", "rg",
        cv_names=("rmsd", "rg"),
        n_grid_points=8,
        min_kernels=1,
        device="cpu",
    )
    out_png = tmp_path / "hybrid_compare.png"
    plot_opes_reference_fes_hybrid(
        opes_fes,
        ref_path,
        out_png,
        opes_bias=bias,
        native_cv=(8.0, 11.0),
        show_kernel_legend=False,
    )
    assert out_png.is_file()
    assert out_png.stat().st_size > 1000


def _bias_with_kernels_at_rmsd_12(**kwargs) -> TorchOPESBias:
    """Explore bias with kernels near ligand_rmsd ~ 1.2 nm (MDD-like scale)."""
    defaults = dict(
        ndim=2,
        kbt=1.0,
        barrier=5.0,
        biasfactor=10.0,
        explore=True,
        fixed_sigma=[0.12, 18.0],
        device="cpu",
    )
    defaults.update(kwargs)
    bias = TorchOPESBias(**defaults)
    cv_a = torch.tensor([1.18, 150.0], dtype=torch.float64)
    cv_b = torch.tensor([1.35, 180.0], dtype=torch.float64)
    bias.batch_update(torch.stack([cv_a, cv_b]), torch.ones(2), base_height=1.0)
    return bias


def test_resolve_cv_axes_ignores_reference_when_nonoverlapping(tmp_path) -> None:
    from tps_cofolding.evaluation.tps.opes_fes_estimate import resolve_cv_axes

    bias = _bias_with_kernels_at_rmsd_12()
    ref_x = np.linspace(0.003, 0.135, 8)
    ref_y = np.linspace(85.0, 199.0, 8)
    ref_path = tmp_path / "ref.npz"
    np.savez_compressed(
        ref_path,
        x_centres=ref_x,
        y_centres=ref_y,
        fes_2d=np.zeros((8, 8)),
        fes_x=np.zeros(8),
        fes_y=np.zeros(8),
        kbt=1.0,
    )
    axis_x, axis_y = resolve_cv_axes(
        bias,
        ("ligand_rmsd", "ligand_contacts"),
        n_points=20,
    )
    assert float(axis_x[0]) > 0.5
    assert float(axis_x[-1]) > 1.0
    assert float(axis_y[0]) < 200.0


def test_estimate_opes_kernel_fes_nondegenerate_off_reference_grid(tmp_path) -> None:
    from tps_cofolding.evaluation.tps.opes_fes_estimate import estimate_opes_kernel_fes

    bias = _bias_with_kernels_at_rmsd_12()
    ref_x = np.linspace(0.003, 0.135, 8)
    ref_y = np.linspace(85.0, 199.0, 8)
    ref_path = tmp_path / "ref.npz"
    np.savez_compressed(
        ref_path,
        x_centres=ref_x,
        y_centres=ref_y,
        fes_2d=np.zeros((8, 8)),
        fes_x=np.zeros(8),
        fes_y=np.zeros(8),
        kbt=1.0,
    )
    result = estimate_opes_kernel_fes(
        bias,
        "1a9u",
        "ligand_rmsd",
        "ligand_contacts",
        cv_names=("ligand_rmsd", "ligand_contacts"),
        reference_fes=ref_path,
        n_grid_points=24,
        min_kernels=1,
        device="cpu",
    )
    spread = float(result.fes_2d_kbt.max() - result.fes_2d_kbt.min())
    assert spread > 0.1
    assert float(result.x_centres[0]) > 0.5


def test_plot_opes_tps_fes_rich_hexbin_contains_samples(tmp_path) -> None:
    from tps_cofolding.evaluation.tps.opes_fes_estimate import (
        estimate_opes_kernel_fes,
        plot_opes_tps_fes_rich,
    )

    bias = _bias_with_kernels_at_rmsd_12()
    rng = np.random.default_rng(0)
    sample_cvs = np.column_stack([
        rng.uniform(1.15, 1.42, 80),
        rng.uniform(120.0, 200.0, 80),
    ])
    opes_fes = estimate_opes_kernel_fes(
        bias,
        "1a9u",
        "ligand_rmsd",
        "ligand_contacts",
        cv_names=("ligand_rmsd", "ligand_contacts"),
        n_grid_points=20,
        min_kernels=1,
        device="cpu",
        sample_cvs=sample_cvs,
    )
    out_png = tmp_path / "rich_mdd.png"
    plot_opes_tps_fes_rich(
        opes_fes,
        out_png,
        opes_bias=bias,
        sample_cvs=sample_cvs,
        native_cv=(0.0, 143.0),
    )
    assert out_png.is_file()
    assert out_png.stat().st_size > 5000


def test_plot_opes_kernel_fes_compare_uses_gpr_native_grid(tmp_path) -> None:
    from tps_cofolding.evaluation.tps.opes_fes_estimate import (
        OpesKernelFesResult,
        plot_opes_kernel_fes_compare,
    )

    bias = _bias_with_kernels_at_rmsd_12()
    ref_x = np.linspace(0.01, 0.13, 10)
    ref_y = np.linspace(90.0, 210.0, 10)
    xx, yy = np.meshgrid(ref_x, ref_y)
    ref_fes_2d_gpr = (xx - 0.05) ** 2 + (yy - 150.0) ** 2 * 1e-4
    ref_path = tmp_path / "ref.npz"
    np.savez_compressed(
        ref_path,
        x_centres=ref_x,
        y_centres=ref_y,
        fes_2d=ref_fes_2d_gpr,
        fes_x=(ref_x - 0.05) ** 2,
        fes_y=(ref_y - 150.0) ** 2 * 1e-4,
        fes_2d_gpr=ref_fes_2d_gpr,
        fes_x_gpr=(ref_x - 0.05) ** 2,
        fes_y_gpr=(ref_y - 150.0) ** 2 * 1e-4,
        kbt=1.0,
        methods="histogram,kde,gpr",
    )
    from tps_cofolding.evaluation.tps.opes_fes_estimate import estimate_opes_kernel_fes

    opes_fes = estimate_opes_kernel_fes(
        bias,
        "1a9u",
        "ligand_rmsd",
        "ligand_contacts",
        cv_names=("ligand_rmsd", "ligand_contacts"),
        n_grid_points=16,
        min_kernels=1,
        device="cpu",
    )
    out_png = tmp_path / "compare.png"
    plot_opes_kernel_fes_compare(
        opes_fes,
        ref_path,
        out_png,
        reference_method="gpr",
    )
    assert out_png.is_file()
    assert out_png.stat().st_size > 2000


def test_plot_opes_kernel_fes_compare_overlapping_boltz_reference_no_warning(tmp_path) -> None:
    from tps_cofolding.evaluation.tps.opes_fes_estimate import (
        _reference_fes_overlap_warning,
        estimate_opes_kernel_fes,
        plot_opes_kernel_fes_compare,
    )

    bias = _bias_with_kernels_at_rmsd_12()
    ref_x = np.linspace(1.0, 1.6, 12)
    ref_y = np.linspace(90.0, 210.0, 12)
    xx, yy = np.meshgrid(ref_x, ref_y)
    ref_fes_2d_gpr = (xx - 1.2) ** 2 + (yy - 150.0) ** 2 * 1e-4
    ref_path = tmp_path / "ref_boltz.npz"
    np.savez_compressed(
        ref_path,
        x_centres=ref_x,
        y_centres=ref_y,
        fes_2d=ref_fes_2d_gpr,
        fes_x=(ref_x - 1.2) ** 2,
        fes_y=(ref_y - 150.0) ** 2 * 1e-4,
        fes_2d_gpr=ref_fes_2d_gpr,
        fes_x_gpr=(ref_x - 1.2) ** 2,
        fes_y_gpr=(ref_y - 150.0) ** 2 * 1e-4,
        kbt=1.0,
        methods="histogram,kde,gpr",
        cv_reference="boltz_x1",
    )
    opes_fes = estimate_opes_kernel_fes(
        bias,
        "1a9u",
        "ligand_rmsd",
        "ligand_contacts",
        cv_names=("ligand_rmsd", "ligand_contacts"),
        n_grid_points=16,
        min_kernels=1,
        device="cpu",
    )
    warning = _reference_fes_overlap_warning(
        opes_fes.x_centres,
        opes_fes.y_centres,
        ref_path,
        cv_x="ligand_rmsd",
        cv_y="ligand_contacts",
    )
    assert warning is None
    out_png = tmp_path / "compare_boltz.png"
    plot_opes_kernel_fes_compare(
        opes_fes,
        ref_path,
        out_png,
        reference_method="gpr",
    )
    assert out_png.is_file()
    assert out_png.stat().st_size > 2000
