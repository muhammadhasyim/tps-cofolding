"""Round-trip tests for OpesKernelFesResult .npz persistence."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from tps_cofolding.evaluation.tps.opes_fes_estimate import (
    OpesKernelFesResult,
    load_opes_kernel_fes_npz,
    save_opes_kernel_fes_npz,
)


def _synthetic_result() -> OpesKernelFesResult:
    grid = np.arange(25, dtype=np.float64).reshape(5, 5)
    centres = np.linspace(0.0, 1.0, 5)
    return OpesKernelFesResult(
        target_name="synthetic_target",
        cv_x="cv_x_name",
        cv_y="cv_y_name",
        x_centres=centres.copy(),
        y_centres=centres.copy() + 0.5,
        fes_2d_kbt=grid,
        fes_x_kbt=centres * 2.0,
        fes_y_kbt=centres * 3.0,
        kbt=0.593,
        n_kernels=42,
        method="opes_state",
        zed=None,
        biasfactor=2.5,
    )


def test_opes_kernel_fes_npz_round_trip(tmp_path: Path) -> None:
    original = _synthetic_result()
    path = tmp_path / "opes_fes.npz"
    save_opes_kernel_fes_npz(original, path)

    reloaded = load_opes_kernel_fes_npz(path)

    assert reloaded.target_name == original.target_name
    assert reloaded.cv_x == original.cv_x
    assert reloaded.cv_y == original.cv_y
    np.testing.assert_array_equal(reloaded.x_centres, original.x_centres)
    np.testing.assert_array_equal(reloaded.y_centres, original.y_centres)
    np.testing.assert_array_equal(reloaded.fes_2d_kbt, original.fes_2d_kbt)
    np.testing.assert_array_equal(reloaded.fes_x_kbt, original.fes_x_kbt)
    np.testing.assert_array_equal(reloaded.fes_y_kbt, original.fes_y_kbt)
    assert reloaded.kbt == original.kbt
    assert reloaded.n_kernels == original.n_kernels
    assert reloaded.method == original.method
    assert reloaded.zed is None
    assert original.zed is None
    assert reloaded.biasfactor == original.biasfactor
