"""Tests for GB99dms model-sample FES estimation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tps_cofolding.evaluation.gb99dms_fes import (
    collect_model_cv_samples,
    estimate_fes_from_cv_arrays,
    load_reference_fes_npz,
    plot_model_vs_reference_fes,
    plot_model_vs_reference_fes_gpr,
    save_fes_artifacts,
    TargetFesResult,
)


def _synthetic_ca_coords(n_frames: int, n_ca: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = rng.normal(0.0, 2.0, size=(n_ca, 3))
    noise = rng.normal(0.0, 0.5, size=(n_frames, n_ca, 3))
    return (base[None] + noise).astype(np.float64)


def test_collect_model_cv_samples_shapes_and_finite() -> None:
    n_ca = 8
    ca_idx = np.arange(n_ca, dtype=np.int64)
    native = _synthetic_ca_coords(1, n_ca, seed=0)[0]
    coords = _synthetic_ca_coords(12, n_ca, seed=1)

    samples = collect_model_cv_samples(coords, native, ca_idx, "test_target")
    assert samples.n_frames == 12
    assert samples.rg.shape == (12,)
    assert samples.rmsd.shape == (12,)
    assert np.all(np.isfinite(samples.rg))
    assert np.all(np.isfinite(samples.rmsd))
    assert np.all(samples.rg >= 0.0)
    assert np.all(samples.rmsd >= 0.0)


def test_estimate_fes_from_cv_arrays_writes_artifacts(tmp_path: Path) -> None:
    rng = np.random.default_rng(2)
    rg = rng.normal(1.5, 0.2, size=800)
    rmsd = rng.normal(0.8, 0.15, size=800)

    result = estimate_fes_from_cv_arrays(
        rg,
        rmsd,
        "synthetic",
        output_dir=tmp_path,
        n_bins=30,
        kbt=1.0,
        methods=("histogram",),
        artifact_stem="model_fes_rg_rmsd",
        plot_title_suffix="(model)",
    )

    assert result.n_frames == 800
    assert np.isfinite(result.fes_2d).any()
    assert (tmp_path / "model_fes_rg_rmsd.npz").is_file()
    assert (tmp_path / "model_fes_rg_rmsd.png").is_file()


def test_plot_model_vs_reference_fes_smoke(tmp_path: Path) -> None:
    x = np.linspace(0.5, 2.5, 20)
    y = np.linspace(0.2, 1.2, 15)
    fes_2d = (x[None, :] - 1.5) ** 2 + (y[:, None] - 0.6) ** 2
    fes_x = (x - 1.5) ** 2
    fes_y = (y - 0.6) ** 2
    kbt = 2.5

    ref_npz = tmp_path / "ref.npz"
    np.savez_compressed(
        ref_npz,
        x_centres=x,
        y_centres=y,
        fes_2d=fes_2d,
        fes_x=fes_x,
        fes_y=fes_y,
        kbt=kbt,
        cv_x="rg",
        cv_y="rmsd",
    )

    model_result = TargetFesResult(
        target_name="ubiquitin",
        cv_x="rg",
        cv_y="rmsd",
        x_centres=x + 0.05,
        y_centres=y + 0.02,
        fes_2d=fes_2d * 1.1,
        fes_x=fes_x * 1.1,
        fes_y=fes_y * 1.1,
        kbt=kbt,
        n_frames=100,
        methods=("histogram",),
    )

    ref_loaded = load_reference_fes_npz(ref_npz)
    assert "fes_2d" in ref_loaded

    out_png = tmp_path / "compare.png"
    plot_model_vs_reference_fes(model_result, ref_npz, out_png)
    assert out_png.is_file()
    assert out_png.stat().st_size > 0


def test_plot_model_vs_reference_fes_gpr_smoke(tmp_path: Path) -> None:
    x = np.linspace(0.5, 2.5, 20)
    y = np.linspace(0.2, 1.2, 15)
    fes_2d_gpr = (x[None, :] - 1.5) ** 2 + (y[:, None] - 0.6) ** 2
    fes_x_gpr = (x - 1.5) ** 2
    fes_y_gpr = (y - 0.6) ** 2
    kbt = 2.5

    ref_npz = tmp_path / "ref.npz"
    np.savez_compressed(
        ref_npz,
        target_name="ubiquitin",
        x_centres=x,
        y_centres=y,
        fes_2d=np.zeros((len(y), len(x))),
        fes_x=np.zeros(len(x)),
        fes_y=np.zeros(len(y)),
        fes_2d_gpr=fes_2d_gpr,
        fes_x_gpr=fes_x_gpr,
        fes_y_gpr=fes_y_gpr,
        kbt=kbt,
        cv_x="rg",
        cv_y="rmsd",
        methods="histogram,kde,gpr",
    )

    model_result = TargetFesResult(
        target_name="ubiquitin",
        cv_x="rg",
        cv_y="rmsd",
        x_centres=x + 0.05,
        y_centres=y + 0.02,
        fes_2d=np.zeros((len(y), len(x))),
        fes_x=np.zeros(len(x)),
        fes_y=np.zeros(len(y)),
        fes_2d_gpr=fes_2d_gpr * 1.1,
        fes_x_gpr=fes_x_gpr * 1.1,
        fes_y_gpr=fes_y_gpr * 1.1,
        kbt=kbt,
        n_frames=100,
        methods=("histogram", "kde", "gpr"),
    )

    out_png = tmp_path / "compare_gpr.png"
    plot_model_vs_reference_fes_gpr(model_result, ref_npz, out_png)
    assert out_png.is_file()
    assert out_png.stat().st_size > 0


def test_save_fes_artifacts_custom_stem(tmp_path: Path) -> None:
    x = np.linspace(0.0, 1.0, 10)
    y = np.linspace(0.0, 1.0, 8)
    result = TargetFesResult(
        target_name="t",
        cv_x="rg",
        cv_y="rmsd",
        x_centres=x,
        y_centres=y,
        fes_2d=np.zeros((len(y), len(x))),
        fes_x=np.zeros(len(x)),
        fes_y=np.zeros(len(y)),
        kbt=1.0,
        n_frames=50,
        methods=("histogram",),
    )
    save_fes_artifacts(
        result,
        tmp_path,
        artifact_stem="model_fes_rg_rmsd",
        plot_title_suffix="(model)",
    )
    assert (tmp_path / "model_fes_rg_rmsd.npz").is_file()
