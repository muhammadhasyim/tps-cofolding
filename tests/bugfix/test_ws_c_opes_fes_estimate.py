"""Workstream C bugfix tests for tps/opes_fes_estimate.py."""

from __future__ import annotations

from unittest.mock import patch

import numpy as np

from tps_cofolding.evaluation.fes_reference import TargetFesResult as Gb99Result
from tps_cofolding.evaluation.mdd_fes import TargetFesResult as MddResult
from tps_cofolding.evaluation.tps.opes_fes_estimate import (
    OpesKernelFesResult,
    plot_opes_tps_fes_rich,
    target_fes_result_from_opes_kernel,
)


def _minimal_opes_result(*, cv_x: str, cv_y: str) -> OpesKernelFesResult:
    x = np.linspace(0.0, 1.0, 10)
    y = np.linspace(0.0, 1.0, 10)
    fes = np.zeros((len(y), len(x)))
    return OpesKernelFesResult(
        target_name="t",
        cv_x=cv_x,
        cv_y=cv_y,
        x_centres=x,
        y_centres=y,
        fes_2d_kbt=fes,
        fes_x_kbt=fes.min(axis=0),
        fes_y_kbt=fes.min(axis=1),
        kbt=1.0,
        n_kernels=3,
    )


def test_rg_rmsd_maps_to_gb99_result_not_mdd() -> None:
    result = _minimal_opes_result(cv_x="rg", cv_y="rmsd")
    legacy = target_fes_result_from_opes_kernel(result, n_frames=10)
    assert isinstance(legacy, Gb99Result)
    assert not isinstance(legacy, MddResult)


def test_ligand_cvs_map_to_mdd_result() -> None:
    result = _minimal_opes_result(cv_x="ligand_rmsd", cv_y="ligand_contacts")
    legacy = target_fes_result_from_opes_kernel(result, n_frames=10)
    assert isinstance(legacy, MddResult)


def test_unbiased_fes_panel_uses_proper_density_normalization(tmp_path) -> None:
    """Panel (b) must histogram with density=True (not raw counts / max)."""
    x = np.linspace(0.0, 1.0, 20)
    y = np.linspace(0.0, 1.0, 20)
    fes = np.zeros((len(y), len(x)))
    result = OpesKernelFesResult(
        target_name="t",
        cv_x="rg",
        cv_y="rmsd",
        x_centres=x,
        y_centres=y,
        fes_2d_kbt=fes,
        fes_x_kbt=fes.min(axis=0),
        fes_y_kbt=fes.min(axis=1),
        kbt=1.0,
        n_kernels=3,
    )
    samp_x = np.concatenate([np.full(180, 0.15), np.full(20, 0.85)])
    sample_cvs = np.column_stack([samp_x, np.linspace(0.2, 0.8, len(samp_x))])

    density_flags: list[bool | None] = []
    real_histogram = np.histogram

    def _track_histogram(*args, **kwargs):
        density_flags.append(kwargs.get("density"))
        return real_histogram(*args, **kwargs)

    png = tmp_path / "rich.png"
    with patch("numpy.histogram", side_effect=_track_histogram):
        plot_opes_tps_fes_rich(result, png, sample_cvs=sample_cvs)

    assert png.is_file()
    assert density_flags, "histogram should be called for unbiased panel"
    assert density_flags[0] is True
