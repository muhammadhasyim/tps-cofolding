"""Tests for PLUMED-native OPES STATE / KERNELS postprocessing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tps_cofolding.physics.bias.plumed_bias import (
    PlumedBias,
    build_plumed_input_line,
    default_opes_module_path,
)
from tps_cofolding.physics.bias.plumed_state import (
    estimate_fes_from_plumed_state,
    read_plumed_kernels_state,
    write_plumed_checkpoint,
)

_REGTEST_ROOT = (
    Path(__file__).resolve().parents[1]
    / "third_party/plumed2/regtest/opes"
)
_STATE_REF = _REGTEST_ROOT / "rt-opes_metad-mw/State.data.reference"
_KERNELS_REF = _REGTEST_ROOT / "rt-opes_metad-restart/KERNELS"


def _plumed_available() -> bool:
    try:
        import plumed  # noqa: F401, PLC0415
    except ImportError:
        return False
    return True


def _opes_available() -> bool:
    return _plumed_available() and default_opes_module_path().is_file()


def _regtest_available() -> bool:
    return _STATE_REF.is_file() and _KERNELS_REF.is_file()


def test_build_plumed_input_line_opes_io_defaults(tmp_path) -> None:
    line = build_plumed_input_line(
        "opes",
        ["rg", "rmsd"],
        method="opes_metad",
        pace=1,
        params={"barrier": 50.0},
        work_dir=tmp_path,
    )
    assert "OPES_METAD" in line
    assert f"FILE={tmp_path / 'KERNELS'}" in line
    assert f"STATE_WFILE={tmp_path / 'STATE'}" in line
    assert "STATE_WSTRIDE=1" in line


@pytest.mark.skipif(not _regtest_available(), reason="plumed2 OPES regtest fixtures not checked out")
def test_read_plumed_state_reference() -> None:
    state = read_plumed_kernels_state(_STATE_REF)
    assert state["explore"] is False
    assert len(state["kernels"]) >= 1
    assert state["cv_names"] == ["phi", "psi"]
    assert float(state["zed"]) > 0.0


@pytest.mark.skipif(not _regtest_available(), reason="plumed2 OPES regtest fixtures not checked out")
def test_kernels_only_load_requires_explicit_defaults() -> None:
    from tps_cofolding.physics.bias.plumed_state import read_plumed_kernels_state

    with pytest.raises(ValueError, match="missing required OPES scalars"):
        read_plumed_kernels_state(_KERNELS_REF, assume_defaults=False)


@pytest.mark.skipif(not _regtest_available(), reason="plumed2 OPES regtest fixtures not checked out")
def test_read_plumed_kernels_reference() -> None:
    state = read_plumed_kernels_state(_KERNELS_REF, assume_defaults=True)
    assert state["explore"] is False
    assert len(state["kernels"]) >= 1
    assert state["cv_names"] == ["phi", "psi"]


@pytest.mark.skipif(not _regtest_available(), reason="plumed2 OPES regtest fixtures not checked out")
def test_estimate_fes_from_plumed_state_reference() -> None:
    axis = np.linspace(-3.0, 3.0, 12)
    fes = estimate_fes_from_plumed_state(_STATE_REF, axis, axis, device="cpu")
    assert fes.shape == (12, 12)
    assert np.isfinite(fes).all()
    assert float(fes.min()) == pytest.approx(0.0, abs=1e-4)


@pytest.mark.skipif(not _plumed_available(), reason="plumed python package not installed")
@pytest.mark.skipif(not _opes_available(), reason="Opes.so not built")
def test_restraint_has_no_kernels(tmp_path) -> None:
    with PlumedBias(
        ["cv0"],
        kbt=1.0,
        method="restraint",
        params={"at": 0.0, "kappa": 100.0},
        work_dir=tmp_path,
    ) as bias:
        bias.update(0.5, 1)
        assert bias.n_kernels == 0
        with pytest.raises(ValueError, match="save_state"):
            bias.save_state(tmp_path / "state.dat")
        with pytest.raises(ValueError, match="export_kernels"):
            bias.export_kernels(tmp_path / "kernels.dat")


@pytest.mark.skipif(not _plumed_available(), reason="plumed python package not installed")
@pytest.mark.skipif(not _opes_available(), reason="Opes.so not built")
def test_plumed_bias_save_state_and_kernels(tmp_path) -> None:
    with PlumedBias(
        ["cv0", "cv1"],
        kbt=1.0,
        method="opes_metad",
        params={"barrier": 5.0, "biasfactor": 10.0, "sigma": [0.1, 0.1]},
        pace=1,
        work_dir=tmp_path,
    ) as bias:
        for step in range(1, 6):
            bias.update([0.5 + 0.1 * step, 1.0 + 0.2 * step], step)
        assert bias.n_kernels >= 1

        state_path = tmp_path / "export" / "opes_state.dat"
        kernels_path = tmp_path / "export" / "opes_kernels.dat"
        write_plumed_checkpoint(bias.session, bias.state_wfile, dest=state_path)
        bias.export_kernels(kernels_path)

        state = read_plumed_kernels_state(state_path, assume_defaults=True)
        # This cluster's libplumedKernel writes KERNELS without the
        # counter/sum_weights/zed SET lines the strict parser requires.
        kernels = read_plumed_kernels_state(kernels_path, assume_defaults=True)
        assert len(state["kernels"]) >= 1
        assert len(kernels["kernels"]) >= 1

        axis_x = np.linspace(0.0, 2.0, 10)
        axis_y = np.linspace(0.5, 3.0, 10)
        fes = estimate_fes_from_plumed_state(
            state_path,
            axis_x,
            axis_y,
            device="cpu",
        )
        assert fes.shape == (10, 10)
        assert np.isfinite(fes).all()


@pytest.mark.skipif(not _plumed_available(), reason="plumed python package not installed")
@pytest.mark.skipif(not _opes_available(), reason="Opes.so not built")
def test_estimate_opes_kernel_fes_from_plumed_bias(tmp_path) -> None:
    from tps_cofolding.physics.bias.plumed_state import (
        estimate_opes_kernel_fes_from_plumed_bias,
    )

    with PlumedBias(
        ["cv0", "cv1"],
        kbt=1.0,
        method="opes_explore",
        params={"barrier": 5.0, "biasfactor": 10.0, "sigma": [0.1, 0.1]},
        pace=1,
        work_dir=tmp_path,
    ) as bias:
        for step in range(1, 4):
            old = [0.5 + 0.05 * step, 1.0 + 0.1 * step]
            new = [0.6 + 0.05 * step, 1.1 + 0.1 * step]
            bias.compute_acceptance_factor(old, new)
            bias.update(new, step)
        assert bias.n_kernels >= 1

        result = estimate_opes_kernel_fes_from_plumed_bias(
            bias,
            "test_target",
            "cv0",
            "cv1",
            output_dir=tmp_path / "fes_out",
            n_grid_points=12,
            min_kernels=1,
            device="cpu",
        )
        assert result.n_kernels >= 1
        assert result.fes_2d_kbt.shape == (12, 12)
        assert np.isfinite(result.fes_2d_kbt).all()
