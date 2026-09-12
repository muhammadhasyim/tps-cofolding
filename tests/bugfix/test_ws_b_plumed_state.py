"""Workstream B bugs 3, 5, 6: plumed_state KERNELS/STATE parsing and 1-D FES."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from tps_cofolding.physics.bias.plumed_state import (
    estimate_fes_from_plumed_state,
    read_plumed_kernels_state,
)

_REGTEST = Path(__file__).resolve().parents[2] / "third_party/plumed2/regtest/opes"
_KERNELS_2D = _REGTEST / "rt-opes_metad-restart/KERNELS"
_KERNELS_1D = _REGTEST / "rt-opes_metad-target/KERNELS.reference"
_REQUIRED_OPES_SCALARS = ("counter", "sum_weights", "zed")


def _kernels_header_has_required_scalars(path: Path) -> bool:
    """True when the KERNELS file names the OPES scalars the parser requires."""
    if not path.is_file():
        return False
    sets = {
        line.split()[2]
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.startswith("#! SET") and len(line.split()) >= 3
    }
    return all(name in sets for name in _REQUIRED_OPES_SCALARS)


def _regtest_available() -> bool:
    return _KERNELS_2D.is_file() and _KERNELS_1D.is_file()


def _regtest_has_opes_scalars() -> bool:
    return _kernels_header_has_required_scalars(_KERNELS_2D) and (
        _kernels_header_has_required_scalars(_KERNELS_1D)
    )


@pytest.mark.skipif(not _regtest_available(), reason="plumed2 OPES regtest fixtures not checked out")
@pytest.mark.skipif(
    not _regtest_has_opes_scalars(),
    reason="checked-out plumed2 KERNELS header omits counter/sum_weights/zed",
)
def test_read_kernels_parses_logweight_sum_weights() -> None:
    state = read_plumed_kernels_state(_KERNELS_2D)
    assert state["explore"] is False
    assert len(state["kernels"]) >= 1
    assert "logweight" in state["kernels"][0]
    expected = sum(math.exp(k["logweight"]) for k in state["kernels"])
    assert float(state["sum_weights"]) == pytest.approx(expected, rel=1e-6)
    assert float(state["kde_norm"]) == pytest.approx(expected, rel=1e-6)


@pytest.mark.skipif(not _regtest_available(), reason="plumed2 OPES regtest fixtures not checked out")
@pytest.mark.skipif(
    not _regtest_has_opes_scalars(),
    reason="checked-out plumed2 KERNELS header omits counter/sum_weights/zed",
)
def test_read_kernels_infers_ndim_from_fields_1d() -> None:
    state = read_plumed_kernels_state(_KERNELS_1D)
    assert state["ndim"] == 1
    assert state["cv_names"] == ["phi"]
    assert len(state["kernels"]) >= 1
    assert len(state["kernels"][0]["center"]) == 1


@pytest.mark.skipif(not _regtest_available(), reason="plumed2 OPES regtest fixtures not checked out")
@pytest.mark.skipif(
    not _regtest_has_opes_scalars(),
    reason="checked-out plumed2 KERNELS header omits counter/sum_weights/zed",
)
def test_estimate_fes_1d_grid_shape() -> None:
    axis = np.linspace(-3.0, 3.0, 15)
    fes = estimate_fes_from_plumed_state(_KERNELS_1D, axis, axis1=None, device="cpu")
    assert fes.shape == (15,)
    assert np.isfinite(fes).all()
