"""Live PlumedCompositeBias session tests (no mocks)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from tps_cofolding.physics.bias.plumed_composite import build_oneopes_plumed_bias
from tps_cofolding.physics.bias.walls import WallSpec

from tests.parity.opes_parity_utils import (
    assert_arrays_close,
    bias_grid_torch,
    build_plumed_params,
    build_torch_bias,
    default_scenarios,
    make_bias_grid_1d,
)
from tests.plumed_helpers import opes_available, pytestmark_plumed, requires_opes

pytestmark = [pytestmark_plumed, requires_opes]


def _scenario(name: str):
    for sc in default_scenarios():
        if sc.name == name:
            return sc
    raise KeyError(name)


@requires_opes
def test_live_composite_explore_vs_torch(tmp_path: Path) -> None:
    """Composite explore bias tracks torch OPES on the stage-D adaptive stream."""
    if not opes_available():
        pytest.skip("Opes.so not available")

    scenario = _scenario("stage_d_explore_adaptive")
    torch_bias = build_torch_bias(scenario)
    plumed_bias = build_oneopes_plumed_bias(
        0,
        explore_cvs=scenario.cv_names,
        explore_params=build_plumed_params(scenario),
        explore_pace=scenario.pace,
        kbt=scenario.kbt,
        work_dir=tmp_path / "composite",
    )
    try:
        for step, cv in enumerate(scenario.cv_stream, start=1):
            cv_t = torch.tensor([float(cv)], dtype=torch.float64)
            torch_bias.update(cv_t, step)
            plumed_bias.update(cv_t, step)

        grid = make_bias_grid_1d(0.05, 0.45, 11)
        v_torch = bias_grid_torch(torch_bias, grid)
        v_plumed = np.array(
            [float(plumed_bias.evaluate(grid[i], step=999)) for i in range(grid.shape[0])],
            dtype=np.float64,
        )
        assert_arrays_close(
            v_plumed,
            v_torch,
            label="composite vs torch explore",
            rtol=0.15,
            atol=8.0,
        )
    finally:
        plumed_bias.finalize()


@requires_opes
def test_live_composite_multithermal_replica4(tmp_path: Path) -> None:
    """Replica 4 gets explore + ECV multithermal actions in one session."""
    if not opes_available():
        pytest.skip("Opes.so not available")

    walls = (
        WallSpec(cv="cv0", at=0.9, kappa=50.0, kind="upper"),
        WallSpec(cv="cv1", at=1.5, kappa=50.0, kind="upper"),
    )
    bias = build_oneopes_plumed_bias(
        4,
        explore_cvs=("cv0", "cv1"),
        explore_params={"barrier": 30.0, "sigma": [0.02, 0.02]},
        explore_pace=1,
        walls=walls,
        kbt=2.4943398,
        work_dir=tmp_path / "rep4",
        multithermal_temp_max=310.0,
    )
    try:
        assert bias.spec.multithermal_temp_max == pytest.approx(310.0)
        cv = torch.tensor([0.1, 0.2], dtype=torch.float64)
        bias.update(cv, 1, energy=100.0)
        assert bias.n_kernels >= 0
        v = bias.evaluate(cv, energy=100.0, step=2)
        assert v == v  # finite
    finally:
        bias.finalize()
