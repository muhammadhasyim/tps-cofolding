"""Round 4 WS3: plumed_state FES result metadata bugs."""

from __future__ import annotations

import math
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

from tps_cofolding.physics.bias.plumed_state import estimate_opes_kernel_fes_from_plumed_bias


def test_estimate_opes_kernel_fes_maps_float_inf_biasfactor_to_none(
    tmp_path: Path,
) -> None:
    bias = MagicMock()
    bias.n_kernels = 2
    bias.kbt = 2.5
    bias.work_dir = tmp_path
    bias.save_state = MagicMock(return_value=tmp_path / "STATE_final")

    state = {
        "kernels": [{"center": [0.0, 0.0], "sigma": [0.1, 0.1], "height": 1.0}],
        "kbt": 2.5,
        "biasfactor": math.inf,
        "cv_names": ["cv_x", "cv_y"],
        "zed": 1.0,
    }

    with patch(
        "tps_cofolding.physics.bias.plumed_state.read_plumed_kernels_state",
        return_value=state,
    ), patch(
        "tps_cofolding.evaluation.tps.opes_fes_estimate.resolve_cv_axes_from_state",
        return_value=(np.linspace(0.0, 1.0, 4), np.linspace(0.0, 1.0, 4)),
    ), patch(
        "tps_cofolding.physics.bias.plumed_state.fes_state_grid_2d",
        return_value=np.zeros((4, 4)),
    ):
        result = estimate_opes_kernel_fes_from_plumed_bias(
            bias,
            "target",
            "cv_x",
            "cv_y",
            device="cpu",
            n_grid_points=4,
            min_kernels=1,
        )

    assert result.biasfactor is None
