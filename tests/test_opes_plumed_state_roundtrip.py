"""Tests for PLUMED STATE/KERNELS round-trip from TorchOPESBias."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from tps_cofolding.physics.bias.opes_postprocess.state_io import dump_plumed_kernels, dump_plumed_state
from tps_cofolding.physics.bias.opes_gpu import TorchOPESBias
from tps_cofolding.physics.bias.plumed_state import read_plumed_kernels_state

from tests.parity.opes_parity_utils import TOL_BIAS, assert_arrays_close, bias_grid_torch, make_bias_grid_1d
from tests.plumed_helpers import requires_opes


def _drive_bias(*, adaptive: bool = False) -> TorchOPESBias:
    kwargs: dict = {
        "ndim": 1,
        "kbt": 2.4943398,
        "barrier": 5.0,
        "biasfactor": 8.0,
        "pace": 1,
        "explore": True,
    }
    if adaptive:
        kwargs["adaptive_sigma"] = True
        kwargs["adaptive_sigma_stride"] = 5
    else:
        kwargs["fixed_sigma"] = 0.08
    bias = TorchOPESBias(**kwargs)
    stream = (0.12, 0.18, 0.22, 0.15, 0.28, 0.31, 0.25, 0.33)
    for step, cv in enumerate(stream, start=2):
        bias.update(torch.tensor([cv], dtype=torch.float64), step)
    return bias


def test_dump_plumed_state_header_order(tmp_path: Path) -> None:
    bias = _drive_bias()
    path = tmp_path / "state"
    dump_plumed_state(bias, path, cv_names=["phi"])
    text = path.read_text(encoding="utf-8").splitlines()
    assert text[0] == "#! FIELDS time phi sigma_phi height"
    assert text[1] == "#! SET action OPES_METAD_EXPLORE_state"
    keys = [line.split()[2] for line in text if line.startswith("#! SET")]
    assert keys[:9] == [
        "action",
        "biasfactor",
        "epsilon",
        "kernel_cutoff",
        "compression_threshold",
        "zed",
        "sum_weights",
        "sum_weights2",
        "counter",
    ]
    assert "kbt" not in keys
    assert any(line.startswith("# tps_cofolding kbt ") for line in text)


def test_dump_plumed_state_adaptive_fields(tmp_path: Path) -> None:
    bias = _drive_bias(adaptive=True)
    path = tmp_path / "state_adaptive"
    dump_plumed_state(bias, path, cv_names=["phi"])
    text = path.read_text(encoding="utf-8")
    assert "#! SET adaptive_counter" in text
    assert "#! SET sigma0_phi" in text
    assert "#! SET av_cv_phi" in text
    assert "#! SET av_M2_phi" in text


def test_state_roundtrip_bias_grid(tmp_path: Path) -> None:
    bias = _drive_bias()
    path = tmp_path / "state"
    dump_plumed_state(bias, path, cv_names=["phi"])
    parsed = read_plumed_kernels_state(path)
    restored = TorchOPESBias.from_state_dict(parsed, device="cpu")
    grid = make_bias_grid_1d(0.0, 1.0, 40)
    orig = bias_grid_torch(bias, grid)
    rebuilt = bias_grid_torch(restored, grid)
    assert_arrays_close(orig, rebuilt, label="state roundtrip bias grid", **TOL_BIAS)


def test_kernels_dump_includes_logweight(tmp_path: Path) -> None:
    bias = _drive_bias()
    path = tmp_path / "kernels"
    dump_plumed_kernels(bias, path, cv_names=["phi"])
    text = path.read_text(encoding="utf-8")
    assert "logweight" in text.splitlines()[0]
    parsed = read_plumed_kernels_state(path, assume_defaults=True)
    assert parsed["kernels"]
    for kernel in parsed["kernels"]:
        if "logweight" in kernel:
            assert kernel["logweight"] == pytest.approx(
                math.log(max(float(kernel["height"]), 1e-300)),
                rel=1e-6,
            )


@requires_opes
def test_torch_state_rfile_plumed_restart_parity(tmp_path: Path) -> None:
    """Torch STATE dump restarts live PLUMED via STATE_RFILE with matching bias grid."""
    from tps_cofolding.physics.bias.plumed_bias import PlumedBias

    bias = _drive_bias()
    state_path = tmp_path / "STATE"
    dump_plumed_state(bias, state_path, cv_names=["phi"])
    grid = make_bias_grid_1d(0.05, 0.45, 30)
    v_torch = bias_grid_torch(bias, grid)

    with PlumedBias(
        ["phi"],
        kbt=bias.kbt,
        method="opes_explore",
        params={
            "barrier": bias.barrier,
            "biasfactor": bias.biasfactor,
            "sigma": 0.08,
        },
        pace=bias.pace,
        work_dir=tmp_path / "plumed_restart",
        label="opes",
        restart=True,
        state_rfile=state_path,
    ) as plumed_bias:
        v_plumed = np.empty(grid.shape[0], dtype=np.float64)
        for i in range(grid.shape[0]):
            v_plumed[i] = plumed_bias.session.evaluate([float(grid[i, 0])], step=999)

    assert_arrays_close(v_plumed, v_torch, label="STATE_RFILE restart bias grid", **TOL_BIAS)
