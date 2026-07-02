"""Round 4 WS3: opes_postprocess colvar, fes_reweight, and state_io bugs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from tps_cofolding.physics.bias.opes_gpu import TorchOPESBias
from tps_cofolding.physics.bias.opes_postprocess.colvar import read_plumed_colvar
from tps_cofolding.physics.bias.opes_postprocess.fes_reweight import (
    effective_sample_size,
    fes_reweight_grid_cpu,
    fes_reweight_grid_kbt,
)
from tps_cofolding.physics.bias.opes_postprocess.state_io import (
    dump_plumed_state,
    load_plumed_state,
)


def test_read_plumed_colvar_raises_on_missing_cv_name(tmp_path: Path) -> None:
    colvar = tmp_path / "COLVAR"
    colvar.write_text(
        "#! FIELDS time cv0 cv1 opes.bias\n0 1.0 2.0 0.5\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="missing COLVAR fields"):
        read_plumed_colvar(colvar, cv_names=["cv0", "missing"])


def test_dump_and_load_plumed_state_preserve_3d_cv_names(tmp_path: Path) -> None:
    bias = TorchOPESBias(
        ndim=3,
        kbt=1.0,
        biasfactor=10.0,
        explore=False,
        device="cpu",
        dtype=torch.float64,
    )
    bias.batch_update(
        torch.tensor([[0.1, 0.2, 0.3]], dtype=torch.float64),
        torch.ones(1),
        base_height=1.0,
    )
    path = tmp_path / "state.dat"
    dump_plumed_state(bias, path, cv_names=["rho", "theta", "phi"])
    loaded = load_plumed_state(path)
    assert loaded["ndim"] == 3
    assert loaded["cv_names"] == ["rho", "theta", "phi"]
    assert len(loaded["kernels"][0]["center"]) == 3


def test_fes_reweight_grid_cpu_rejects_sigma_ndim_mismatch() -> None:
    grid = np.array([[0.0, 0.0], [1.0, 1.0]], dtype=np.float64)
    samples = np.array([[0.5, 0.5]], dtype=np.float64)
    bias = np.array([0.0], dtype=np.float64)
    sigma = np.array([0.5], dtype=np.float64)
    with pytest.raises(ValueError, match="sigma length"):
        fes_reweight_grid_cpu(grid, samples, bias, sigma, 1.0)


def test_fes_reweight_grid_kbt_rejects_sigma_ndim_mismatch() -> None:
    grid = torch.tensor([[0.0, 0.0], [1.0, 1.0]], dtype=torch.float64)
    samples = torch.tensor([[0.5, 0.5]], dtype=torch.float64)
    bias = torch.tensor([0.0], dtype=torch.float64)
    sigma = torch.tensor([0.5], dtype=torch.float64)
    with pytest.raises(ValueError, match="sigma length"):
        fes_reweight_grid_kbt(grid, samples, bias, sigma)


def test_effective_sample_size_non_positive_weight_sum_is_nan() -> None:
    zero = effective_sample_size(torch.zeros(4, dtype=torch.float64))
    negative = effective_sample_size(torch.tensor([-1.0, -1.0], dtype=torch.float64))
    assert torch.isnan(zero).item()
    assert torch.isnan(negative).item()
