"""Tests for external CIF/PDB → Boltz-order terminal ensemble adapter."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tps_cofolding.evaluation.external.ensemble_adapter import (
    ComputeCost,
    write_external_terminal_ensemble,
)
from tps_cofolding.evaluation.suite.baseline_runner import BaselineMode, TERMINAL_ENSEMBLE_FILENAME


def test_baseline_mode_external_values() -> None:
    assert BaselineMode.OF3P_IID.value == "of3p_iid"
    assert BaselineMode.CONFORNETS.value == "confornets"
    assert BaselineMode.AFSAMPLE3.value == "afsample3"
    assert BaselineMode.CONFORMIX.value == "conformix"
    assert BaselineMode.SHALLOW_MSA.value == "shallow_msa"


def test_write_external_terminal_ensemble(tmp_path: Path) -> None:
    coords = np.random.randn(5, 12, 3).astype(np.float32)
    cost = ComputeCost(
        wall_seconds=12.5,
        gpu_seconds=10.0,
        n_model_forwards=40,
        n_samples=5,
        method="of3p_iid",
    )
    out = write_external_terminal_ensemble(
        tmp_path / TERMINAL_ENSEMBLE_FILENAME,
        coords,
        sampling_mode=BaselineMode.OF3P_IID.value,
        compute_cost=cost,
        extra={"note": "unit-test"},
    )
    data = np.load(out)
    assert data["coords"].shape == (5, 12, 3)
    assert data["weights"].shape == (5,)
    assert str(data["sampling_mode"]) == "of3p_iid"
    assert float(data["compute_wall_seconds"]) == pytest.approx(12.5)
    assert int(data["compute_n_model_forwards"]) == 40


def test_write_external_rejects_bad_shape(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="\\(n, N, 3\\)"):
        write_external_terminal_ensemble(
            tmp_path / "bad.npz",
            np.zeros((3, 3), dtype=np.float32),
            sampling_mode="of3p_iid",
        )
