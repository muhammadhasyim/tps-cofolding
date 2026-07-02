"""Workstream G bugfix tests for scripts/opes_fes_from_state.py."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import torch

from tps_cofolding.physics.bias.opes_gpu import TorchOPESBias


def _explore_state_dict() -> dict:
    bias = TorchOPESBias(
        ndim=2,
        kbt=1.0,
        barrier=5.0,
        biasfactor=10.0,
        explore=True,
        device="cpu",
        dtype=torch.float64,
    )
    cv_a = torch.tensor([7.0, 10.0], dtype=torch.float64)
    cv_b = torch.tensor([9.0, 12.0], dtype=torch.float64)
    bias.batch_update(torch.stack([cv_a, cv_b]), torch.ones(2), base_height=1.0)
    return bias.state_dict()


def test_opes_fes_from_state_accepts_single_target_opes_bias_state(tmp_path: Path) -> None:
    ckpt_path = tmp_path / "single.pt"
    torch.save({"opes_bias_state": _explore_state_dict()}, ckpt_path)
    outfile = tmp_path / "fes.dat"

    with patch("scripts.opes_fes_from_state.fes_state_grid_2d") as mock_grid:
        mock_grid.return_value = torch.zeros(3, 3)
        from scripts.opes_fes_from_state import main

        main(
            [
                "--checkpoint",
                str(ckpt_path),
                "--kt",
                "2.5",
                "--outfile",
                str(outfile),
                "--bin",
                "2,2",
            ]
        )

    assert outfile.is_file()
