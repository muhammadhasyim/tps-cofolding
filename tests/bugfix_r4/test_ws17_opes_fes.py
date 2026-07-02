"""Round 4 WS17: workflows/viz/opes_fes checkpoint loading validation."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from tps_cofolding.workflows.viz import opes_fes


def test_load_any_opes_biases_rejects_non_dict_pool_biases(tmp_path: Path) -> None:
    """Bug: non-dict pool biases raised opaque dict() TypeError."""
    ckpt = tmp_path / "bad.pt"
    torch.save(
        {
            "per_target_opes_state": {"biases": "not-a-dict"},
            "opes_bias_state": {"kernels": [], "ndim": 1},
        },
        ckpt,
    )
    with pytest.raises(ValueError, match="biases.*dict"):
        opes_fes.load_any_opes_biases_from_checkpoint(ckpt)


def test_load_pool_biases_rejects_non_dict_pool_biases(tmp_path: Path) -> None:
    ckpt = tmp_path / "bad_pool.pt"
    torch.save({"per_target_opes_state": {"biases": ["not", "a", "dict"]}}, ckpt)
    with pytest.raises(ValueError, match="biases.*dict"):
        opes_fes.load_pool_biases_from_checkpoint(ckpt)
