"""Kabsch superposition with atom masks: a mask per atom serves a whole batch, and an empty mask is refused."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from tps_cofolding.cvs.alignment import (
    kabsch_rmsd_aligned_numpy,
    kabsch_rmsd_aligned_torch,
    kabsch_rotation_torch,
)


def test_kabsch_torch_accepts_1d_mask_with_batch() -> None:
    mobile = torch.randn(3, 8, 3)
    reference = torch.randn(3, 8, 3)
    mask = torch.tensor([1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0])
    rot = kabsch_rotation_torch(mobile, reference, mask=mask)
    assert rot.shape == (3, 3, 3)
    rmsd = kabsch_rmsd_aligned_torch(mobile, reference, mask=mask)
    assert rmsd.shape == (3,)
    assert torch.all(rmsd >= 0.0)


def test_kabsch_rmsd_aligned_numpy_rejects_empty_mask() -> None:
    coords_a = np.random.randn(10, 3)
    coords_b = np.random.randn(10, 3)
    with pytest.raises(ValueError, match="at least one atom"):
        kabsch_rmsd_aligned_numpy(coords_a, coords_b, mask=np.zeros(10, dtype=bool))
