"""Tests for masked rmsd_to_state reference loading."""

from __future__ import annotations

import numpy as np
import torch

from tps_cofolding.core.bridge import kabsch_rmsd_aligned_torch
from tps_cofolding.evaluation.tps.studies._kernel_build import (
    _reference_atom_mask_from_npz,
)


def test_reference_mask_ignores_origin_placeholders() -> None:
    coords = np.array(
        [
            [1.0, 2.0, 3.0],
            [0.0, 0.0, 0.0],
            [4.0, 5.0, 6.0],
        ],
        dtype=np.float64,
    )
    all_ones = np.ones(3, dtype=np.float64)
    mask = _reference_atom_mask_from_npz(coords, all_ones)
    assert mask is not None
    assert mask.tolist() == [True, False, True]

    mobile = torch.tensor(
        [[1.5, 2.5, 3.5], [9.0, 9.0, 9.0], [4.1, 5.1, 6.1]],
        dtype=torch.float64,
    )
    ref = torch.tensor(coords, dtype=torch.float64)
    rmsd_masked = kabsch_rmsd_aligned_torch(
        mobile.unsqueeze(0),
        ref.unsqueeze(0),
        mask=mask.unsqueeze(0),
    )
    rmsd_all = kabsch_rmsd_aligned_torch(
        mobile.unsqueeze(0),
        ref.unsqueeze(0),
    )
    assert float(rmsd_masked.item()) < float(rmsd_all.item())
    assert float(rmsd_masked.item()) < 1.0


def test_reference_mask_from_partial_atom_mask_npz() -> None:
    coords = np.array([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=np.float64)
    mask_np = np.array([1.0, 0.0], dtype=np.float64)
    mask = _reference_atom_mask_from_npz(coords, mask_np)
    assert mask is not None
    assert mask.tolist() == [True, False]


def test_reference_mask_none_when_fully_mapped() -> None:
    coords = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float64)
    mask_np = np.ones(2, dtype=np.float64)
    mask = _reference_atom_mask_from_npz(coords, mask_np)
    assert mask is None


def test_reference_mask_excludes_origin_rows_even_when_they_are_few() -> None:
    """An unresolved atom is at the origin whatever its share of the structure.

    The kinase references carry 31 such rows out of 3629 (under one percent);
    left in, they add ~5 A to every rmsd_to_state reading.
    """
    coords = np.random.default_rng(0).normal(size=(400, 3)) * 20.0 + 50.0
    coords[7] = 0.0
    coords[300] = 0.0
    mask = _reference_atom_mask_from_npz(coords, np.ones(400))
    assert mask is not None
    assert not mask[7] and not mask[300]
    assert int(mask.sum()) == 398
