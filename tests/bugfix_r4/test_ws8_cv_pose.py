"""Round 4 WS8: cv_pose device and empty-ligand bugs."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from types import SimpleNamespace

from tps_cofolding.backends.boltz.cv_pose import (
    _ligand_pose_rmsd_from_coords,
    ligand_pocket_distance,
    ligand_pose_rmsd,
    make_ligand_pose_rmsd_cv,
    protein_ligand_contacts,
    protein_ligand_hbond_count,
)


def _empty_ligand_indexer() -> SimpleNamespace:
    return SimpleNamespace(
        ligand_idx=np.array([], dtype=np.int64),
        pocket_heavy_idx=np.array([], dtype=np.int64),
        ligand_no_idx=np.array([], dtype=np.int64),
        pocket_no_idx=np.array([], dtype=np.int64),
        pocket_ca_idx=np.array([], dtype=np.int64),
        protein_ca_idx=np.array([0, 1, 2], dtype=np.int64),
        ref_ligand=np.empty((0, 3)),
        ref_pocket_ca=np.empty((0, 3)),
        ref_protein_ca=np.zeros((3, 3)),
    )


class _Shim:
    def __init__(self, device: torch.device) -> None:
        self.tensor_coords = torch.zeros(1, 4, 3, device=device)


def test_empty_ligand_pose_rmsd_returns_zero_on_coord_device(requires_cuda) -> None:
    """Bug: empty-ligand early return used CPU scalar on GPU snapshots."""
    dev = requires_cuda
    out = ligand_pose_rmsd(_Shim(dev), _empty_ligand_indexer())
    assert out.shape == ()
    assert float(out) == 0.0
    assert out.device.type == "cuda"


def test_empty_ligand_pocket_distance_returns_zero_on_coord_device(requires_cuda) -> None:
    dev = requires_cuda
    out = ligand_pocket_distance(_Shim(dev), _empty_ligand_indexer())
    assert float(out) == 0.0
    assert out.device.type == "cuda"


def test_empty_ligand_contacts_and_hbonds_return_zero_on_coord_device(requires_cuda) -> None:
    dev = requires_cuda
    shim = _Shim(dev)
    idx = _empty_ligand_indexer()
    contacts = protein_ligand_contacts(shim, idx)
    hbonds = protein_ligand_hbond_count(shim, idx)
    assert float(contacts) == 0.0
    assert contacts.device.type == "cuda"
    assert float(hbonds) == 0.0
    assert hbonds.device.type == "cuda"


def test_ligand_pose_rmsd_from_coords_empty_ligand_is_zero_not_nan() -> None:
    """Bug: tensor-path pose RMSD returned NaN when ligand_idx was empty."""
    indexer = _empty_ligand_indexer()
    x = torch.zeros(4, 3)
    out = _ligand_pose_rmsd_from_coords(x, indexer)
    assert float(out) == 0.0


def test_make_ligand_pose_rmsd_cv_empty_ligand_tensor_path(requires_cuda) -> None:
    dev = requires_cuda
    fn = make_ligand_pose_rmsd_cv("ligand_rmsd", _empty_ligand_indexer())
    out = fn(torch.zeros(4, 3, device=dev))
    assert float(out) == 0.0
    assert out.device.type == "cuda"
