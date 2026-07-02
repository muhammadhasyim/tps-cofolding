"""Round 4 WS8: cv_geometric masking and residue_index bugs."""

from __future__ import annotations

import pytest
import torch

from tps_cofolding.backends.boltz.cv_geometric import ca_contact_count, contact_order


class _Shim:
    def __init__(self, coords: torch.Tensor) -> None:
        self.tensor_coords = coords


def _tight_cluster(device: torch.device | None = None) -> torch.Tensor:
    dev = device or torch.device("cpu")
    return torch.tensor(
        [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]],
        device=dev,
    )


def test_ca_contact_count_masks_residue_index_with_atom_mask() -> None:
    """Bug: atom_mask left full-length residue_index and raised ValueError."""
    shim = _Shim(_tight_cluster())
    mask = torch.tensor([True, True, False, False])
    ri = torch.tensor([0, 10, 20, 30])
    assert float(ca_contact_count(shim, atom_mask=mask, residue_index=ri)) == 1.0


def test_contact_order_masks_residue_index_with_atom_mask() -> None:
    shim = _Shim(_tight_cluster())
    mask = torch.tensor([True, True, False, False])
    ri = torch.tensor([0, 10, 20, 30])
    assert float(contact_order(shim, atom_mask=mask, residue_index=ri)) == pytest.approx(1.0)


def test_residue_index_length_mismatch_still_raises_without_mask() -> None:
    shim = _Shim(_tight_cluster())
    with pytest.raises(ValueError):
        ca_contact_count(shim, residue_index=torch.tensor([0, 1]))
