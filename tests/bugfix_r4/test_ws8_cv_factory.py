"""Round 4 WS8: cv_factory masking and diagnostic residue_index bugs."""

from __future__ import annotations

import pytest
import torch

from tps_cofolding.cvs.builders import make_cv_function


def _tight_cluster() -> torch.Tensor:
    return torch.tensor(
        [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]]
    )


def test_factory_contact_order_masks_residue_index_with_atom_mask() -> None:
    mask = torch.tensor([True, True, False, False])
    ri = torch.tensor([0, 10, 20, 30])
    fn = make_cv_function("contact_order", atom_mask=mask, residue_index=ri)
    assert float(fn(_tight_cluster())) == pytest.approx(1.0)


