"""Round 4 WS8: cv_factory masking and diagnostic residue_index bugs."""

from __future__ import annotations

import pytest
import torch

from tps_cofolding.backends.boltz.cv_factory import (
    build_diagnostic_cv_functions,
    make_cv_function,
)


def _tight_cluster() -> torch.Tensor:
    return torch.tensor(
        [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]]
    )


def test_factory_ca_contact_count_masks_residue_index_with_atom_mask() -> None:
    """Bug: make_cv_function did not align residue_index with atom_mask."""
    mask = torch.tensor([True, True, False, False])
    ri = torch.tensor([0, 10, 20, 30])
    fn = make_cv_function("ca_contact_count", atom_mask=mask, residue_index=ri)
    assert float(fn(_tight_cluster())) == 1.0


def test_factory_contact_order_masks_residue_index_with_atom_mask() -> None:
    mask = torch.tensor([True, True, False, False])
    ri = torch.tensor([0, 10, 20, 30])
    fn = make_cv_function("contact_order", atom_mask=mask, residue_index=ri)
    assert float(fn(_tight_cluster())) == pytest.approx(1.0)


def test_build_diagnostic_cv_functions_forwards_residue_index() -> None:
    """Bug: diagnostic CV builders ignored residue_index for all-atom coords."""
    ri = torch.tensor([0, 10, 20, 30])
    fns = build_diagnostic_cv_functions("ca_contact_count", residue_index=ri)
    assert fns is not None
    assert float(fns["ca_contact_count"](_tight_cluster())) == 6.0
