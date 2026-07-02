"""Workstream E bugfix tests: cv_factory.py seq_sep residue_index (bug 12)."""

from __future__ import annotations

import pytest
import torch

from tps_cofolding.backends.boltz.cv_factory import make_cv_function


def _tight_cluster():
    return torch.tensor(
        [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]]
    )


def test_ca_contact_count_factory_positional_zero():
    fn = make_cv_function("ca_contact_count")
    assert float(fn(_tight_cluster())) == 0.0


def test_ca_contact_count_factory_with_residue_index():
    ri = torch.tensor([0, 10, 20, 30])
    fn = make_cv_function("ca_contact_count", residue_index=ri)
    assert float(fn(_tight_cluster())) == 6.0


def test_contact_order_factory_with_residue_index():
    ri = torch.tensor([0, 10, 20, 30])
    fn = make_cv_function("contact_order", residue_index=ri)
    assert float(fn(_tight_cluster())) == pytest.approx(1.0)


def test_factory_residue_index_length_mismatch_raises():
    ri = torch.tensor([0, 1])
    fn = make_cv_function("ca_contact_count", residue_index=ri)
    with pytest.raises(ValueError):
        fn(_tight_cluster())
