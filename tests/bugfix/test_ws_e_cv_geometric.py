"""Workstream E bugfix tests: cv_geometric.py (bugs 4, 6, 12)."""

from __future__ import annotations

import pytest
import torch

from tps_cofolding.cvs.contacts import contact_order


# --- Bug 4: pLDDT predictor accepts s_trunk/z_trunk and defaults multiplicity --


class _FakeConfidence:
    def __init__(self):
        self.seen = None

    def __call__(self, **kwargs):
        self.seen = kwargs
        n = kwargs["x_pred"].shape[1]
        return {"plddt": torch.zeros(1, n, 10)}


class _FakeModel:
    def __init__(self, conf):
        self.confidence_module = conf


def _trunk_kwargs():
    return {
        "s_inputs": torch.zeros(1, 4, 8),
        "s_trunk": torch.zeros(1, 4, 8),
        "z_trunk": torch.zeros(1, 4, 4, 8),
        "feats": {"dummy": torch.zeros(1)},
        "pred_distogram_logits": torch.zeros(1, 4, 4, 64),
    }


# --- Bug 6: make_sigma_cv resolves device from the coordinate tensor -----------


# --- Bug 12: sequence-separation CVs honour residue_index ----------------------


class _Shim:
    def __init__(self, x):
        self.tensor_coords = x


def _tight_cluster():
    # Four points inside an 8 A ball so distance never gates the contact.
    return torch.tensor(
        [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]]
    )


def test_contact_order_positional_vs_residue_index():
    shim = _Shim(_tight_cluster())
    assert float(contact_order(shim)) == 0.0
    ri = torch.tensor([0, 10, 20, 30])
    assert float(contact_order(shim, residue_index=ri)) == pytest.approx(1.0)


