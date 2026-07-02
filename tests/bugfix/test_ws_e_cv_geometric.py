"""Workstream E bugfix tests: cv_geometric.py (bugs 4, 6, 12)."""

from __future__ import annotations

import pytest
import torch

from tps_cofolding.backends.boltz.cv_geometric import (
    ca_contact_count,
    contact_order,
    make_boltz_plddt_predictor,
    make_sigma_cv,
)
from tps_cofolding.backends.boltz.snapshot import BoltzSnapshot, TrajFrame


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


def test_plddt_predictor_maps_trunk_keys_and_defaults_multiplicity():
    conf = _FakeConfidence()
    model = _FakeModel(conf)
    nkw = _trunk_kwargs()
    predictor = make_boltz_plddt_predictor(model, nkw)
    out = predictor(torch.zeros(1, 4, 3))
    # The predictor detaches s/z, so compare storage identity, not object identity.
    assert conf.seen["s"].data_ptr() == nkw["s_trunk"].data_ptr()
    assert conf.seen["z"].data_ptr() == nkw["z_trunk"].data_ptr()
    assert conf.seen["multiplicity"] == 1
    assert out.dim() == 0


def test_plddt_predictor_prefers_explicit_s_z_and_multiplicity():
    conf = _FakeConfidence()
    model = _FakeModel(conf)
    nkw = _trunk_kwargs()
    nkw["s"] = torch.ones(1, 4, 8)
    nkw["z"] = torch.ones(1, 4, 4, 8)
    nkw["multiplicity"] = 3
    predictor = make_boltz_plddt_predictor(model, nkw)
    predictor(torch.zeros(1, 4, 3))
    assert conf.seen["s"].data_ptr() == nkw["s"].data_ptr()
    assert conf.seen["z"].data_ptr() == nkw["z"].data_ptr()
    assert conf.seen["multiplicity"] == 3


def test_plddt_predictor_missing_keys_raises():
    conf = _FakeConfidence()
    model = _FakeModel(conf)
    nkw = _trunk_kwargs()
    del nkw["s_trunk"]  # no s / s_trunk at all
    with pytest.raises(KeyError):
        make_boltz_plddt_predictor(model, nkw)


# --- Bug 6: make_sigma_cv resolves device from the coordinate tensor -----------


def test_sigma_cv_trajframe_value_cpu():
    frame = TrajFrame(coords=torch.zeros(1, 4, 3), step_index=0, sigma=1.5)
    cv = make_sigma_cv()
    out = cv(frame)
    assert float(out) == pytest.approx(1.5)
    assert out.device.type == "cpu"


def test_sigma_cv_snapshot_missing_sigma_is_zero():
    snap = BoltzSnapshot.from_gpu_batch(torch.zeros(1, 4, 3), sigma=None)
    out = make_sigma_cv()(snap)
    assert float(out) == 0.0


def test_sigma_cv_snapshot_device_from_tensor_coords(requires_cuda):
    dev = requires_cuda
    snap = BoltzSnapshot.from_gpu_batch(torch.zeros(1, 4, 3, device=dev), sigma=0.3)
    # BoltzSnapshot has no ``.coords`` attribute; device must come from
    # ``tensor_coords`` rather than defaulting to CPU.
    out = make_sigma_cv()(snap)
    assert out.device.type == "cuda"


# --- Bug 12: sequence-separation CVs honour residue_index ----------------------


class _Shim:
    def __init__(self, x):
        self.tensor_coords = x


def _tight_cluster():
    # Four points inside an 8 A ball so distance never gates the contact.
    return torch.tensor(
        [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]]
    )


def test_ca_contact_count_positional_vs_residue_index():
    shim = _Shim(_tight_cluster())
    # Positional separation for 4 rows never reaches seq_sep=6.
    assert float(ca_contact_count(shim)) == 0.0
    # Residue indices spaced by 10 make every pair long-range.
    ri = torch.tensor([0, 10, 20, 30])
    assert float(ca_contact_count(shim, residue_index=ri)) == 6.0


def test_contact_order_positional_vs_residue_index():
    shim = _Shim(_tight_cluster())
    assert float(contact_order(shim)) == 0.0
    ri = torch.tensor([0, 10, 20, 30])
    assert float(contact_order(shim, residue_index=ri)) == pytest.approx(1.0)


def test_residue_index_length_mismatch_raises():
    shim = _Shim(_tight_cluster())
    with pytest.raises(ValueError):
        ca_contact_count(shim, residue_index=torch.tensor([0, 1]))
