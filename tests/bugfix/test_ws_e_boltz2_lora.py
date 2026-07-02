"""Workstream E bugfix test: boltz2_lora.py partial-load logging (bug 11)."""

from __future__ import annotations

import torch
from torch import nn

from tps_cofolding.backends.boltz.boltz2_lora import load_boltz_model_state_dict


class _Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Linear(2, 3)
        self.b = nn.Linear(3, 4)


def test_partial_load_logs_skipped_and_missing(caplog):
    model = _Model()
    state = {
        "a.weight": torch.zeros(3, 2),
        "a.bias": torch.zeros(3),
        "unknown.key": torch.zeros(5),
        "b.weight": torch.zeros(2, 2),  # shape mismatch vs (4, 3)
    }
    with caplog.at_level("WARNING"):
        missing, unexpected = load_boltz_model_state_dict(model, state, strict=False)

    text = "\n".join(r.message for r in caplog.records)
    assert "not present in model" in text  # unknown.key
    assert "shape mismatch" in text  # b.weight
    assert "no checkpoint value" in text  # b.weight/b.bias missing

    assert "b.weight" in missing
    assert "b.bias" in missing
    # unknown.key was filtered out before load_state_dict, so it is not reported
    # as unexpected by torch.
    assert "unknown.key" not in unexpected


def test_full_load_no_warnings(caplog):
    model = _Model()
    state = dict(model.state_dict())
    with caplog.at_level("WARNING"):
        missing, unexpected = load_boltz_model_state_dict(model, state, strict=False)
    assert not missing
    assert not unexpected
    assert not [r for r in caplog.records if r.levelname == "WARNING"]
