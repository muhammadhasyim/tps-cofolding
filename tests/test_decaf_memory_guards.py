"""Guards that keep large-system DeCAF sampling under GPU memory budgets."""

from __future__ import annotations

from unittest.mock import MagicMock

import torch

from tps_cofolding.backends.decaf.sampler_core import _decaf_step
from tps_cofolding.backends.decaf.session import (
    _release_trunk_modules_to_cpu,
    _slim_feats_for_score_model,
)


def test_decaf_step_calls_forward_under_inference_mode() -> None:
    """Score-model forwards must not build autograd graphs across SDE steps."""

    class _Probe(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.saw_inference_mode = False
            self.saw_training_false = False

        def decaf_forward(self, *args, training=True, **kwargs):
            self.saw_inference_mode = not torch.is_grad_enabled()
            self.saw_training_false = training is False
            x = args[0]
            return torch.zeros_like(x)

    module = _Probe()
    coords = torch.zeros(1, 4, 3, requires_grad=True)
    nck = {
        "feats": {"atom_pad_mask": torch.ones(1, 4)},
        "multiplicity": 1,
    }
    _decaf_step(
        coords,
        sigma_t=1.0,
        sigma_r=0.5,
        decaf_module=module,
        nck=nck,
        use_sde=True,
        sde_gamma=1.0,
    )
    assert module.saw_inference_mode is True
    assert module.saw_training_false is True


def test_slim_feats_drops_msa_tensors() -> None:
    feats = {
        "atom_pad_mask": torch.ones(1, 8),
        "token_pad_mask": torch.ones(1, 2),
        "msa": torch.zeros(1, 1024, 2, 32),
        "msa_mask": torch.ones(1, 1024, 2),
        "deletion_mean": torch.zeros(1, 2),
        "profile": torch.zeros(1, 2, 32),
        "ref_pos": torch.zeros(1, 8, 3),
    }
    slim = _slim_feats_for_score_model(feats)
    assert "msa" not in slim
    assert "msa_mask" not in slim
    assert "profile" not in slim
    assert "atom_pad_mask" in slim
    assert "ref_pos" in slim


def test_release_trunk_modules_to_cpu() -> None:
    trunk = torch.nn.Linear(4, 4)
    head = torch.nn.Linear(4, 4)
    model = MagicMock()
    model.named_children.return_value = [("pairformer_module", trunk), ("decaf_head", head)]
    if torch.cuda.is_available():
        trunk.cuda()
        head.cuda()
        _release_trunk_modules_to_cpu(model)
        assert next(trunk.parameters()).device.type == "cpu"
        assert next(head.parameters()).device.type == "cuda"
    else:
        _release_trunk_modules_to_cpu(model)  # no-op safe on CPU-only hosts
