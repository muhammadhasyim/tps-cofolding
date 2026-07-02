"""Round 4 WS9: boltz2_lora checkpoint loading."""

from __future__ import annotations

import torch
from torch import nn

from tps_cofolding.backends.boltz.boltz2_lora import LoRALinear, load_boltz_model_state_dict


class _LoRAWrap(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lin = LoRALinear(nn.Linear(2, 3), rank=2, alpha=2.0)


def test_load_boltz_model_state_dict_prefers_plain_linear_keys() -> None:
    """Bug: duplicate plain and nested keys left stale .linear.* weights loaded."""
    model = _LoRAWrap()
    plain_w = torch.full((3, 2), 7.0)
    plain_b = torch.full((3,), -3.0)
    stale_w = torch.zeros(3, 2)
    state = {
        "lin.weight": plain_w,
        "lin.bias": plain_b,
        "lin.linear.weight": stale_w,
        "lin.linear.bias": torch.zeros(3),
    }
    load_boltz_model_state_dict(model, state, strict=False)
    torch.testing.assert_close(model.lin.linear.weight, plain_w)
    torch.testing.assert_close(model.lin.linear.bias, plain_b)
