"""Round 4 WS10: network conditioning kwargs defaults."""

from __future__ import annotations

import torch

from tps_cofolding.backends.boltz2.network_kwargs import build_network_condition_kwargs


def test_build_network_condition_kwargs_treats_none_steering_as_default() -> None:
    """Bug: explicit steering_args=None was forwarded and crashed downstream."""
    import pytest

    pytest.importorskip("pytorch_lightning")
    pytest.importorskip("rdkit")
    bundle = {
        "s_trunk": torch.zeros(1),
        "s_inputs": torch.zeros(1),
        "feats": {},
        "diffusion_conditioning": torch.zeros(1),
        "steering_args": None,
    }
    out = build_network_condition_kwargs(bundle)
    assert out["steering_args"] is not None
    assert out["steering_args"]["fk_steering"] is False
    assert out["steering_args"]["physical_guidance_update"] is False
    assert out["steering_args"]["contact_guidance_update"] is False
