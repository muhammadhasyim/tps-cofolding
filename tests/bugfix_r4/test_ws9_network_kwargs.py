"""Round 4 WS9: boltz_network_kwargs isolation."""

from __future__ import annotations

import torch

from tps_cofolding.backends.boltz.network_kwargs import boltz_network_kwargs


def test_boltz_network_kwargs_copies_nested_feats() -> None:
    """Bug: shallow copy aliased feats so downstream mutation corrupted session nck."""
    feats = {"token_pad_mask": torch.ones(1, 4)}
    raw = {"feats": feats, "s_trunk": torch.zeros(1, 2, 8)}
    out = boltz_network_kwargs(raw)
    out["feats"]["token_pad_mask"][0, 0] = 99.0
    assert float(raw["feats"]["token_pad_mask"][0, 0]) == 1.0


def test_boltz_network_kwargs_copies_diffusion_conditioning() -> None:
    dc = {"q": torch.zeros(1, 3, 16)}
    raw = {"diffusion_conditioning": dc, "s_trunk": torch.zeros(1, 2, 8)}
    out = boltz_network_kwargs(raw)
    out["diffusion_conditioning"]["q"][0, 0, 0] = 42.0
    assert float(raw["diffusion_conditioning"]["q"][0, 0, 0]) == 0.0
