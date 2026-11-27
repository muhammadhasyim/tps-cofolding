"""Round 4 WS9: boltz_network_kwargs isolation."""

from __future__ import annotations

import torch

from tps_cofolding.backends.boltz2.network_kwargs import boltz_network_kwargs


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


def test_stripped_kwargs_are_safe_to_reuse_without_mutating_session() -> None:
    """The one-time strip clones tensors; later NFEs can share that object."""
    feats = {"token_pad_mask": torch.ones(1, 4)}
    dc = {"q": torch.zeros(1, 3, 16), "token_trans_bias": torch.zeros(1, 2, 2, 4)}
    raw = {"feats": feats, "diffusion_conditioning": dc, "s_trunk": torch.zeros(1, 2, 8)}
    stripped = boltz_network_kwargs(raw)
    reused = dict(multiplicity=3, **stripped)
    assert reused["feats"]["token_pad_mask"] is stripped["feats"]["token_pad_mask"]
    assert reused["diffusion_conditioning"]["q"] is stripped["diffusion_conditioning"]["q"]
    assert float(raw["feats"]["token_pad_mask"].sum()) == 4.0
    assert float(raw["diffusion_conditioning"]["q"].sum()) == 0.0
