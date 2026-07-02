"""Round 4 WS7: boltz_interface rollout conditioning alignment."""

from __future__ import annotations

import torch

from tps_cofolding.core import boltz_interface


def test_network_condition_kwargs_for_rollout_eval_slices_when_trunk_exceeds_coords() -> None:
    """Training micro-batch nck must slice to the rollout coordinate batch."""
    x_batch = torch.zeros(1, 10, 3)
    nck = {
        "s_trunk": torch.arange(8).view(8, 1, 1).float(),
        "s_inputs": torch.arange(16).view(8, 2).float(),
        "feats": {"token_pad_mask": torch.ones(8, 4)},
        "multiplicity": 8,
    }
    out = boltz_interface.network_condition_kwargs_for_rollout_eval(nck, x_batch)
    assert out is not None
    assert out["multiplicity"] == 1
    assert out["s_trunk"].shape[0] == 1
    assert torch.allclose(out["s_trunk"], nck["s_trunk"][:1])


def test_network_condition_kwargs_for_rollout_eval_keeps_full_micro_batch() -> None:
    """B>1 rollout with already-expanded trunk must keep multiplicity=1."""
    x_batch = torch.zeros(4, 10, 3)
    nck = {"s_trunk": torch.zeros(4, 5, 32)}
    out = boltz_interface.network_condition_kwargs_for_rollout_eval(nck, x_batch)
    assert out is not None
    assert out["multiplicity"] == 1
    assert out["s_trunk"].shape[0] == 4
