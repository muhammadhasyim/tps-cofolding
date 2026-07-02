"""Round 4 WS6: TorchOPESBias serialization and periodic zed bugs."""

from __future__ import annotations

import math

import torch

from tps_cofolding.physics.bias.opes_gpu import TorchOPESBias


def test_fresh_bias_has_saved_cv_metadata_defaults() -> None:
    """Bug: saved_bias_cv attrs existed only after load_state()."""
    bias = TorchOPESBias(ndim=1, device="cpu")
    assert bias.saved_bias_cv is None
    assert bias.saved_bias_cv_names is None


def test_update_zed_uses_minimum_image_for_periodic_cvs() -> None:
    """Bug: _update_zed ignored cv_period, mis-normalizing wrapped kernels."""
    bias = TorchOPESBias(
        ndim=1,
        kbt=1.0,
        barrier=5.0,
        biasfactor=10.0,
        cv_period=2 * math.pi,
        fixed_sigma=0.2,
        pace=1,
        device="cpu",
    )
    bias.update(torch.tensor([0.1]), 1)
    bias.update(torch.tensor([2 * math.pi - 0.1]), 2)

    v_mid = float(bias.evaluate(torch.tensor([0.0])))
    v_wrap = float(bias.evaluate(torch.tensor([2 * math.pi - 0.05])))
    assert abs(v_mid - v_wrap) < 0.15
    assert float(bias.zed) > 10.0
