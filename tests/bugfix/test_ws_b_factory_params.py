"""Workstream B bug 2: factory maps YAML params to TorchOPESBias."""

from __future__ import annotations

import math

import pytest
import torch

from tps_cofolding.physics.bias.factory import build_bias
from tps_cofolding.physics.bias.opes_gpu import TorchOPESBias


def test_build_bias_maps_all_torch_opes_params() -> None:
    bias = build_bias(
        ("phi", "psi"),
        engine="torch",
        method="opes_metad",
        kbt=2.5,
        pace=3,
        params={
            "barrier": 40.0,
            "biasfactor": 8.0,
            "epsilon": 1e-4,
            "compression_threshold": 1.5,
            "fixed_sigma": [0.2, 0.3],
            "sigma_min": [0.05, 0.05],
            "no_zed": True,
            "deposition_mode": "opescom",
            "max_bias_height_kbt": 2.0,
            "cv_period": [math.pi, math.pi],
            "kernel_cutoff": 5.5,
            "nlist_distance": 3.0,
        },
        device="cpu",
    )
    assert isinstance(bias, TorchOPESBias)
    assert bias.epsilon == pytest.approx(1e-4)
    assert bias.compression_threshold == pytest.approx(1.5)
    assert bias.fixed_sigma is not None
    assert bias.fixed_sigma.tolist() == pytest.approx([0.2, 0.3])
    assert bias.sigma_min.tolist() == pytest.approx([0.05, 0.05])
    assert bias.no_zed is True
    assert bias.deposition_mode == "opescom"
    assert bias.max_bias_height_kbt == pytest.approx(2.0)
    assert bias.cv_period is not None
    assert bias.cv_period.tolist() == pytest.approx([math.pi, math.pi])
    assert bias.kernel_cutoff == pytest.approx(5.5)
    assert bias.nlist_distance == pytest.approx(3.0)
    assert bias.pace == 3
