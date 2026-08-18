"""Round 4 WS6: CompositeBias, umbrella, factory, and introspection bugs."""

from __future__ import annotations

import torch

from tps_cofolding.physics.bias.factory import (
    BiasConfig,
    build_bias,
    resolve_bias_config_from_campaign,
)
from tps_cofolding.physics.bias.introspection import resolve_bias_method_engine
from tps_cofolding.physics.bias.opes_gpu import TorchOPESBias
from tps_cofolding.physics.bias.umbrella import HarmonicUmbrellaBias
from tps_cofolding.physics.bias.walls import CompositeBias, OneSidedWallBias


def test_composite_update_forwards_accepted_kwarg() -> None:
    """Bug: CompositeBias.update dropped accepted= so last_accepted_cv broke with walls."""
    main = TorchOPESBias(ndim=1, device="cpu")
    wall = OneSidedWallBias(
        cv_index=0,
        at=5.0,
        kappa=100.0,
        kind="upper",
        kbt=1.0,
    )
    composite = CompositeBias(main, [wall], cv_names=("cv",), main_ndim=1)

    composite.update(torch.tensor([0.0]), 1, accepted=False)
    assert main.last_accepted_cv is None

    composite.update(torch.tensor([1.0]), 2, accepted=True)
    assert main.last_accepted_cv is not None
    assert main.last_accepted_cv.tolist() == [1.0]


def test_composite_update_forwards_height_scale() -> None:
    """Bug: height_scale was ignored when OPES was wrapped in CompositeBias."""
    main = TorchOPESBias(
        ndim=1,
        kbt=2.0,
        max_bias_height_kbt=100.0,
        pace=1,
        device="cpu",
    )
    composite = CompositeBias(main, [], cv_names=("cv",), main_ndim=1)
    composite.update(torch.tensor([0.0]), 1, height_scale=0.25)
    composite.update(torch.tensor([0.1]), 2, height_scale=0.25)
    assert main.n_kernels == 1
    assert float(main._active_heights()[0]) < 0.5


def test_umbrella_scalar_cv_accepts_torch_tensor() -> None:
    """Bug: _scalar_cv relied on numpy and rejected batched torch CV tensors."""
    bias = HarmonicUmbrellaBias(center=0.0, kappa=10.0, kbt=2.5)
    factor = bias.compute_acceptance_factor(torch.tensor([0.0]), torch.tensor([0.5]))
    assert isinstance(factor, torch.Tensor)
    assert factor.ndim == 0
    assert float(factor.item()) > 0.0


def test_resolve_bias_method_engine_includes_opes_params() -> None:
    """Bug: torch OPES introspection dropped barrier/deposition_mode metadata."""
    bias = build_bias(
        ("phi",),
        engine="torch",
        method="opes_metad",
        kbt=2.5,
        params={
            "barrier": 40.0,
            "biasfactor": 8.0,
            "deposition_mode": "opescom",
            "sigma": 0.2,
        },
        device="cpu",
    )
    method, engine, params = resolve_bias_method_engine(bias)
    assert method == "opes_metad"
    assert engine == "torch"
    assert params["biasfactor"] == 8.0
    assert params["barrier"] == 40.0
    assert params["deposition_mode"] == "opescom"


def test_resolve_bias_config_merges_cli_walls() -> None:
    """Bug: CLI overrides ignored bias.walls replacements."""
    resolved = resolve_bias_config_from_campaign(
        {
            "bias": {
                "cvs": ["rg"],
                "walls": [
                    {"cv": "rg", "at": 1.0, "kappa": 10.0, "kind": "upper"},
                ],
            },
        },
        {
            "walls": [
                {"cv": "rg", "at": 3.0, "kappa": 500.0, "kind": "lower"},
            ],
        },
    )
    assert isinstance(resolved, BiasConfig)
    assert len(resolved.walls) == 1
    assert resolved.walls[0].at == 3.0
    assert resolved.walls[0].kind == "lower"
