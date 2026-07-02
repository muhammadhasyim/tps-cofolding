"""CLI tests for scripts/eval_torchmd_tps_fes.py."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from scripts.eval_torchmd_tps_fes import build_arg_parser, build_tps_kernel


def test_build_arg_parser_defaults_boltz() -> None:
    parser = build_arg_parser()
    args = parser.parse_args(
        [
            "--target",
            "chignolin",
            "--yaml",
            "campaign.yaml",
            "--output",
            "out",
        ]
    )
    assert args.target == "chignolin"
    assert args.kernel == "boltz"
    assert args.opes_cv is None  # resolved from campaign bias.cvs when unset


def test_build_tps_kernel_dispatch_boltz() -> None:
    session = SimpleNamespace(
        bundle=SimpleNamespace(core=MagicMock(name="core")),
        n_sde_steps=64,
        cfg={"system": {"diffusion_steps": 32}},
    )
    with patch(
        "tps_cofolding.evaluation.tps.boltz_heun_kernel.BoltzHeunKernel",
        return_value=MagicMock(name="kernel"),
    ) as mock_cls:
        kernel = build_tps_kernel(session, "boltz")
    assert kernel is mock_cls.return_value
    mock_cls.assert_called_once_with(session.bundle.core, n_steps=32)


def test_build_tps_kernel_rejects_controller() -> None:
    session = SimpleNamespace(
        bundle=SimpleNamespace(core=MagicMock(name="core")),
        n_sde_steps=32,
        cfg={"system": {"diffusion_steps": 32}},
    )
    with pytest.raises(ValueError, match="checkpoint"):
        build_tps_kernel(session, "controller")
