"""CLI tests for scripts/eval_mdd_tps_fes.py (no GPU / checkpoint run)."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from scripts.eval_mdd_tps_fes import (
    build_arg_parser,
    build_opes_bias,
    build_tps_kernel,
)


def test_build_arg_parser_requires_target_and_kernel() -> None:
    parser = build_arg_parser()
    with pytest.raises(SystemExit):
        parser.parse_args([])
    args = parser.parse_args(
        [
            "--target",
            "1a9u",
            "--yaml",
            "campaign.yaml",
            "--output",
            "out",
            "--kernel",
            "boltz",
        ]
    )
    assert args.target == "1a9u"
    assert args.kernel == "boltz"
    assert args.opes_cv is None  # resolved from campaign bias.cvs when unset
    assert args.n_mc_steps == 200
    assert args.opes_pace is None  # resolved from campaign bias.pace when unset
    assert args.fes_plot_interval == 100


def test_build_tps_kernel_rejects_controller() -> None:
    session = SimpleNamespace(
        bundle=SimpleNamespace(core=MagicMock(name="core")),
        n_sde_steps=64,
        cfg={"system": {"diffusion_steps": 32}},
    )
    with pytest.raises(ValueError, match="not supported"):
        build_tps_kernel(session, "controller")


def test_resolve_eval_n_sde_steps_defaults_to_min() -> None:
    from scripts.eval_mdd_tps_fes import _resolve_eval_n_sde_steps

    session = SimpleNamespace(
        n_sde_steps=64,
        cfg={"system": {"diffusion_steps": 32}},
    )
    assert _resolve_eval_n_sde_steps(session, None) == 32
    assert _resolve_eval_n_sde_steps(session, 48) == 48


def test_build_opes_bias_ligand_cvs_2d() -> None:
    bias = build_opes_bias(
        opes_cv=("ligand_rmsd", "ligand_contacts"),
        cv_fn=MagicMock(),
        device="cpu",
        kbt=2.5,
        biasfactor=10.0,
        barrier=50.0,
        pace=100,
        engine="torch",
    )
    assert bias.ndim == 2
    assert bias.kbt == pytest.approx(2.5)


def test_build_opes_bias_rejects_unknown_cv() -> None:
    with pytest.raises(ValueError, match="MDD TPS FES supports"):
        build_opes_bias(
            opes_cv=("rg", "rmsd"),
            cv_fn=MagicMock(),
            device="cpu",
            kbt=2.5,
            biasfactor=10.0,
            barrier=50.0,
            pace=100,
            engine="torch",
        )
