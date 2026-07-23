"""CLI tests for scripts/eval_gb99dms_tps_fes.py (no GPU / checkpoint run)."""

from __future__ import annotations

import argparse
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from scripts.eval_gb99dms_tps_fes import (
    build_arg_parser,
    build_opes_bias,
    build_tps_kernel,
)
from tps_cofolding.evaluation.tps.bias_config import cli_bias_overrides_from_args


def test_build_arg_parser_requires_target_and_kernel() -> None:
    parser = build_arg_parser()
    with pytest.raises(SystemExit):
        parser.parse_args([])
    args = parser.parse_args(
        [
            "--target",
            "ubiquitin",
            "--yaml",
            "campaign.yaml",
            "--output",
            "out",
        ]
    )
    assert args.target == "ubiquitin"
    assert args.kernel == "boltz"
    assert args.backend is None
    assert args.opes_cv is None
    assert args.n_mc_steps == 200
    assert args.opes_pace is None
    assert args.bias_engine is None
    # Physical-energy Boltzmann CLI hooks removed (OPES-only Metropolis).
    option_strings = {
        opt
        for action in parser._actions
        for opt in action.option_strings
    }
    assert "--energy-backend" not in option_strings
    assert "--energy-artifact" not in option_strings
    assert "--amaro-checkpoint" not in option_strings


def test_cli_bias_overrides_from_args_collects_explicit_flags() -> None:
    args = argparse.Namespace(
        bias_engine="plumed",
        kbt=3.0,
        opes_pace=5,
        opes_cv=("rg",),
        barrier=80.0,
        biasfactor=12.0,
    )
    overrides = cli_bias_overrides_from_args(args)
    assert overrides["engine"] == "plumed"
    assert overrides["kbt"] == pytest.approx(3.0)
    assert overrides["pace"] == 5
    assert overrides["cvs"] == ("rg",)
    assert overrides["params"] == {"barrier": 80.0, "biasfactor": 12.0}


def test_build_tps_kernel_rejects_controller() -> None:
    session = SimpleNamespace(
        bundle=SimpleNamespace(core=MagicMock(name="core")),
        n_sde_steps=64,
        cfg={"system": {"diffusion_steps": 32}},
    )
    with pytest.raises(ValueError, match="not supported"):
        build_tps_kernel(session, "controller")


def test_resolve_eval_n_sde_steps_defaults_to_min() -> None:
    from scripts.eval_gb99dms_tps_fes import _resolve_eval_n_sde_steps

    session = SimpleNamespace(
        n_sde_steps=64,
        cfg={"system": {"diffusion_steps": 32}},
    )
    assert _resolve_eval_n_sde_steps(session, None) == 32
    assert _resolve_eval_n_sde_steps(session, 48) == 48


def test_build_tps_kernel_dispatch_boltz() -> None:
    session = SimpleNamespace(
        bundle=SimpleNamespace(core=MagicMock(name="core")),
        n_sde_steps=64,
        cfg={"system": {"diffusion_steps": 32}},
    )
    with patch(
        "tps_cofolding.evaluation.tps.backend_setup.build_eval_tps_kernel",
        return_value=MagicMock(name="kernel"),
    ) as mock_fn:
        kernel = build_tps_kernel(session, "boltz")
    assert kernel is mock_fn.return_value
    mock_fn.assert_called_once_with(session, "boltz2", n_sde_steps=32)


def test_build_opes_bias_rg_rmsd_2d() -> None:
    bias = build_opes_bias(
        opes_cv=("rg", "rmsd"),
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


def test_build_opes_bias_rejects_unknown_combo() -> None:
    with pytest.raises(ValueError, match="gb99dms TPS FES"):
        build_opes_bias(
            opes_cv=("rg", "ligand_rmsd"),  # type: ignore[arg-type]
            cv_fn=MagicMock(),
            device="cpu",
            kbt=1.0,
            biasfactor=10.0,
            barrier=50.0,
            pace=500,
            engine="torch",
        )


def test_main_does_not_run_heavy_path_when_patched() -> None:
    from scripts import eval_gb99dms_tps_fes as mod

    fake_args = argparse.Namespace(
        target="ubiquitin",
        yaml=MagicMock(),
        kernel="boltz",
        output=MagicMock(),
        n_mc_steps=2,
        opes_cv=None,
        biasfactor=None,
        barrier=None,
        opes_pace=None,
        bias_engine=None,
        reshuffle_prob=0.0,
        device="cpu",
        cache=None,
        boltz_yaml=None,
        native_cache_dir=MagicMock(),
        reference_fes=None,
        kbt=None,
        cv_x="rg",
        cv_y="rmsd",
        min_kernels=3,
        fes_reweight=False,
        repo_root=None,
        verbose=False,
        n_sde_steps=None,
        integrator="heun",
        compile_denoiser=False,
        compile_mode="default",
    )
    fake_args.yaml.resolve.return_value = fake_args.yaml
    fake_args.output.mkdir = MagicMock()

    with patch.object(mod, "_parse_args", return_value=fake_args):
        with patch.object(mod, "_run_one_target") as mock_run:
            mod.main([])
    mock_run.assert_called_once_with(fake_args)
