"""Tests for config-driven bias factory (torch path; no PLUMED required)."""

from __future__ import annotations

import pytest

from tps_cofolding.physics.bias.factory import (
    BiasConfig,
    bias_config_from_campaign,
    build_bias,
    build_bias_from_config,
    load_bias_from_campaign_yaml,
    resolve_bias_config_from_campaign,
)
from tps_cofolding.physics.bias.opes_gpu import TorchOPESBias
from tps_cofolding.physics.bias.umbrella import HarmonicUmbrellaBias


def test_bias_config_from_dict() -> None:
    cfg = BiasConfig.from_dict(
        {
            "engine": "torch",
            "method": "opes_metad",
            "cvs": ["rg", "rmsd"],
            "kbt": 2.5,
            "pace": 10,
            "params": {"barrier": 40.0, "biasfactor": 8.0},
        }
    )
    assert cfg.engine == "torch"
    assert cfg.method == "opes_metad"
    assert cfg.cvs == ("rg", "rmsd")
    assert cfg.kbt == pytest.approx(2.5)
    assert cfg.pace == 10
    assert cfg.params == {"barrier": 40.0, "biasfactor": 8.0}


def test_bias_config_from_campaign_prefers_bias_block() -> None:
    cfg = bias_config_from_campaign(
        {
            "bias": {
                "engine": "torch",
                "method": "opes_metad",
                "cvs": ["rg", "rmsd"],
                "params": {"barrier": 30.0, "biasfactor": 5.0},
            },
            "opes": {
                "barrier": 99.0,
                "bias_cv": ["ligand_rmsd"],
            },
        }
    )
    assert cfg.cvs == ("rg", "rmsd")
    assert cfg.params["barrier"] == pytest.approx(30.0)


def test_bias_config_from_campaign_legacy_opes() -> None:
    cfg = bias_config_from_campaign(
        {
            "opes": {
                "kbt": 3.0,
                "pace": 2,
                "barrier": 25.0,
                "biasfactor": 12.0,
                "bias_cv": ["ligand_rmsd", "ligand_contacts"],
            }
        }
    )
    assert cfg.engine == "plumed"
    assert cfg.method == "opes_metad"
    assert cfg.kbt == pytest.approx(3.0)
    assert cfg.pace == 2
    assert cfg.cvs == ("ligand_rmsd", "ligand_contacts")
    assert cfg.params == {"barrier": 25.0, "biasfactor": 12.0}


def test_resolve_bias_config_cli_overrides() -> None:
    campaign = {
        "bias": {
            "cvs": ["rg", "rmsd"],
            "params": {"barrier": 50.0, "biasfactor": 10.0},
            "pace": 1,
        }
    }
    resolved = resolve_bias_config_from_campaign(
        campaign,
        {"params": {"barrier": 80.0}, "pace": 5, "cvs": ("rg",)},
    )
    assert resolved.cvs == ("rg",)
    assert resolved.pace == 5
    assert resolved.params["barrier"] == pytest.approx(80.0)
    assert resolved.params["biasfactor"] == pytest.approx(10.0)


def test_build_bias_torch_opes_2d() -> None:
    bias = build_bias(
        ("rg", "rmsd"),
        engine="torch",
        method="opes_metad",
        kbt=2.5,
        params={"barrier": 50.0, "biasfactor": 10.0, "sigma": "ADAPTIVE"},
        pace=100,
        device="cpu",
    )
    assert isinstance(bias, TorchOPESBias)
    assert bias.ndim == 2
    assert bias.kbt == pytest.approx(2.5)
    assert bias.pace == 100


def test_build_bias_torch_restraint() -> None:
    bias = build_bias(
        ("rg",),
        engine="torch",
        method="restraint",
        kbt=1.0,
        params={"at": 1.5, "kappa": 250.0},
        device="cpu",
    )
    assert isinstance(bias, HarmonicUmbrellaBias)


def test_build_bias_rejects_empty_cvs() -> None:
    with pytest.raises(ValueError, match="at least one CV"):
        build_bias((), engine="torch", method="opes_metad", kbt=1.0)


def test_build_bias_from_config_dict() -> None:
    bias = build_bias_from_config(
        {
            "engine": "torch",
            "method": "opes_metad",
            "cvs": ["rg"],
            "kbt": 2.0,
            "params": {"barrier": 10.0, "biasfactor": 7.0, "sigma": "ADAPTIVE"},
        },
        device="cpu",
    )
    assert isinstance(bias, TorchOPESBias)
    assert bias.ndim == 1


def test_load_bias_from_campaign_yaml() -> None:
    bias = load_bias_from_campaign_yaml(
        {
            "bias": {
                "engine": "torch",
                "method": "opes_metad",
                "cvs": ["rg", "rmsd"],
                "params": {"barrier": 50.0, "biasfactor": 10.0, "sigma": "ADAPTIVE"},
            }
        },
        device="cpu",
        cli_overrides={"params": {"barrier": 60.0}},
    )
    assert isinstance(bias, TorchOPESBias)
    assert bias.barrier == pytest.approx(60.0)
