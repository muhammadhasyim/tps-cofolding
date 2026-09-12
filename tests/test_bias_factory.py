"""Tests for config-driven bias factory (torch path; no PLUMED required)."""

from __future__ import annotations

import pytest

from tps_cofolding.physics.bias.factory import (
    BiasConfig,
    WallSpec,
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


# --- the unbiased arm: bias.method none -----------------------------------
#
# The five-method ablation needs a genuinely unbiased reference arm. A
# zero-height OPES would not do: it still enters the Metropolis acceptance
# through the bias difference term, so the chain would not be IID. The arm is
# therefore the *absence* of a bias object, and every consumer has to handle
# ``None`` rather than a disabled bias.


def test_method_none_builds_no_bias() -> None:
    assert (
        build_bias(["rg"], engine="torch", method="none", kbt=2.5, device="cpu")
        is None
    )


@pytest.mark.parametrize("engine", ["torch", "plumed"])
def test_method_none_is_engine_independent(engine: str) -> None:
    """``none`` short-circuits before engine dispatch, so PLUMED is never loaded."""
    assert build_bias(["rg"], engine=engine, method="none", kbt=2.5) is None


def test_method_none_accepts_no_cvs() -> None:
    """The other methods raise on an empty CV list; ``none`` has nothing to act on."""
    assert build_bias([], engine="torch", method="none", kbt=2.5) is None


def test_method_none_keeps_the_cvs_for_the_dumps() -> None:
    """CVs stay meaningful under ``none``: the arm still dumps and reweights on them.

    So a non-empty ``cvs`` list must not be treated as a configuration error --
    it is how the study learns which CVs to evaluate.
    """
    cfg = BiasConfig.from_dict({"method": "none", "cvs": ["rg", "rmsd"]})
    assert cfg.method == "none"
    assert cfg.cvs == ("rg", "rmsd")
    assert build_bias_from_config(cfg, device="cpu") is None


def test_method_none_rejects_walls() -> None:
    """A wall is a bias. Keeping one would silently un-IID the reference arm."""
    with pytest.raises(ValueError, match="method=none"):
        build_bias(
            ["rg"],
            engine="torch",
            method="none",
            kbt=2.5,
            walls=[WallSpec(cv="rg", at=2.0, kappa=500.0, kind="upper")],
        )


def test_method_none_through_the_campaign_loader() -> None:
    assert (
        load_bias_from_campaign_yaml(
            {"bias": {"engine": "torch", "method": "none", "cvs": ["rg"]}},
            device="cpu",
        )
        is None
    )


def test_method_none_survives_a_cli_override() -> None:
    """``--bias-method none`` on a biased YAML must reach the factory intact."""
    resolved = resolve_bias_config_from_campaign(
        {
            "bias": {
                "engine": "torch",
                "method": "opes_metad",
                "cvs": ["rg"],
                "params": {"sigma": "ADAPTIVE"},
            },
        },
        {"method": "none"},
    )
    assert resolved.method == "none"
    assert build_bias_from_config(resolved, device="cpu") is None
