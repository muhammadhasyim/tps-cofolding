"""Tests for config-driven bias factory."""

from __future__ import annotations

import pytest

from tps_cofolding.enhanced.from_campaign import (
    BiasConfig,
    WallSpec,
    bias_config_from_campaign,
    build_bias,
    build_bias_from_config,
    resolve_bias_config_from_campaign,
)
from tps_cofolding.enhanced.opes.bias import TorchOPESBias
from tps_cofolding.enhanced.restraints import HarmonicUmbrellaBias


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
    assert cfg.engine == "torch"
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


@pytest.mark.parametrize("engine", ["torch"])
def test_method_none_is_engine_independent(engine: str) -> None:
    """``none`` builds no bias object."""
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


# --- one engine: anything but torch is refused before a run starts --------


def test_default_engine_is_torch() -> None:
    assert BiasConfig().engine == "torch"
    assert BiasConfig.from_dict({"cvs": ["rg"]}).engine == "torch"


@pytest.mark.parametrize("method", ["opes_metad", "oneopes_composite", "none"])
def test_plumed_engine_is_refused_when_the_config_is_parsed(method: str) -> None:
    with pytest.raises(ValueError, match="torch engine only"):
        BiasConfig.from_dict({"engine": "plumed", "method": method, "cvs": ["rg"]})
    with pytest.raises(ValueError, match="torch engine only"):
        resolve_bias_config_from_campaign({"bias": {"engine": "PLUMED", "method": method, "cvs": ["rg"]}})
    with pytest.raises(ValueError, match="torch engine only"):
        BiasConfig(engine="plumed", method=method, cvs=("rg",))


def test_plumed_engine_is_refused_by_the_builder() -> None:
    with pytest.raises(ValueError, match="torch engine only"):
        build_bias(["rg"], engine="plumed", method="opes_metad", kbt=2.5, params={"sigma": 0.1})
    with pytest.raises(ValueError, match="torch engine only"):
        build_bias(["rg"], engine="plumed", method="none", kbt=2.5)


def test_an_engine_override_to_plumed_is_refused() -> None:
    campaign = {"bias": {"engine": "torch", "method": "opes_metad", "cvs": ["rg"], "params": {"sigma": 0.1}}}
    with pytest.raises(ValueError, match="torch engine only"):
        resolve_bias_config_from_campaign(campaign, {"engine": "plumed"})


@pytest.mark.parametrize("method", ["metad", "oneopes_composite"])
def test_plumed_only_methods_are_refused(method: str) -> None:
    with pytest.raises(ValueError, match="torch engine only"):
        build_bias(["rg"], engine="torch", method=method, kbt=2.5, params={"sigma": 0.1})
    with pytest.raises(ValueError, match="torch engine only"):
        BiasConfig.from_dict({"engine": "torch", "method": method, "cvs": ["rg"]})
    with pytest.raises(ValueError, match="torch engine only"):
        resolve_bias_config_from_campaign({"bias": {"method": method, "cvs": ["rg"]}})
