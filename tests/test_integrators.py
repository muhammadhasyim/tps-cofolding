"""Integrator names: one canonical spelling, one precedence, af3 by default."""

from __future__ import annotations

import pytest

from tps_cofolding.evaluation.tps.integrators import (
    INTEGRATOR_AF3,
    INTEGRATOR_HEUN_CHURN,
    INTEGRATOR_REVERSE_SDE_EULER,
    INTEGRATOR_STOCHASTIC_HEUN,
    canonical_integrator,
    resolve_campaign_integrator,
)


def test_default_is_algorithm_18() -> None:
    assert resolve_campaign_integrator({}) == INTEGRATOR_AF3
    assert resolve_campaign_integrator(None) == INTEGRATOR_AF3
    assert canonical_integrator(None) == INTEGRATOR_AF3


@pytest.mark.parametrize("name", ["af3", "AF3", "algorithm18", "alg18", "native"])
def test_af3_aliases(name: str) -> None:
    assert canonical_integrator(name) == INTEGRATOR_AF3


@pytest.mark.parametrize("name,canonical", [
    ("heun", INTEGRATOR_HEUN_CHURN), ("heun_churn", INTEGRATOR_HEUN_CHURN),
    ("stochastic_heun", INTEGRATOR_STOCHASTIC_HEUN), ("heun_sde", INTEGRATOR_STOCHASTIC_HEUN),
    ("euler", INTEGRATOR_REVERSE_SDE_EULER), ("reverse_sde", INTEGRATOR_REVERSE_SDE_EULER),
    ("reverse_sde_euler", INTEGRATOR_REVERSE_SDE_EULER), ("euler_sde", "euler_sde"),
])
def test_legacy_names_keep_their_canonical_form(name: str, canonical: str) -> None:
    assert canonical_integrator(name) == canonical


def test_precedence_is_rollout_then_system_then_study() -> None:
    cfg = {"study": {"integrator": "stochastic_heun"}, "system": {"integrator": "heun"}, "rollout": {"integrator": "af3"}}
    assert resolve_campaign_integrator(cfg) == INTEGRATOR_AF3
    del cfg["rollout"]
    assert resolve_campaign_integrator(cfg) == INTEGRATOR_HEUN_CHURN
    del cfg["system"]
    assert resolve_campaign_integrator(cfg) == INTEGRATOR_STOCHASTIC_HEUN


def test_unknown_names_are_refused() -> None:
    with pytest.raises(ValueError, match="unknown integrator"):
        canonical_integrator("leapfrog")
