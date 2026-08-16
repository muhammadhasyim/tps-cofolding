"""Integrator resolution for OneOPES studies.

``build_boltz_score_tempering_kernel`` reads ``rollout.integrator`` straight
off the campaign dict, so the YAML already decides which kernel is built.
``run_oneopes_study`` used to derive a separate value that ignored the YAML
whenever the CLI passed something explicit, and additionally forced
``euler`` under score tempering. Both launchers default ``INTEGRATOR=euler``,
so a Heun campaign recorded ``kernel_integrator`` that disagreed with the
kernel actually in use.

Heun score tempering is supported: ``_kernel_build`` sets
``_always_record_score_tempering_stats`` on the Boltz core precisely so the
Heun path records the ``(L, Q)`` stats the path weight needs.
"""

from __future__ import annotations

import pytest

from tps_cofolding.evaluation.tps.studies.oneopes import (
    DEFAULT_INTEGRATOR,
    resolve_integrator,
)


def test_yaml_wins_over_cli_default() -> None:
    assert (
        resolve_integrator(
            cli_integrator=DEFAULT_INTEGRATOR,
            rollout_integrator="euler",
            score_tempering=False,
        )
        == "euler"
    )


def test_yaml_wins_over_explicit_cli() -> None:
    """The kernel builder honours the YAML, so the manifest must agree."""
    assert (
        resolve_integrator(
            cli_integrator="euler",
            rollout_integrator="heun",
            score_tempering=True,
        )
        == "heun"
    )


def test_cli_used_when_yaml_is_silent() -> None:
    assert (
        resolve_integrator(
            cli_integrator="euler",
            rollout_integrator=None,
            score_tempering=True,
        )
        == "euler"
    )


def test_score_tempering_does_not_force_euler() -> None:
    """Forcing euler here silently inflated the tempering Girsanov cost 40-90x."""
    assert (
        resolve_integrator(
            cli_integrator=DEFAULT_INTEGRATOR,
            rollout_integrator="heun",
            score_tempering=True,
        )
        == "heun"
    )


@pytest.mark.parametrize("name", ["stochastic_heun", "heun_sde", "STOCHASTIC_HEUN"])
def test_accepts_reverse_sde_heun_aliases(name: str) -> None:
    assert (
        resolve_integrator(
            cli_integrator=DEFAULT_INTEGRATOR,
            rollout_integrator=name,
            score_tempering=True,
        )
        == name.strip().lower()
    )


@pytest.mark.parametrize("name", ["HEUN", "Heun_Churn", " euler ", "reverse_sde_euler"])
def test_normalises_case_and_whitespace(name: str) -> None:
    got = resolve_integrator(
        cli_integrator=DEFAULT_INTEGRATOR,
        rollout_integrator=name,
        score_tempering=True,
    )
    assert got == name.strip().lower()


def test_rejects_unknown_integrator() -> None:
    with pytest.raises(ValueError, match="unknown integrator"):
        resolve_integrator(
            cli_integrator=DEFAULT_INTEGRATOR,
            rollout_integrator="midpoint",
            score_tempering=False,
        )
