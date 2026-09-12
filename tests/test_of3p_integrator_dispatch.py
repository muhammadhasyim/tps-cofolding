"""OF3p must not silently override the campaign's requested integrator.

``build_live_of3p_score_tempering_kernel`` hardcodes ``use_reverse_sde: True``
and reports ``integrator: reverse_sde_euler`` no matter what the YAML asked
for. The forced value is the one the campaign wants, but silently discarding
the request is how a whole campaign runs on the wrong base measure without
anyone noticing -- so an unsupported request now fails loudly, and it fails
*before* the trunk is built rather than after minutes of model loading.
"""

from __future__ import annotations

import pytest

from tps_cofolding.evaluation.tps.studies._kernel_build import (
    OF3P_SUPPORTED_INTEGRATORS,
    resolve_of3p_integrator,
)


def _cfg(integrator: str | None, *, key: str = "rollout") -> dict:
    if integrator is None:
        return {}
    return {key: {"integrator": integrator}}


def test_absent_integrator_defaults_to_reverse_sde_euler() -> None:
    assert resolve_of3p_integrator({}) == "reverse_sde_euler"


@pytest.mark.parametrize("name", ["euler", "reverse_sde", "reverse_sde_euler"])
@pytest.mark.parametrize("key", ["rollout", "system", "study"])
def test_supported_aliases_resolve(name: str, key: str) -> None:
    """All three config locations and all Euler aliases must be accepted."""
    assert resolve_of3p_integrator(_cfg(name, key=key)) == "reverse_sde_euler"


@pytest.mark.parametrize("name", ["stochastic_heun", "heun_sde", "heun", "heun_churn"])
def test_heun_requests_are_rejected_not_ignored(name: str) -> None:
    """The exact case the plan calls out: a YAML asking for Heun on OF3p."""
    with pytest.raises(ValueError) as excinfo:
        resolve_of3p_integrator(_cfg(name))
    message = str(excinfo.value)
    assert name in message
    # The error has to name the supported set, or it is not actionable.
    for supported in OF3P_SUPPORTED_INTEGRATORS:
        assert supported in message


def test_a_typo_is_rejected() -> None:
    with pytest.raises(ValueError, match="eluer"):
        resolve_of3p_integrator(_cfg("eluer"))


def test_rollout_takes_precedence_over_system() -> None:
    """Mirrors the Boltz builder's precedence, so the two cannot disagree."""
    cfg = {
        "rollout": {"integrator": "euler"},
        "system": {"integrator": "stochastic_heun"},
    }
    assert resolve_of3p_integrator(cfg) == "reverse_sde_euler"

    cfg_bad = {
        "rollout": {"integrator": "stochastic_heun"},
        "system": {"integrator": "euler"},
    }
    with pytest.raises(ValueError, match="stochastic_heun"):
        resolve_of3p_integrator(cfg_bad)


def test_validation_precedes_any_model_loading() -> None:
    """A bad integrator must raise without touching the query JSON or weights.

    The campaign cfg here has no ``query_json`` and no checkpoint, so if
    validation ran after the session build this would surface as a
    FileNotFoundError instead.
    """
    from tps_cofolding.evaluation.tps.studies._kernel_build import (
        build_live_of3p_score_tempering_kernel,
    )

    with pytest.raises(ValueError, match="stochastic_heun"):
        build_live_of3p_score_tempering_kernel(
            {"rollout": {"integrator": "stochastic_heun"}, "study": {}},
            yaml_path=__import__("pathlib").Path("/nonexistent/cell.yaml"),
            device="cpu",
        )
