"""Integrator names and the one place the campaign's choice is resolved.

``af3`` is Algorithm 18 of AlphaFold 3, the native Boltz-2 sampler, and the
default for every backend. ``stochastic_heun`` and its friends are the
reverse-SDE kernels of the Boltz core; ``reverse_sde_euler`` the legacy Euler
kernel; ``heun_churn`` is the label old checkpoints of independent generation and OPES runs carry (they
ran Algorithm 18 through the churn branch, with the pre-noise score direction).
"""

from __future__ import annotations

from typing import Any

INTEGRATOR_AF3 = "af3"
AF3_INTEGRATOR_ALIASES = frozenset({"af3", "algorithm18", "alg18", "native"})
INTEGRATOR_HEUN_CHURN = "heun_churn"
HEUN_CHURN_ALIASES = frozenset({"heun", "heun_churn"})
INTEGRATOR_STOCHASTIC_HEUN = "stochastic_heun"
STOCHASTIC_HEUN_ALIASES = frozenset({"stochastic_heun", "heun_sde"})
INTEGRATOR_EULER_SDE = "euler_sde"
INTEGRATOR_REVERSE_SDE_EULER = "reverse_sde_euler"
REVERSE_SDE_EULER_ALIASES = frozenset({"reverse_sde_euler", "reverse_sde", "euler"})

DEFAULT_INTEGRATOR = INTEGRATOR_AF3


def canonical_integrator(name: str | None, *, default: str = DEFAULT_INTEGRATOR) -> str:
    """Canonical name for an integrator spelling; ``None`` is the default."""
    if name is None:
        return default
    key = str(name).strip().lower()
    if key in AF3_INTEGRATOR_ALIASES:
        return INTEGRATOR_AF3
    if key in HEUN_CHURN_ALIASES:
        return INTEGRATOR_HEUN_CHURN
    if key in STOCHASTIC_HEUN_ALIASES:
        return INTEGRATOR_STOCHASTIC_HEUN
    if key == INTEGRATOR_EULER_SDE:
        return INTEGRATOR_EULER_SDE
    if key in REVERSE_SDE_EULER_ALIASES:
        return INTEGRATOR_REVERSE_SDE_EULER
    raise ValueError(f"unknown integrator {name!r}")


def requested_integrator(campaign_cfg: dict[str, Any] | None) -> str | None:
    """The raw integrator the campaign asks for: rollout, then system, then study."""
    cfg = campaign_cfg or {}
    for block in ("rollout", "system", "study"):
        value = (cfg.get(block) or {}).get("integrator")
        if value is not None:
            return str(value)
    return None


def resolve_campaign_integrator(campaign_cfg: dict[str, Any] | None, *, default: str = DEFAULT_INTEGRATOR) -> str:
    """Canonical integrator of a campaign, ``default`` when it names none."""
    return canonical_integrator(requested_integrator(campaign_cfg), default=default)


__all__ = [
    "AF3_INTEGRATOR_ALIASES",
    "DEFAULT_INTEGRATOR",
    "INTEGRATOR_AF3",
    "INTEGRATOR_HEUN_CHURN",
    "INTEGRATOR_REVERSE_SDE_EULER",
    "INTEGRATOR_STOCHASTIC_HEUN",
    "canonical_integrator",
    "requested_integrator",
    "resolve_campaign_integrator",
]
