"""Shared ASBS rollout step-count resolution for collection and eval."""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_N_SDE_STEPS = 64


def _coerce_n_sde_steps(value: Any) -> int | None:
    """Return an integer step count, or ``None`` when the value is absent/blank."""
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        return int(text)
    return int(value)


def resolve_n_sde_steps(
    rollout_cfg: dict[str, Any] | None,
    sde_cfg: dict[str, Any] | None,
) -> int:
    """Return integration steps used for collection rollouts and in-training eval.

    ``rollout.n_sde_steps`` takes precedence over ``adjoint_sde.n_sde_steps`` so
    collection matches the EDM bridge eval ladder.  Default: ``64``.
    """
    rc = dict(rollout_cfg or {})
    sc = dict(sde_cfg or {})
    rollout_steps = _coerce_n_sde_steps(rc.get("n_sde_steps"))
    sde_steps = _coerce_n_sde_steps(sc.get("n_sde_steps"))
    if rollout_steps is not None and sde_steps is not None:
        if rollout_steps != sde_steps:
            logger.warning(
                "adjoint_sde.n_sde_steps=%s differs from rollout.n_sde_steps=%s; "
                "using rollout value for collection and eval",
                sde_steps,
                rollout_steps,
            )
    steps = rollout_steps if rollout_steps is not None else sde_steps
    if steps is None:
        steps = DEFAULT_N_SDE_STEPS
    return steps
