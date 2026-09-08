"""Shared bias-type introspection for TPS and reweighting."""

from __future__ import annotations

from typing import Any

from tps_cofolding.physics.bias import EnhancedSamplingBias

__all__ = [
    "as_composite_kernel_expanded_bias",
    "as_expanded_score_pt_bias",
    "as_plumed_opes_bias",
    "as_torch_opes_bias",
    "resolve_bias_method_engine",
    "unwrap_main_bias",
]

_OPES_MODULE_METHODS = frozenset({"opes_metad", "opes_explore", "opes_multithermal"})


def unwrap_main_bias(bias: EnhancedSamplingBias) -> EnhancedSamplingBias:
    """Return the primary bias when ``bias`` is a :class:`CompositeBias` wrapper."""
    from tps_cofolding.physics.bias.walls import CompositeBias

    if isinstance(bias, CompositeBias):
        return bias.main
    return bias


def as_composite_kernel_expanded_bias(bias: EnhancedSamplingBias | None):
    """Return :class:`CompositeKernelExpandedScorePT` when present."""
    if bias is None:
        return None
    from tps_cofolding.evaluation.tps.replica_exchange import ScaledExploreBias
    from tps_cofolding.physics.bias.composite_kernel_expanded import (
        CompositeKernelExpandedScorePT,
    )

    inner = bias.inner if isinstance(bias, ScaledExploreBias) else bias
    if isinstance(inner, CompositeKernelExpandedScorePT):
        return inner
    return None


def as_torch_opes_bias(bias: EnhancedSamplingBias | None):
    """Return inner :class:`TorchOPESBias` when present."""
    if bias is None:
        return None
    from tps_cofolding.physics.bias.composite_kernel_expanded import (
        CompositeKernelExpandedScorePT,
    )
    from tps_cofolding.physics.bias.opes_gpu import TorchOPESBias
    from tps_cofolding.physics.bias.walls import CompositeBias

    composite = as_composite_kernel_expanded_bias(bias)
    if composite is not None:
        return composite.kernel
    if isinstance(bias, TorchOPESBias):
        return bias
    if isinstance(bias, CompositeBias) and isinstance(bias.main, TorchOPESBias):
        return bias.main
    return None


def as_expanded_score_pt_bias(bias: EnhancedSamplingBias | None):
    """Return inner :class:`TorchOPESExpandedScorePT` when present.

    Unwraps :class:`~tps_cofolding.evaluation.tps.replica_exchange.ScaledExploreBias`
    (bias_scale == 1.0 is the only supported value for this method, so the
    wrapper is a pass-through) and :class:`CompositeKernelExpandedScorePT`
    (returns the expanded leaf).
    """
    if bias is None:
        return None
    composite = as_composite_kernel_expanded_bias(bias)
    if composite is not None:
        return composite.expanded
    # Lazy import: replica_exchange.py imports this module at top level, so a
    # top-level import here would cycle (mirrors the same pattern in loop.py's
    # tps_step for the same reason).
    from tps_cofolding.evaluation.tps.replica_exchange import ScaledExploreBias
    from tps_cofolding.physics.bias.opes_expanded_score_pt import TorchOPESExpandedScorePT

    inner = bias.inner if isinstance(bias, ScaledExploreBias) else bias
    if isinstance(inner, TorchOPESExpandedScorePT):
        return inner
    return None


def as_plumed_opes_bias(bias: EnhancedSamplingBias | None):
    """Return inner :class:`PlumedBias` for OPES PLUMED methods only."""
    if bias is None:
        return None
    from tps_cofolding.physics.bias.plumed_bias import PlumedBias
    from tps_cofolding.physics.bias.walls import CompositeBias

    if isinstance(bias, PlumedBias) and bias.method in _OPES_MODULE_METHODS:
        return bias
    if isinstance(bias, CompositeBias) and isinstance(bias.main, PlumedBias):
        if bias.main.method in _OPES_MODULE_METHODS:
            return bias.main
    return None


def resolve_bias_method_engine(
    bias: EnhancedSamplingBias | None,
) -> tuple[str | None, str | None, dict[str, Any]]:
    """Return ``(method, engine, params)`` for a bias object."""
    if bias is None:
        return None, None, {}
    from tps_cofolding.physics.bias.plumed_bias import PlumedBias
    from tps_cofolding.physics.bias.opes_gpu import TorchOPESBias
    from tps_cofolding.physics.bias.umbrella import HarmonicUmbrellaBias

    inner = unwrap_main_bias(bias)
    if isinstance(inner, PlumedBias):
        return inner.method, "plumed", dict(inner.params)
    if isinstance(inner, TorchOPESBias):
        method = "opes_explore" if inner.explore else "opes_metad"
        return method, "torch", {
            "biasfactor": inner.biasfactor,
            "barrier": inner.barrier,
            "deposition_mode": inner.deposition_mode,
        }
    if isinstance(inner, HarmonicUmbrellaBias):
        return "restraint", "torch", {"center": inner.center, "kappa": inner.kappa}
    method = getattr(inner, "method", None)
    engine = getattr(inner, "engine", None)
    return (str(method) if method is not None else None, str(engine) if engine else None, {})
