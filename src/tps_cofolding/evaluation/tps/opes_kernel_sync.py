"""Locate the live OPES CV kernel inside the TPS-OneOPES bias wrappers.

Several moves need the plain CV-space kernel rather than the acceptance
bias that wraps it: the cSMC telescope evaluates ``V(s(x))`` on it, and the
terminal backward-Euler move differentiates the state FES it defines. The
wrappers are ``ScaledExploreBias`` (CV tempering; acceptance stays scaled),
``CompositeOpesBias`` (``.kernel`` plus a multithermal term that has no
CV-space potential) and the plain ``TorchOPESBias``. A pure
``TorchOPESExpandedScorePT`` has no CV kernel at all.
"""

from __future__ import annotations

from typing import Any

from tps_cofolding.physics.bias import EnhancedSamplingBias
from tps_cofolding.physics.bias.introspection import (
    as_composite_oneopes_bias,
    as_expanded_score_pt_bias,
    as_torch_opes_bias,
)

__all__ = [
    "resolve_opes_cv_kernel",
    "sync_opes_kernel_bank",
]


def resolve_opes_cv_kernel(
    bias: EnhancedSamplingBias | None,
) -> tuple[Any | None, int | None]:
    """Return ``(cv_kernel, kernel_ndim)``; ``(None, None)`` when there is none.

    * Plain ``TorchOPESBias`` -> itself.
    * ``ScaledExploreBias`` -> the unscaled inner CV kernel.
    * ``CompositeOpesBias`` -> ``.kernel``.
    * ``TorchOPESExpandedScorePT`` (path statistics only) -> ``(None, None)``.
    """
    if bias is None:
        return None, None
    expanded = as_expanded_score_pt_bias(bias)
    composite = as_composite_oneopes_bias(bias)
    if expanded is not None and composite is None:
        return None, None
    if composite is not None:
        kernel = composite.kernel
        return kernel, int(kernel.ndim)
    from tps_cofolding.evaluation.tps.replica_exchange import ScaledExploreBias

    inner = bias.inner if isinstance(bias, ScaledExploreBias) else bias
    torch_opes = as_torch_opes_bias(inner)
    if torch_opes is not None:
        return torch_opes, int(torch_opes.ndim)
    return None, None


def sync_opes_kernel_bank(bias: Any) -> None:
    """Refresh the live kernel bank so the next CV-space read sees new deposits.

    OPES deposits (and merges) every MC tick when ``pace=1``. A move that
    reads the kernel between deposits must not keep a stale ``_has_kernels``
    flag or neighbor list from an earlier round. Safe to call on wrappers;
    no-op when there is no CV kernel.
    """
    kernel, _ndim = resolve_opes_cv_kernel(bias)
    if kernel is None:
        return
    sync = getattr(kernel, "_sync_has_kernels", None)
    if callable(sync):
        sync()
    if bool(getattr(kernel, "nlist", False)):
        kernel._nlist_update = True
