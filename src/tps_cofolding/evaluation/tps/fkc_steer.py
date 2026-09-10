"""Resolve a coordinate-steerable OPES kernel across TPS-OPES wrappers.

Steer drift uses only a CV-evaluable kernel (``∇_x V_kernel``). Acceptance
still uses the outer bias (composite kernel × multithermal, scaled explore,
etc.). Pure ``TorchOPESExpandedScorePT`` has no coordinate gradient: FKC
there is path-level Girsanov only.
"""

from __future__ import annotations

from typing import Any

import torch

from tps_cofolding.physics.bias import CVValue, EnhancedSamplingBias
from tps_cofolding.physics.bias.introspection import (
    as_composite_oneopes_bias,
    as_expanded_score_pt_bias,
    as_torch_opes_bias,
)

__all__ = [
    "frozen_steer_tail",
    "require_evaluate_with_grad",
    "resolve_steer_bias",
    "steer_target_ndim",
    "sync_steer_kernel_bank",
]


def resolve_steer_bias(
    bias: EnhancedSamplingBias | None,
) -> tuple[Any | None, int | None, EnhancedSamplingBias | None]:
    """Return ``(steer_bias, steer_ndim, full_bias_for_acceptance)``.

    * Plain ``TorchOPESBias`` → itself.
    * ``ScaledExploreBias`` → inner CV kernel (acceptance stays scaled).
    * ``CompositeOpesBias`` → ``.kernel`` (multithermal has no ``∇_x``).
    * ``TorchOPESExpandedScorePT`` → ``(None, None, bias)``.
    """
    if bias is None:
        return None, None, None
    expanded = as_expanded_score_pt_bias(bias)
    composite = as_composite_oneopes_bias(bias)
    if expanded is not None and composite is None:
        return None, None, bias
    if composite is not None:
        kernel = composite.kernel
        return kernel, int(kernel.ndim), bias
    from tps_cofolding.evaluation.tps.replica_exchange import ScaledExploreBias

    inner = bias.inner if isinstance(bias, ScaledExploreBias) else bias
    torch_opes = as_torch_opes_bias(inner)
    if torch_opes is not None:
        return torch_opes, int(torch_opes.ndim), bias
    if hasattr(inner, "evaluate_with_grad"):
        raw_ndim = getattr(inner, "ndim", None)
        ndim = int(raw_ndim) if raw_ndim is not None else None
        return inner, ndim, bias
    return None, None, bias


def require_evaluate_with_grad(bias: Any) -> None:
    """Raise if ``bias`` cannot supply ``∇_x V`` for FKC steer."""
    if bias is None or not hasattr(bias, "evaluate_with_grad"):
        raise ValueError(
            "opes_steer_lambda > 0 requires a torch OPES bias with evaluate_with_grad",
        )


def sync_steer_kernel_bank(bias: Any) -> None:
    """Refresh the live kernel bank so the next ``∇_x V`` sees new deposits.

    OPES deposits (and merges) every MC tick when ``pace=1``. Steer must not
    keep a stale ``_has_kernels`` flag or neighbor list from an earlier
    round. Safe to call on wrappers; no-op when there is no CV kernel.
    """
    steer, _ndim, _full = resolve_steer_bias(bias)
    if steer is None:
        return
    sync = getattr(steer, "_sync_has_kernels", None)
    if callable(sync):
        sync()
    if bool(getattr(steer, "nlist", False)):
        steer._nlist_update = True


def steer_target_ndim(bias: EnhancedSamplingBias | None) -> int | None:
    """KDE dimension of the resolved steer kernel, or ``None`` if unsteerable."""
    _steer, ndim, _full = resolve_steer_bias(bias)
    return ndim


def frozen_steer_tail(
    cv_committed: CVValue | None,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Committed last CV component (e.g. ``pocket_plddt``), or zero."""
    if cv_committed is None:
        return torch.zeros((), device=device, dtype=dtype)
    tail = torch.as_tensor(cv_committed, device=device, dtype=dtype).reshape(-1)
    if tail.numel() == 0:
        return torch.zeros((), device=device, dtype=dtype)
    return tail[-1]
