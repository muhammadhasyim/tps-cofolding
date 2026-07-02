"""State predicates for GPU-native diffusion TPS (no OpenPathSampling).

Replaces the OPS ``CVDefinedVolume`` / ``FunctionCV`` / ``Volume`` pattern
with plain tensor predicate functions.
"""

from __future__ import annotations

from typing import Callable

import torch

from tps_cofolding.backends.boltz.reactivity import check_reactive_sigma

__all__ = [
    "check_reactive",
    "check_reactive_sigma",
    "make_sigma_in_range",
    "make_cv_in_range",
]


def check_reactive(
    sigmas: torch.Tensor,
    sigma_a_range: tuple[float, float],
    sigma_b_range: tuple[float, float],
) -> torch.Tensor:
    """Check whether a trajectory is reactive (connects state A to state B).

    Parameters
    ----------
    sigmas : torch.Tensor
        1-D tensor of sigma values along the trajectory (length ``L+1``).
        ``sigmas[0]`` is the start frame; ``sigmas[-1]`` is the end frame.
    sigma_a_range : tuple[float, float]
        ``(lo, hi)`` range defining state A (e.g. high-noise: ``(4.0, 1e6)``).
    sigma_b_range : tuple[float, float]
        ``(lo, hi)`` range defining state B (e.g. denoised: ``(0.0, 0.5)``).

    Returns
    -------
    torch.Tensor
        Boolean scalar tensor — ``True`` when ``sigmas[0] in A`` and
        ``sigmas[-1] in B`` (or vice versa if both orderings are checked
        upstream).
    """
    if sigmas.numel() == 0:
        return torch.tensor(False, device=sigmas.device, dtype=torch.bool)
    s0 = sigmas[0]
    sL = sigmas[-1]
    a_lo, a_hi = sigma_a_range
    b_lo, b_hi = sigma_b_range
    in_a_first = (s0 >= a_lo) & (s0 <= a_hi)
    in_b_last = (sL >= b_lo) & (sL <= b_hi)
    return in_a_first & in_b_last


def make_sigma_in_range(
    lo: float,
    hi: float,
) -> Callable[[float], bool]:
    """Return a callable that checks whether a scalar sigma is in ``[lo, hi]``."""
    def _check(sigma: float) -> bool:
        return lo <= float(sigma) <= hi
    return _check


def make_cv_in_range(
    cv_fn: Callable[[torch.Tensor], torch.Tensor],
    lo: float,
    hi: float,
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Return a predicate ``coords -> bool tensor`` for CV-defined state volumes.

    Equivalent to OPS ``CVDefinedVolume(FunctionCV(...), lo, hi)``.
    """
    def _predicate(coords: torch.Tensor) -> torch.Tensor:
        cv_val = cv_fn(coords)
        return (cv_val >= lo) & (cv_val <= hi)
    return _predicate
