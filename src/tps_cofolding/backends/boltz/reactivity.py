"""Lightweight reactivity predicates for GPU-native TPS.

This module contains only pure-Python / float logic with no torch, gpu_core, or
Boltz-model dependencies.  Keeping it separate lets :mod:`states` import
reactivity checks without pulling in the heavy Boltz dependency tree that
:mod:`tps_driver` requires.
"""

from __future__ import annotations

__all__ = ["check_reactive_sigma"]


def check_reactive_sigma(
    sigmas: list[float],
    sigma_a_lo: float,
    sigma_a_hi: float,
    sigma_b_lo: float,
    sigma_b_hi: float,
) -> bool:
    """Return True when first frame is in A and last frame is in B.

    State A = ``[sigma_a_lo, sigma_a_hi]``, state B = ``[sigma_b_lo, sigma_b_hi]``.

    Parameters
    ----------
    sigmas:
        Sigma values along a trajectory; ``sigmas[0]`` is the start frame,
        ``sigmas[-1]`` is the end frame.
    sigma_a_lo, sigma_a_hi:
        Inclusive bounds for state A (high-noise end).
    sigma_b_lo, sigma_b_hi:
        Inclusive bounds for state B (denoised / target end).

    Returns
    -------
    bool
    """
    if not sigmas:
        return False
    s0 = float(sigmas[0])
    sL = float(sigmas[-1])
    in_a = sigma_a_lo <= s0 <= sigma_a_hi
    in_b = sigma_b_lo <= sL <= sigma_b_hi
    return in_a and in_b
