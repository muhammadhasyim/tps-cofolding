"""The one landscape that a figure draws for a target sampled by several methods.

The states and transition states of a target come from the readings of the analysis, never from a drawn surface.
A figure still needs one surface to draw them on. It is every method's own surface, each zero at the main minimum
they share, mixed as densities with weights equal to the effective samples each method holds in a bin; where
independent draws reach, their surface takes over smoothly, because there its heights are exact while those of a
reweighted surface can be off by tens. Heights quoted from a figure's landscape are values of this surface.
"""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from scipy.ndimage import gaussian_filter

from tps_cofolding.analysis.pooling import INDEPENDENT
from tps_cofolding.analysis.settings import DrawnSurfaceSettings

__all__ = ["drawn_surface"]


def drawn_surface(
    readings: Mapping[str, Mapping[str, np.ndarray]],
    settings: DrawnSurfaceSettings = DrawnSurfaceSettings(),
) -> np.ndarray:
    """The drawn landscape from the methods' own surfaces, zero at its minimum, ``nan`` where no method has support.

    ``readings`` maps each method to the arrays of its surface on one grid: ``F``, the support ``sup`` and the
    effective samples ``ess``. The independent draws get the weight ``n / (n + takeover)`` for ``n`` effective
    draws in a bin, smoothed by the kernel of the analysis.
    """
    num, den, iid = 0.0, 0.0, None
    for method, R in readings.items():
        ok = np.asarray(R["sup"]).astype(bool)
        pm = np.where(ok, np.exp(-np.nan_to_num(R["F"], nan=np.inf)), 0.0)
        e = np.where(ok, R["ess"], 0.0)
        num, den = num + e * pm, den + e
        if method == INDEPENDENT:
            iid = (np.where(ok, R["F"], np.nan), e)
    with np.errstate(divide="ignore", invalid="ignore"):
        F = -np.log(num / den)
    F[~np.isfinite(F)] = np.nan
    if iid is not None:
        Fi, e = iid
        a = gaussian_filter(e / (e + settings.takeover), settings.sigma)
        F = np.where(np.isfinite(Fi) & np.isfinite(F), a * Fi + (1 - a) * F, F)
    return F - np.nanmin(F)
