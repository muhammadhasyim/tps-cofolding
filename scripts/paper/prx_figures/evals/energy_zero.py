"""Zero of the energy profiles drawn along the strings.

Every energy plotted along a string (AMARO, ff14SB/GAFF ligand--protein Lennard-Jones, restrained ligand energy, ligand
strain) is a difference: its zero is the deepest well of the string, identified from the model's own ``-ln p`` along that
string, not from the energy curve. The reference is the median of the plotted central energy over the points of that well
(the run of consecutive string points around the minimum of ``-ln p`` that lies within ``window`` of it), and the same
constant is subtracted from the central curve and from its interquartile band, so the band keeps its width. Energies are
also converted from kJ/mol (as stored on disk) to kcal/mol.
"""
from __future__ import annotations

import numpy as np

KJ_PER_KCAL = 4.184


def deepest_well(minus_ln_p, window: float = 0.5) -> np.ndarray:
    """Indices of the run of consecutive finite string points around the minimum of -ln p with -ln p <= min + window."""
    f = np.asarray(minus_ln_p, dtype=float)
    ok = np.isfinite(f)
    if not ok.any():
        return np.array([], dtype=int)
    i0 = int(np.nanargmin(np.where(ok, f, np.inf)))
    cut = f[i0] + window
    lo = i0
    while lo > 0 and ok[lo - 1] and f[lo - 1] <= cut:
        lo -= 1
    hi = i0
    while hi < len(f) - 1 and ok[hi + 1] and f[hi + 1] <= cut:
        hi += 1
    return np.arange(lo, hi + 1)


def zeroed_kcal(minus_ln_p, center, *others, window: float = 0.5, from_kj: bool = True):
    """Return ``(center, *others, reference)`` in kcal/mol with the deepest well of the string at zero.

    ``minus_ln_p`` and the energy arrays must share the string grid. ``center`` is the curve whose median over the well
    defines the zero (the plotted median); ``others`` (e.g. the interquartile bounds) are shifted by the same constant.
    ``reference`` is that constant in kcal/mol, for reporting.
    """
    scale = 1.0 / KJ_PER_KCAL if from_kj else 1.0
    c = np.asarray(center, dtype=float) * scale
    idx = deepest_well(minus_ln_p, window)
    vals = c[idx][np.isfinite(c[idx])] if len(idx) else np.array([])
    ref = float(np.median(vals)) if len(vals) else 0.0
    return (c - ref, *[np.asarray(o, dtype=float) * scale - ref for o in others], ref)
