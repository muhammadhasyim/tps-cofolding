"""A string continued from a state to a marked point that is not a minimum.

A conformation known from elsewhere (another simulation, an experiment) may lie on the flank of a well of the
model's landscape: the model generates it, but the plane shows no minimum there, so no string of the landscape
ends at it. To show where such a point lies, the string that reaches the neighbouring state is continued to the
mark on the reading that string was relaxed on, with the same relaxation and both ends held
(:func:`~tps_cofolding.analysis.strings.relax_string`). Because the mark is no minimum, the relaxed curve is the
line of steepest descent from the mark, which ends in the state; :func:`extend_string` checks that it is: the
landscape rises along the whole curve, the descent from the mark ends at the state, and the curve stays on the
line of descent.

:func:`central_structure` chooses the structure that stands for such a mark among the structures of its region,
and :func:`mark_levels` reads the landscape at the mark on several readings.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from tps_cofolding.analysis.pooling import PooledSurface
from tps_cofolding.analysis.settings import ExtensionSettings, StringSettings
from tps_cofolding.analysis.states import SplineField
from tps_cofolding.analysis.strings import relax_string
from tps_cofolding.analysis.structure_features import kabsch_rmsd

__all__ = ["StringExtension", "central_structure", "extend_string", "extension_edge", "mark_levels", "reading_field"]


def central_structure(structures: Sequence[np.ndarray]) -> tuple[int, np.ndarray]:
    """The structure with the least median RMSD to the others, and the matrix of RMSDs.

    ``structures`` are point sets of equal size (the C-alpha atoms of every structure of a region); each pair is
    superposed before its RMSD is taken.
    """
    R = np.array([[kabsch_rmsd(a, b) for b in structures] for a in structures])
    return int(np.argmin(np.median(R, axis=1))), R


def reading_field(arrays: Mapping[str, np.ndarray]) -> SplineField:
    """The spline of one reading from the arrays of its surface file (``F`` and ``sup``)."""
    sup = np.asarray(arrays["sup"]).astype(bool)
    return SplineField(np.where(sup, arrays["F"], np.nan), sup)


def mark_levels(
    fields: Mapping[str, SplineField],
    surface: PooledSurface,
    mark_xy: Sequence[float],
    anchor_xy: Sequence[float],
    anchor_level: float,
) -> tuple[dict[str, float], dict[str, float]]:
    """The landscape at a mark on several readings.

    Returns two values per reading: the spline of the reading at the mark, on that reading's own zero; and the
    same anchored at a state, which removes the offset of a biased reading: the reading's lowest bin within two
    bins of the state (``anchor_xy``) is set to ``anchor_level``.
    """
    u = surface.bin_coordinates(mark_xy)
    i, j = int(np.digitize(anchor_xy[0], surface.xe) - 1), int(np.digitize(anchor_xy[1], surface.ye) - 1)
    i0, j0 = max(0, i - 2), max(0, j - 2)
    own, anchored = {}, {}
    for name, fld in fields.items():
        own[name] = fld.f(u)
        i1, j1 = min(fld.F.shape[0], i + 3), min(fld.F.shape[1], j + 3)
        anchored[name] = float(own[name] - np.nanmin(fld.F[i0:i1, j0:j1]) + anchor_level)
    return own, anchored


@dataclass
class StringExtension:
    """The continued string.

    Attributes
    ----------
    images :
        Its images in bin coordinates, from the state to the mark.
    F :
        The landscape on them (the spline of the reading).
    iterations, converged :
        Of the relaxation.
    arc :
        Arc length at every image, in bins.
    rises :
        Whether the landscape rises along the whole string.
    descent_end :
        Distance in bins between the end of the steepest descent from the mark and the state.
    off_descent :
        Largest distance in bins of an image from the line of descent.
    is_descent_line :
        Whether the string converged, rises throughout, stays on the line of descent, and the descent ends at
        the state.
    """

    images: np.ndarray
    F: np.ndarray
    iterations: int
    converged: bool
    arc: np.ndarray
    rises: bool
    descent_end: float
    off_descent: float
    is_descent_line: bool = False


def extend_string(
    field: SplineField,
    state_u: Sequence[float],
    mark_u: Sequence[float],
    strings: StringSettings = StringSettings(),
    settings: ExtensionSettings = ExtensionSettings(),
) -> StringExtension:
    """Continue a string from a state to a mark on the spline ``field`` (bin coordinates), and check it.

    The string starts as the straight line between the two points. ``is_descent_line`` of the result says
    whether the three checks of the module docstring hold.
    """
    u2, uM = np.asarray(state_u, dtype=float), np.asarray(mark_u, dtype=float)
    phi, fv, it, conv = relax_string(field, [0.5 * (u2 + uM)], (u2, uM), strings)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(phi, axis=0).T))])
    p, trace = uM.copy(), [uM.copy()]
    for _ in range(settings.descent_max_steps):
        g = field.grad(p)
        n = float(np.hypot(*g))
        if n < settings.descent_gradient:
            break
        p = p - settings.descent_step * g / max(n, 1.0)
        trace.append(p.copy())
    track = np.array(trace)
    off = max(float(np.min(np.hypot(*(track - q).T))) for q in phi)
    end = float(np.hypot(*(track[-1] - u2)))
    rises = bool((np.diff(fv) > -settings.rise_tolerance).all())
    return StringExtension(images=phi, F=fv, iterations=int(it), converged=bool(conv), arc=arc, rises=rises,
                           descent_end=end, off_descent=off,
                           is_descent_line=bool(conv and rises and off < settings.within_bins and end < settings.within_bins))


def extension_edge(
    extension: StringExtension,
    surface: PooledSurface,
    *,
    start: Any,
    mark: Any,
    reading: str,
    levels: Mapping[str, float],
    start_levels: Mapping[str, float],
    note: str,
) -> dict[str, Any]:
    """The continued string as an edge of a landscape document, flagged ``extension``.

    ``levels`` are the values at the mark per reading and ``start_levels`` those at the state. The edge carries
    no transition state: it is not a string between two states.
    """
    return {
        "from": start, "to": mark, "valid": True, "reading": reading, "readings": sorted(levels), "extension": True,
        "string_xy": [surface.centre(q) for q in extension.images], "F": extension.F.tolist(),
        "s": (extension.arc / extension.arc[-1]).tolist(), "string_converged": bool(extension.converged),
        "string_iterations": int(extension.iterations), "length_bins": float(extension.arc[-1]),
        "transition_states": [], "rejected_maxima": [], "intermediates": [], "plateaus": [],
        "F_ends_by_method": {"from": start_levels, "to": dict(levels)}, "note": note,
    }
