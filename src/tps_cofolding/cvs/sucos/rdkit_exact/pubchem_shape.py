# SPDX-License-Identifier: MIT AND BSD-3-Clause
# This file is a port of RDKit's External/pubchem_shape wrapper (BSD-3-Clause, notice below) and of pubchem-align3d
# (https://github.com/ncbi/pubchem-align3d), written by the PubChem team of the National Center for Biotechnology
# Information, a "United States Government Work" in the public domain, whose notice asks that the authors be
# cited in any work or product based on it (see THIRD_PARTY.md and CITATION.cff).
# RDKit: Copyright (c) 2006-2015, Rational Discovery LLC, Greg Landrum, and Julie Penzotti and others. All rights
# reserved. Redistributed under the BSD 3-Clause License; the full notice and licence are in
# LICENSES/RDKit-BSD-3-Clause.txt at the root of the repository. The remainder of this file is MIT (LICENSE).
"""Exact RDKit-free port of ``rdShapeAlign.AlignMol`` (PubChem 3D Gaussian shape/feature overlay).

Paper: Eqs. (25)-(26), Eq. (28) [eq:sucos-feature, eq:sucos-shape, eq:sucos].

What is ported, and the C++ it mirrors (RDKit ``External/pubchem_shape/PubChemShape.cpp`` plus the
vendored ``pubchem-align3d`` sources ``shape_neighbor.cpp``, ``shape_functions1.cpp``,
``shape_functions2.cpp``, ``shape_constants.hpp``, ``shape_math_functions.hpp``):

``prepare_conformer``   ``PrepareConformer``: canonical frame, steric centre, float coordinates,
                        feature points, ``setAlpha``, self overlaps ``sov`` / ``sof``
``align_shape``         ``AlignShape`` = ``getJointColorTypeSet`` + ``restrictColorAtomType2IndexVectorMap``
                        + ``Neighbor_Conformers`` + ``VApplyRotTransMatrix`` on the fit coordinates
``transform_conformer`` ``TransformConformer`` (transform3 * transform2 * transform1 * transform0)
``align_mol``           ``AlignMolecule(ref, fit, ...)`` as ``rdShapeAlign.AlignMol`` calls it
                        (``applyRefShift = true``): the moved probe coordinates and the Tanimoto pair
``score_shape``         ``ScoreShape``

Types follow the C++: shape coordinates and the overlay matrix are float32, everything else float64,
and every float <-> double cast happens where the C++ casts. The sums the C++ accumulates sequentially
(overlaps, gradients, centroids) are computed term by term with numpy (each term is the same IEEE
operation sequence, hence the same bits) and summed with ``np.cumsum``, which accumulates in order, so
the overlap values are the C++ values to the last bit and the optimizer takes the same path.
``Align3D::exp`` is ``expApproxDouble`` = (1 + x/1024)^1024 by ten squarings, not a library exp
(the lookup tables of ``shape_exp_lookup*.hpp`` are dead code: the calls are commented out).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .mol_prep import PUBCHEM_COLOR_RADIUS, MolStatic
from ._numba_kernels import HAS_NUMBA, neighbor_conformers_nb

__all__ = [
    "ShapeInput",
    "prepare_conformer",
    "align_shape",
    "transform_conformer",
    "align_mol",
    "score_shape",
]

# ``shape_constants.hpp``
_PI = 3.14159265358979323846
_P = 2.7
_P2 = _P * _P
_LAMBDA = (4.0 * _PI) / (3.0 * _P)
_KAPPA = _PI / math.pow(_LAMBDA, 2.0 / 3.0)
_D_CUTOFF = 4.5  # ``setUseCutOff(true)`` is forced by every RDKit entry point
_D2_CUTOFF = _D_CUTOFF * _D_CUTOFF
_EXP_C = 0.0009765625  # 1/1024, ``expApproxDouble``

_QMVAL = 0.707106781187
_QMATRIX_TYPED = (
    (1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    (0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    (0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0),
    (0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0),
    (_QMVAL, -_QMVAL, 0.0, 0.0, 0.0, 0.0, 0.0),
    (_QMVAL, _QMVAL, 0.0, 0.0, 0.0, 0.0, 0.0),
    (0.0, 0.0, -_QMVAL, _QMVAL, 0.0, 0.0, 0.0),
    (0.0, 0.0, _QMVAL, _QMVAL, 0.0, 0.0, 0.0),
    (_QMVAL, 0.0, 0.0, -_QMVAL, 0.0, 0.0, 0.0),
    (0.0, _QMVAL, _QMVAL, 0.0, 0.0, 0.0, 0.0),
    (_QMVAL, 0.0, 0.0, _QMVAL, 0.0, 0.0, 0.0),
    (0.0, -_QMVAL, _QMVAL, 0.0, 0.0, 0.0, 0.0),
    (_QMVAL, 0.0, _QMVAL, 0.0, 0.0, 0.0, 0.0),
    (0.0, _QMVAL, 0.0, _QMVAL, 0.0, 0.0, 0.0),
    (0.0, -_QMVAL, 0.0, _QMVAL, 0.0, 0.0, 0.0),
    (_QMVAL, 0.0, -_QMVAL, 0.0, 0.0, 0.0, 0.0),
)
_MATRIX_TYPED = (
    (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0),
    (1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0),
    (-1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0),
    (-1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0),
    (1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0),
    (1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0),
    (-1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0),
    (-1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0),
    (0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0),
    (0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0),
    (0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0),
    (0.0, -1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0),
    (0.0, 0.0, 1.0, 0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    (0.0, 0.0, 1.0, 0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    (0.0, 0.0, -1.0, 0.0, -1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    (0.0, 0.0, -1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0),
)
_QROT1, _QROT = 0.977659114061, 0.210196709523
_PQMATRIX_TYPED = (
    (
        (1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        (_QROT1, _QROT, 0.0, 0.0, 0.0, 0.0, 0.0),
        (_QROT1, -_QROT, 0.0, 0.0, 0.0, 0.0, 0.0),
        (_QROT1, 0.0, _QROT, 0.0, 0.0, 0.0, 0.0),
        (_QROT1, 0.0, -_QROT, 0.0, 0.0, 0.0, 0.0),
        (_QROT1, 0.0, 0.0, _QROT, 0.0, 0.0, 0.0),
        (_QROT1, 0.0, 0.0, -_QROT, 0.0, 0.0, 0.0),
    ),
    (
        (0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        (_QROT, _QROT1, 0.0, 0.0, 0.0, 0.0, 0.0),
        (_QROT, -_QROT1, 0.0, 0.0, 0.0, 0.0, 0.0),
        (0.0, _QROT1, _QROT, 0.0, 0.0, 0.0, 0.0),
        (0.0, _QROT1, -_QROT, 0.0, 0.0, 0.0, 0.0),
        (0.0, _QROT1, 0.0, _QROT, 0.0, 0.0, 0.0),
        (0.0, _QROT1, 0.0, -_QROT, 0.0, 0.0, 0.0),
    ),
    (
        (0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0),
        (_QROT, 0.0, 0.0, _QROT1, 0.0, 0.0, 0.0),
        (_QROT, 0.0, 0.0, -_QROT1, 0.0, 0.0, 0.0),
        (0.0, _QROT, 0.0, _QROT1, 0.0, 0.0, 0.0),
        (0.0, -_QROT, 0.0, _QROT1, 0.0, 0.0, 0.0),
        (0.0, 0.0, _QROT, _QROT1, 0.0, 0.0, 0.0),
        (0.0, 0.0, -_QROT, _QROT1, 0.0, 0.0, 0.0),
    ),
    (
        (0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0),
        (_QROT, 0.0, _QROT1, 0.0, 0.0, 0.0, 0.0),
        (_QROT, 0.0, -_QROT1, 0.0, 0.0, 0.0, 0.0),
        (0.0, _QROT, _QROT1, 0.0, 0.0, 0.0, 0.0),
        (0.0, -_QROT, _QROT1, 0.0, 0.0, 0.0, 0.0),
        (0.0, 0.0, _QROT1, _QROT, 0.0, 0.0, 0.0),
        (0.0, 0.0, _QROT1, -_QROT, 0.0, 0.0, 0.0),
    ),
)
_D1, _D2 = 0.911634686611, 0.411001457621
_PMATRIX_TYPED = (
    (
        (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0, 0.0, _D1, -_D2, 0.0, _D2, _D1, 0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0, 0.0, _D1, _D2, 0.0, -_D2, _D1, 0.0, 0.0, 0.0),
        (_D1, 0.0, _D2, 0.0, 1.0, 0.0, -_D2, 0.0, _D1, 0.0, 0.0, 0.0),
        (_D1, 0.0, -_D2, 0.0, 1.0, 0.0, _D2, 0.0, _D1, 0.0, 0.0, 0.0),
        (_D1, -_D2, 0.0, _D2, _D1, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0),
        (_D1, _D2, 0.0, -_D2, _D1, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0),
    ),
    (
        (1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0, 0.0, -_D1, -_D2, 0.0, _D2, -_D1, 0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0, 0.0, -_D1, _D2, 0.0, -_D2, -_D1, 0.0, 0.0, 0.0),
        (_D1, _D2, 0.0, _D2, -_D1, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0),
        (_D1, -_D2, 0.0, -_D2, -_D1, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0),
        (_D1, 0.0, _D2, 0.0, -1.0, 0.0, _D2, 0.0, -_D1, 0.0, 0.0, 0.0),
        (_D1, 0.0, -_D2, 0.0, -1.0, 0.0, -_D2, 0.0, -_D1, 0.0, 0.0, 0.0),
    ),
    (
        (-1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0),
        (-_D1, -_D2, 0.0, _D2, -_D1, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0),
        (-_D1, _D2, 0.0, -_D2, -_D1, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0),
        (-_D1, 0.0, _D2, 0.0, -1.0, 0.0, _D2, 0.0, _D1, 0.0, 0.0, 0.0),
        (-_D1, 0.0, -_D2, 0.0, -1.0, 0.0, -_D2, 0.0, _D1, 0.0, 0.0, 0.0),
        (-1.0, 0.0, 0.0, 0.0, -_D1, _D2, 0.0, _D2, _D1, 0.0, 0.0, 0.0),
        (-1.0, 0.0, 0.0, 0.0, -_D1, -_D2, 0.0, -_D2, _D1, 0.0, 0.0, 0.0),
    ),
    (
        (-1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0),
        (-_D1, 0.0, _D2, 0.0, 1.0, 0.0, -_D2, 0.0, -_D1, 0.0, 0.0, 0.0),
        (-_D1, 0.0, -_D2, 0.0, 1.0, 0.0, _D2, 0.0, -_D1, 0.0, 0.0, 0.0),
        (-_D1, _D2, 0.0, _D2, _D1, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0),
        (-_D1, -_D2, 0.0, -_D2, _D1, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0),
        (-1.0, 0.0, 0.0, 0.0, _D1, _D2, 0.0, _D2, -_D1, 0.0, 0.0, 0.0),
        (-1.0, 0.0, 0.0, 0.0, _D1, -_D2, 0.0, -_D2, -_D1, 0.0, 0.0, 0.0),
    ),
)


_QMATRIX_ARR = np.asarray(_QMATRIX_TYPED, dtype=np.float64)
_MATRIX_ARR = np.asarray(_MATRIX_TYPED, dtype=np.float64)
_PQMATRIX_ARR = np.asarray(_PQMATRIX_TYPED, dtype=np.float64)
_PMATRIX_ARR = np.asarray(_PMATRIX_TYPED, dtype=np.float64)


@dataclass
class ShapeInput:
    """The C++ ``ShapeInput``: ``m`` points = selected atoms (type 0) followed by feature points (type 1..5).

    ``coord`` is float32 ``(m, 3)`` as in the C++ (``std::vector<float>``); the rest is double.
    ``color_type_to_index`` is ``colorAtomType2IndexVectorMap`` with ascending keys (a ``std::map``).
    ``align_shape`` overwrites ``coord`` with the overlaid coordinates, as ``AlignShape`` does.
    """

    coord: np.ndarray
    alpha: np.ndarray
    atom_type: np.ndarray
    volume_atom_index: np.ndarray
    color_type_to_index: dict[int, np.ndarray]
    shift: np.ndarray
    inertial_rot: np.ndarray
    sov: float
    sof: float


# ----------------------------------------------------------------------------------------------
# shape_functions2.cpp: overlaps and the analytic gradient
# ----------------------------------------------------------------------------------------------


def _exp_approx(x: np.ndarray) -> np.ndarray:
    """``expApproxDouble``: (1 + x/1024)^1024 by ten squarings."""
    y = 1.0 + _EXP_C * x
    for _ in range(10):
        y = y * y
    return y


def _pair_constants(alpha_fit: np.ndarray, alpha_ref: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``getA_ak`` and ``getOverlap0`` for broadcastable alpha arrays (fit first, as the C++ calls them)."""
    s = alpha_fit + alpha_ref
    pos = s > 0.0
    with np.errstate(divide="ignore", invalid="ignore"):
        a_ak = np.where(pos, (alpha_fit * alpha_ref) / s, 0.0)
        a_pi = np.where(pos, _PI / s, 0.0)
    a_oe = (_P2 * a_pi) * np.sqrt(a_pi)
    return a_ak, a_oe


def _transform(m: list[float] | None, ox: np.ndarray, oy: np.ndarray, oz: np.ndarray):
    """The per-point transform of ``ComputeOverlapAndAnalyticGradient`` (left-to-right sums)."""
    if m is None:
        return ox, oy, oz
    x = (m[9] + m[0] * ox) + m[1] * oy + m[2] * oz
    y = (m[10] + m[3] * ox) + m[4] * oy + m[5] * oz
    z = (m[11] + m[6] * ox) + m[7] * oy + m[8] * oz
    return x, y, z


def _seq_sum(terms: np.ndarray) -> float:
    """Sequential (left-to-right) sum from +0.0, as a C++ ``+=`` loop."""
    if terms.size == 0:
        return 0.0
    return float(np.cumsum(terms)[-1])


class _Pair:
    """Everything of a (ref, fit) pair that does not depend on the pose: ``ComputeOverlapAndAnalyticGradient``
    and ``ComputeFeatureOverlap`` over it, with the C++ loop order (fit outer, ref inner; colour pairs by
    ascending type)."""

    def __init__(self, ref: ShapeInput, fit: ShapeInput, ref_map: dict[int, np.ndarray], fit_map: dict[int, np.ndarray]):
        rc = ref.coord.astype(np.float64)
        fc = fit.coord.astype(np.float64)
        rv = ref.volume_atom_index
        fv = fit.volume_atom_index
        self.rx, self.ry, self.rz = rc[rv, 0], rc[rv, 1], rc[rv, 2]
        self.ox, self.oy, self.oz = fc[fv, 0], fc[fv, 1], fc[fv, 2]
        self.a_ak, self.a_oe = _pair_constants(fit.alpha[fv][:, None], ref.alpha[rv][None, :])
        self.deriv0 = (-2.0 * self.a_oe) * self.a_ak
        self.n_fit, self.n_ref = fv.shape[0], rv.shape[0]
        self.buf = np.zeros((self.n_fit, self.n_ref, 3, 8))  # gradient terms; the unused slots stay +0.0

        pi: list[int] = []
        pj: list[int] = []
        for t in sorted(ref_map):
            fi = fit_map.get(t)
            if fi is None:
                continue
            for i in fi:
                for j in ref_map[t]:
                    pi.append(int(i))
                    pj.append(int(j))
        self.pi = np.asarray(pi, dtype=np.int64)
        self.pj = np.asarray(pj, dtype=np.int64)
        self.fx_all, self.fy_all, self.fz_all = fc[:, 0], fc[:, 1], fc[:, 2]
        self.crx, self.cry, self.crz = rc[self.pj, 0], rc[self.pj, 1], rc[self.pj, 2]
        self.c_a_ak, self.c_a_oe = _pair_constants(fit.alpha[self.pi], ref.alpha[self.pj])

    def shape_overlap(self, m: list[float] | None, need_grad: bool) -> tuple[float, list[float] | None]:
        """``ComputeOverlapAndAnalyticGradient``; ``m`` None is the ``m == NULL`` path (``ComputeShapeOverlap``)."""
        if self.n_fit == 0 or self.n_ref == 0:
            return 0.0, ([0.0] * 7 if need_grad else None)
        x, y, z = _transform(m, self.ox, self.oy, self.oz)
        xd = self.rx[None, :] - x[:, None]
        yd = self.ry[None, :] - y[:, None]
        zd = self.rz[None, :] - z[:, None]
        d2 = xd * xd + yd * yd + zd * zd
        mask = d2 < _D2_CUTOFF
        # Pairs beyond the cutoff are skipped by the C++; zeroing their exp makes every one of their
        # terms a signed zero, and adding a signed zero to a running sum is exact.
        e = np.where(mask, _exp_approx((-np.minimum(d2, _D2_CUTOFF)) * self.a_ak), 0.0)
        o_terms = self.a_oe * e
        if not need_grad:
            return _seq_sum(o_terms.ravel()), None
        f = self.deriv0 * e
        xd = xd * f
        yd = yd * f
        zd = zd * f
        xp2 = (x + x)[:, None]
        yp2 = (y + y)[:, None]
        zp2 = (z + z)[:, None]
        # One sequential pass per accumulator; the three slots per pair reproduce the order of the C++
        # ``g[k] += ...`` statements (unused slots add +0.0, which is exact).
        buf = self.buf
        buf[:, :, 0, 0] = o_terms
        buf[:, :, 0, 1] = xd * xp2
        buf[:, :, 1, 1] = yd * yp2
        buf[:, :, 2, 1] = zd * zp2
        buf[:, :, 0, 2] = -(yd * zp2)
        buf[:, :, 1, 2] = zd * yp2
        buf[:, :, 0, 3] = xd * zp2
        buf[:, :, 1, 3] = -(zd * xp2)
        buf[:, :, 0, 4] = -(xd * yp2)
        buf[:, :, 1, 4] = yd * xp2
        buf[:, :, 0, 5] = xd
        buf[:, :, 0, 6] = yd
        buf[:, :, 0, 7] = zd
        sums = np.cumsum(buf.reshape(-1, 8), axis=0)[-1]
        return float(sums[0]), [float(v) for v in sums[1:]]

    def feature_overlap(self, m: list[float] | None) -> float:
        """``ComputeFeatureOverlap`` over the colour pairs of the (restricted) maps."""
        if self.pi.size == 0:
            return 0.0
        x, y, z = _transform(m, self.fx_all, self.fy_all, self.fz_all)
        xd = x[self.pi] - self.crx
        yd = y[self.pi] - self.cry
        zd = z[self.pi] - self.crz
        d2 = xd * xd + yd * yd + zd * zd
        mask = d2 < _D2_CUTOFF
        e = np.where(mask, _exp_approx((-np.minimum(d2, _D2_CUTOFF)) * self.c_a_ak), 0.0)
        return _seq_sum(self.c_a_oe * e)


# ----------------------------------------------------------------------------------------------
# shape_functions1.cpp: quaternion / matrix helpers and the steric-frame eigenvalues
# ----------------------------------------------------------------------------------------------


def _quat_to_mat(q: list[float]) -> list[float]:
    """``VQuaternionTransArray2RotTransMatrix(double*, q, normalize=false)``."""
    q00, q01, q02, q03 = q[0], q[1], q[2], q[3]
    sqw = q00 * q00
    sqx = q01 * q01
    sqy = q02 * q02
    sqz = q03 * q03
    qxqy = q01 * q02
    qwqz = q00 * q03
    qxqz = q01 * q03
    qwqy = q00 * q02
    qyqz = q02 * q03
    qwqx = q00 * q01
    return [
        sqw + sqx - sqy - sqz,
        2.0 * (qxqy - qwqz),
        2.0 * (qxqz + qwqy),
        2.0 * (qxqy + qwqz),
        sqw - sqx + sqy - sqz,
        2.0 * (qyqz - qwqx),
        2.0 * (qxqz - qwqy),
        2.0 * (qyqz + qwqx),
        sqw - sqx - sqy + sqz,
        q[4],
        q[5],
        q[6],
    ]


def _mat_to_quat(m: list[float]) -> list[float]:
    """``VRotTransMatrix2QuaternionTransArray``."""
    trace = 1.0 + m[0] + m[4] + m[8]
    if trace > 0.00001:
        s = 2.0 * math.sqrt(trace)
        qw = 0.25 * s
        si = 1.0 / s
        qx = (m[7] - m[5]) * si
        qy = (m[2] - m[6]) * si
        qz = (m[3] - m[1]) * si
    elif m[0] > m[4] and m[0] > m[8]:
        s = 2.0 * math.sqrt(1.0 + m[0] - m[4] - m[8])
        si = 1.0 / s
        qw = (m[7] - m[5]) * si
        qx = 0.25 * s
        qy = (m[3] + m[1]) * si
        qz = (m[2] + m[6]) * si
    elif m[4] > m[8]:
        s = 2.0 * math.sqrt(1.0 + m[4] - m[0] - m[8])
        si = 1.0 / s
        qw = (m[2] - m[6]) * si
        qx = (m[3] + m[1]) * si
        qy = 0.25 * s
        qz = (m[7] + m[5]) * si
    else:
        s = 2.0 * math.sqrt(1.0 + m[8] - m[0] - m[4])
        si = 1.0 / s
        qw = (m[3] - m[1]) * si
        qx = (m[2] + m[6]) * si
        qy = (m[7] + m[5]) * si
        qz = 0.25 * s
    s = 1.0 / math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    return [qw * s, qx * s, qy * s, qz * s, m[9], m[10], m[11]]


def _combine(t1: list[float], t2: list[float]) -> list[float]:
    """``VCombineRotTransMatrixMatrix(t, t1, t2)``: t = t1 * t2 (t2 is applied first)."""
    return [
        t1[0] * t2[0] + t1[1] * t2[3] + t1[2] * t2[6],
        t1[0] * t2[1] + t1[1] * t2[4] + t1[2] * t2[7],
        t1[0] * t2[2] + t1[1] * t2[5] + t1[2] * t2[8],
        t1[3] * t2[0] + t1[4] * t2[3] + t1[5] * t2[6],
        t1[3] * t2[1] + t1[4] * t2[4] + t1[5] * t2[7],
        t1[3] * t2[2] + t1[4] * t2[5] + t1[5] * t2[8],
        t1[6] * t2[0] + t1[7] * t2[3] + t1[8] * t2[6],
        t1[6] * t2[1] + t1[7] * t2[4] + t1[8] * t2[7],
        t1[6] * t2[2] + t1[7] * t2[5] + t1[8] * t2[8],
        t1[0] * t2[9] + t1[1] * t2[10] + t1[2] * t2[11] + t1[9],
        t1[3] * t2[9] + t1[4] * t2[10] + t1[5] * t2[11] + t1[10],
        t1[6] * t2[9] + t1[7] * t2[10] + t1[8] * t2[11] + t1[11],
    ]


def _apply_rot_trans_f32(coord: np.ndarray, m: np.ndarray) -> np.ndarray:
    """``VApplyRotTransMatrix(float* c, const float* d, n, const float* m)``: double arithmetic, float result."""
    md = m.astype(np.float64)
    d = coord.astype(np.float64)
    x, y, z = d[:, 0], d[:, 1], d[:, 2]
    out = np.empty_like(coord)
    out[:, 0] = ((md[9] + md[0] * x) + md[1] * y + md[2] * z).astype(np.float32)
    out[:, 1] = ((md[10] + md[3] * x) + md[4] * y + md[5] * z).astype(np.float32)
    out[:, 2] = ((md[11] + md[6] * x) + md[7] * y + md[8] * z).astype(np.float32)
    return out


def _steric_frame_eigenvalues(coord: np.ndarray) -> list[float]:
    """The eigenvalues of ``VStericFrameRotation`` (float coords, double tensor, Jacobi, swap-sorted).

    Only the eigenvalues feed ``CalculateQrat``; the float eigenvector matrix ``m`` of the C++ never
    feeds back into them, nor do the centring steps of ``VTransform2StericFrame``, so they are skipped.
    """
    c = coord.astype(np.float64)
    n = c.shape[0]
    sx, sy, sz = float(c[0, 0]), float(c[0, 1]), float(c[0, 2])
    xx, yy, zz = sx * sx, sy * sy, sz * sz
    it = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    it[0][0] = yy + zz
    it[1][1] = xx + zz
    it[2][2] = xx + yy
    it[0][1] = sx * sy
    it[0][2] = sx * sz
    it[1][2] = sy * sz
    for i in range(1, n):
        sx, sy, sz = float(c[i, 0]), float(c[i, 1]), float(c[i, 2])
        xx, yy, zz = sx * sx, sy * sy, sz * sz
        it[0][0] += yy + zz
        it[1][1] += xx + zz
        it[2][2] += xx + yy
        it[0][1] += sx * sy
        it[0][2] += sx * sz
        it[1][2] += sy * sz
    e = [it[0][0], it[1][1], it[2][2]]
    if n > 1:
        convergence_threshold = 0.000001
        thresh_val = 1.0 / (5.0 * 3.0 * 3.0)
        for it_ in range(1, 51):  # ``for (iter = 0; iter++ < 50;)``: the body sees iter = 1..50
            sum_ = abs(it[0][1]) + abs(it[0][2]) + abs(it[1][2])
            if sum_ < convergence_threshold:
                break
            thresh = sum_ * thresh_val if it_ < 4 else 0.0
            for p in range(2):
                for q in range(p + 1, 3):
                    g = 100.0 * abs(it[p][q])
                    if it_ > 4 and g < convergence_threshold:
                        it[p][q] = 0.0
                    elif thresh < abs(it[p][q]):
                        if g < convergence_threshold:
                            t = it[p][q] / (e[q] - e[p])
                        else:
                            theta = (e[q] - e[p]) / (2.0 * it[p][q])
                            if theta < 0.0:
                                t = -1.0 / (math.sqrt(1.0 + (theta * theta)) - theta)
                            else:
                                t = 1.0 / (math.sqrt(1.0 + (theta * theta)) + theta)
                        cc = 1.0 / math.sqrt(1.0 + (t * t))
                        s = t * cc
                        tau = s / (1.0 + cc)
                        tz = t * it[p][q]
                        it[p][q] = 0.0
                        for r in range(p):
                            g, h = it[r][p], it[r][q]
                            it[r][p] = g - s * (h + g * tau)
                            it[r][q] = h + s * (g - h * tau)
                        for r in range(p + 1, q):
                            g, h = it[p][r], it[r][q]
                            it[p][r] = g - s * (h + g * tau)
                            it[r][q] = h + s * (g - h * tau)
                        for r in range(q + 1, 3):
                            g, h = it[p][r], it[q][r]
                            it[p][r] = g - s * (h + g * tau)
                            it[q][r] = h + s * (g - h * tau)
                        e[p] -= tz
                        e[q] += tz
        if e[0] - e[1] > 0.0001:
            e[0], e[1] = e[1], e[0]
        if e[1] - e[2] > 0.0001:
            e[1], e[2] = e[2], e[1]
            if e[0] - e[1] > 0.0001:
                e[0], e[1] = e[1], e[0]
    return e


def _calculate_qrat(e: list[float], threshold: np.float32) -> int:
    """``CalculateQrat`` on ``ev = (float) e``: float32 arithmetic throughout."""
    ev = [np.float32(v) for v in e]
    oe = [(ev[1] + ev[2]) - ev[0], (ev[0] + ev[2]) - ev[1], (ev[0] + ev[1]) - ev[2]]
    oe.sort(reverse=True)
    qrat = 1000
    if oe[1] > 0:
        u_rqyx = 1 if threshold < (oe[1] / oe[0]) else 0
        u_rqzy = 1 if threshold < (oe[2] / oe[1]) else 0
        qrat = u_rqyx + u_rqzy
    return qrat


# ----------------------------------------------------------------------------------------------
# shape_neighbor.cpp: Neighbor_Conformers
# ----------------------------------------------------------------------------------------------


def _signbit(x: float) -> bool:
    return math.copysign(1.0, x) < 0.0


def _fdiv(a: float, b: float) -> float:
    """IEEE division (inf / nan on a zero divisor, where Python would raise)."""
    if b != 0.0:
        return a / b
    with np.errstate(divide="ignore", invalid="ignore"):
        return float(np.float64(a) / np.float64(b))


def _fmax(a: float, b: float) -> float:
    if a != a:
        return b
    if b != b:
        return a
    return a if a > b else b


def _bracket_step(k: int, g: list[float], og: list[float], q: list[float], oq: list[float], size: float) -> float:
    """The sign-change bracketing step of an iteration start (``iter != 0``) and of the line search."""
    step = _fdiv((q[k] * abs(og[k])) + (oq[k] * abs(g[k])), abs(og[k]) + abs(g[k])) - q[k]
    new_step = size * g[k]
    if abs(step) > abs(new_step):
        step *= abs(_fdiv(new_step, step))
    return step


def _restore_quattrans(dst: list[float], src: list[float]) -> None:
    """The fall-back to the previous step. Upstream writes ``memcpy(qom, old_quattrans, 7 * sizeof(float))``
    (28 of the 56 bytes); RDKit's ``External/pubchem_shape/CMakeLists.txt`` rewrites it to
    ``7 * sizeof(double)`` before compiling, so the installed binary copies all seven values."""
    dst[:] = src


def _neighbor_conformers(
    pair: _Pair,
    ref_coord: np.ndarray,
    fit_coord: np.ndarray,
    ref_sov: float,
    ref_sof: float,
    fit_sov: float,
    fit_sof: float,
    consider_colors: bool,
    max_preiters: int,
    max_postiters: int,
    opt_param: float,
) -> tuple[np.ndarray, float, float]:
    """``Neighbor_Conformers``: start set, pre-iterations on every start, pruning, post-iterations."""
    st_sum_sov = ref_sov + fit_sov
    ct_sum_sov = ref_sof + fit_sof
    qrat_threshold = np.float32(0.7225)
    ref_qrat = _calculate_qrat(_steric_frame_eigenvalues(ref_coord), qrat_threshold)
    fit_qrat = _calculate_qrat(_steric_frame_eigenvalues(fit_coord), qrat_threshold)
    is_qrat_nonzero = ref_qrat > 0 or fit_qrat > 0
    if HAS_NUMBA:
        return neighbor_conformers_nb(
            np.ascontiguousarray(pair.rx, dtype=np.float64),
            np.ascontiguousarray(pair.ry, dtype=np.float64),
            np.ascontiguousarray(pair.rz, dtype=np.float64),
            np.ascontiguousarray(pair.ox, dtype=np.float64),
            np.ascontiguousarray(pair.oy, dtype=np.float64),
            np.ascontiguousarray(pair.oz, dtype=np.float64),
            np.ascontiguousarray(pair.a_ak, dtype=np.float64),
            np.ascontiguousarray(pair.a_oe, dtype=np.float64),
            np.ascontiguousarray(pair.deriv0, dtype=np.float64),
            np.ascontiguousarray(pair.fx_all, dtype=np.float64),
            np.ascontiguousarray(pair.fy_all, dtype=np.float64),
            np.ascontiguousarray(pair.fz_all, dtype=np.float64),
            np.ascontiguousarray(pair.pi, dtype=np.int64),
            np.ascontiguousarray(pair.crx, dtype=np.float64),
            np.ascontiguousarray(pair.cry, dtype=np.float64),
            np.ascontiguousarray(pair.crz, dtype=np.float64),
            np.ascontiguousarray(pair.c_a_ak, dtype=np.float64),
            np.ascontiguousarray(pair.c_a_oe, dtype=np.float64),
            _QMATRIX_ARR,
            _MATRIX_ARR,
            _PQMATRIX_ARR,
            _PMATRIX_ARR,
            bool(is_qrat_nonzero),
            float(ref_sov),
            float(ref_sof),
            float(fit_sov),
            float(fit_sof),
            bool(consider_colors),
            int(max_preiters),
            int(max_postiters),
            float(opt_param),
        )
    npose = 16 if is_qrat_nonzero else 4

    best_qom_pose: list[list[float]] = []
    best_mom_pose: list[list[float]] = []
    for ibest in range(npose):
        if is_qrat_nonzero:
            best_qom_pose.append(list(_QMATRIX_TYPED[ibest]))
            best_mom_pose.append(list(_MATRIX_TYPED[ibest]))
            continue
        m_loc = 0
        f_best = -1.0
        for m_loc_ in range(7):
            qom = list(_PQMATRIX_TYPED[ibest][m_loc_])
            mom = list(_PMATRIX_TYPED[ibest][m_loc_])
            st_tot, _ = pair.shape_overlap(mom, need_grad=False)
            fst = 0.0
            if st_sum_sov > 0 and st_sum_sov > st_tot:
                fst = st_tot / (st_sum_sov - st_tot)
            fct = 0.0
            if consider_colors and ct_sum_sov > 0:
                ct_tot = pair.feature_overlap(_quat_to_mat(qom))
                if ct_sum_sov > ct_tot:
                    fct = ct_tot / (ct_sum_sov - ct_tot)
            f_ = opt_param * (fst - fct) + fct if consider_colors else fst
            if f_ > f_best:
                m_loc = m_loc_
                f_best = f_
        best_qom_pose.append(list(_PQMATRIX_TYPED[ibest][m_loc]))
        best_mom_pose.append(list(_PMATRIX_TYPED[ibest][m_loc]))

    max_quaternion_step = 0.075
    max_translation_step = 0.500
    min_quaternion_step = 0.0002
    min_translation_step = 0.0020
    min_volume_overlap = 0.0020

    old_quattrans_pose = [[0.0] * 7 for _ in range(npose)]
    old_gradient_pose: list[list[float]] = []
    qstep_size_pose = [-0.0010] * npose
    tstep_size_pose = [-0.0100] * npose
    allowed_pose = [True] * npose
    st_tot_pose = [0.0] * npose
    fcomb_best_pose = [0.0] * npose
    for ibest in range(npose):
        st_tot_pose[ibest], grad = pair.shape_overlap(best_mom_pose[ibest], need_grad=True)
        old_gradient_pose.append(grad)

    nbr_st = 0.0
    nbr_ct = 0.0
    nbr_comb_prelim = 0.0
    nbr_comb = 0.0
    best_qom = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]  # uninitialised in the C++; only read if no pose scores > 0

    for icycle in range(2):
        for ibest in range(npose):
            g = list(old_gradient_pose[ibest])
            qstep_size = qstep_size_pose[ibest]
            tstep_size = tstep_size_pose[ibest]
            old_gradient = old_gradient_pose[ibest]
            old_quattrans = old_quattrans_pose[ibest]
            st_tot = st_tot_pose[ibest]
            qom = best_qom_pose[ibest]

            if icycle == 1 and fcomb_best_pose[ibest] <= 0.7 * nbr_comb_prelim:
                allowed_pose[ibest] = False
            if not allowed_pose[ibest]:
                continue

            if icycle == 0:
                start_iter, end_iter = 0, max_preiters
            else:
                start_iter, end_iter = max_preiters, max_preiters + max_postiters

            step = [0.0] * 7
            for it_ in range(start_iter, end_iter):
                converged = False
                if it_ == 0:
                    for k in range(1, 4):
                        step[k] = qstep_size * g[k]
                    for k in range(4, 7):
                        step[k] = tstep_size * g[k]
                else:
                    for k in range(1, 7):
                        size = qstep_size if k < 4 else tstep_size
                        if _signbit(g[k]) != _signbit(old_gradient[k]):
                            step[k] = _bracket_step(k, g, old_gradient, qom, old_quattrans, size)
                        else:
                            step[k] = size * g[k]

                old_overlap = st_tot
                old_quattrans[:] = qom
                old_gradient[:] = g

                line_iter = 0
                qc = qom
                while not converged:
                    mtstep = _fmax(_fmax(abs(step[4]), abs(step[5])), abs(step[6]))
                    if mtstep > max_translation_step:
                        tscale = max_translation_step / mtstep
                        for k in range(4, 7):
                            if abs(step[k]) > max_translation_step:
                                step[k] *= tscale
                    mqstep = _fmax(_fmax(abs(step[1]), abs(step[2])), abs(step[3]))
                    if mqstep > max_quaternion_step:
                        qscale = max_quaternion_step / mqstep
                        for k in range(1, 4):
                            if abs(step[k]) > max_quaternion_step:
                                step[k] *= qscale

                    if min_quaternion_step > mqstep and min_translation_step > mtstep:
                        st_tot = 0.0  # the C++ zeroes it so the old overlap is retained below
                        converged = True
                        break

                    quat_squared = step[1] * step[1] + step[2] * step[2] + step[3] * step[3]
                    step[0] = math.sqrt(1.0 - quat_squared)
                    tm1 = _quat_to_mat(qom)
                    tm2 = _quat_to_mat(step)
                    mc = _combine(tm2, tm1)
                    qc = _mat_to_quat(mc)
                    st_tot, g = pair.shape_overlap(mc, need_grad=True)

                    if st_tot > old_overlap:
                        qom[:] = qc
                        break

                    if line_iter == 2:
                        qstep_size *= 0.1
                        tstep_size *= 0.1
                        for k in range(1, 4):
                            step[k] = qstep_size * old_gradient[k]
                        for k in range(4, 7):
                            step[k] = tstep_size * old_gradient[k]
                        qstep_size *= 5.0
                        tstep_size *= 5.0
                    elif line_iter > 3:
                        converged = True
                        qom[:] = qc
                        break
                    else:
                        # The C++ scales every component, translations included, by qstep_size here
                        # (shape_neighbor.cpp lines 620-675); only the delta caps differ.
                        for k in range(1, 7):
                            fac1, fac2, fac3 = (0.1, 0.001, 0.0005) if k < 4 else (0.5, 0.01, 0.005)
                            if _signbit(g[k]) != _signbit(old_gradient[k]):
                                step[k] = _bracket_step(k, g, old_gradient, qc, old_quattrans, qstep_size)
                            elif 1.0 > abs(g[k]):
                                step[k] = qstep_size * g[k]
                            elif abs(g[k]) > abs(old_gradient[k]):
                                step[k] += qstep_size * g[k]
                            else:
                                delta = g[k] * _fdiv(step[k], old_gradient[k] - g[k])
                                if abs(delta) > abs(step[k] * fac1) and abs(delta) > fac2:
                                    delta *= fac3 / abs(delta)
                                step[k] += delta
                    qom[:] = old_quattrans
                    line_iter += 1

                if converged or min_volume_overlap > (st_tot - old_overlap):
                    if old_overlap > st_tot:
                        st_tot = old_overlap
                        _restore_quattrans(qom, old_quattrans)
                    break

            st_tot_pose[ibest] = st_tot
            qstep_size_pose[ibest] = qstep_size
            tstep_size_pose[ibest] = tstep_size

            fst = 0.0
            if st_sum_sov > 0 and st_sum_sov > st_tot:
                fst = st_tot / (st_sum_sov - st_tot)
            fct = 0.0
            if consider_colors and ct_sum_sov > 0:
                ct_tot = pair.feature_overlap(_quat_to_mat(qom))
                if ct_sum_sov > ct_tot:
                    fct = ct_tot / (ct_sum_sov - ct_tot)
            fcomb = opt_param * (fst - fct) + fct if consider_colors else fst
            if fcomb_best_pose[ibest] < fcomb:
                fcomb_best_pose[ibest] = fcomb
            if icycle == 0:
                if nbr_comb_prelim < fcomb:
                    nbr_comb_prelim = fcomb
            elif nbr_comb < fcomb:
                best_qom = list(qom)
                nbr_st = fst
                nbr_ct = fct
                nbr_comb = fcomb

    matrix = np.asarray(_quat_to_mat(best_qom), dtype=np.float64).astype(np.float32)
    return matrix, nbr_st, nbr_ct


# ----------------------------------------------------------------------------------------------
# PubChemShape.cpp
# ----------------------------------------------------------------------------------------------


def _transform_points(xyz: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """``Transform3D::TransformPoint`` for every point (``rows``: the 3 x 4 affine block, left-to-right sums)."""
    x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    out = np.empty_like(xyz)
    for r in range(3):
        out[:, r] = ((rows[r, 0] * x + rows[r, 1] * y) + rows[r, 2] * z) + rows[r, 3]
    return out


def _seq_mean(points: np.ndarray) -> np.ndarray:
    """``Point3D`` accumulation in order followed by ``/= n``."""
    return np.cumsum(points, axis=0)[-1] / float(points.shape[0])


def _color_map(atom_type: np.ndarray) -> dict[int, np.ndarray]:
    """``getColorAtomType2IndexVectorMap`` (ascending keys)."""
    types = sorted({int(t) for t in atom_type if t > 0})
    return {t: np.nonzero(atom_type == t)[0].astype(np.int64) for t in types}


def _joint_color_types(ref: ShapeInput, fit: ShapeInput) -> set[int]:
    """``getJointColorTypeSet``."""
    return {int(t) for t in fit.atom_type if t > 0} & {int(t) for t in ref.atom_type if t > 0}


def _restrict(color_map: dict[int, np.ndarray], joint: set[int]) -> dict[int, np.ndarray]:
    """``restrictColorAtomType2IndexVectorMap`` on a copy."""
    return {t: v for t, v in color_map.items() if t in joint}


def prepare_conformer(
    xyz: np.ndarray,
    static: MolStatic,
    *,
    use_colors: bool = True,
    normalize: bool = True,
    canonical: tuple[np.ndarray, np.ndarray] | None = None,
) -> ShapeInput:
    """``PrepareConformer(mol, confId, opts)`` with the default options except ``useColors`` / ``normalize``.

    ``canonical`` is ``(rot, trans)`` of ``MolTransforms::computeCanonicalTransform`` (point' = rot @ p +
    trans); when omitted it is computed by :mod:`.canonical_frame`. Hydrogens (Z <= 1) are skipped as
    in ``extractAtomRadii``; dummies too (``includeDummies`` is false).
    """
    xyz = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
    z = np.asarray(static.atomic_num)
    if xyz.shape[0] != z.shape[0]:
        raise ValueError(f"{xyz.shape[0]} coordinates for {z.shape[0]} atoms")
    inertial_rot = np.eye(3)
    shift = np.zeros(3)
    pos = xyz
    if normalize:
        if canonical is None:
            from .canonical_frame import compute_canonical_transform  # noqa: PLC0415

            rot, trans = compute_canonical_transform(xyz, z, ignore_hs=True, normalize_covar=False)
        else:
            rot, trans = canonical
        rot = np.asarray(rot, dtype=np.float64).reshape(3, 3)
        trans = np.asarray(trans, dtype=np.float64).reshape(3)
        pos = _transform_points(xyz, np.concatenate([rot, trans[:, None]], axis=1))
        inertial_rot = rot.copy()
        # initialCentroid: the transpose rotation (translation 0) applied to the translation part
        inv = np.concatenate([rot.T, np.zeros((3, 1))], axis=1)
        shift = _transform_points(trans[None, :], inv)[0]

    sel = np.nonzero(z > 1)[0]
    radii = np.asarray(static.bondi_radius, dtype=np.float64)[sel]
    if np.isnan(radii).any():
        bad = int(z[sel][np.isnan(radii)][0])
        raise ValueError(f"No VdW radius for atom with Z={bad}")
    ave = _seq_mean(pos[sel])
    atom_coord = (pos[sel] - ave if normalize else pos[sel]).astype(np.float32)

    features = static.pubchem_features if use_colors else ()
    feat_coord: list[np.ndarray] = []
    feat_type: list[int] = []
    for atoms, ftype in features:
        idx = np.asarray(atoms, dtype=np.int64)
        if (idx >= z.shape[0]).any() or (z[idx] <= 1).any():
            raise ValueError("Invalid feature atom index")
        floc = _seq_mean(pos[idx])
        if normalize:
            floc = floc - ave
        feat_coord.append(floc.astype(np.float32))
        feat_type.append(int(ftype))

    coord = np.concatenate([atom_coord, np.asarray(feat_coord, dtype=np.float32).reshape(-1, 3)], axis=0)
    rad = np.concatenate([radii, np.full(len(feat_type), PUBCHEM_COLOR_RADIUS)])
    alpha = np.where(rad > 0.0, _KAPPA / (rad * rad), 0.0)
    atom_type = np.concatenate([np.zeros(sel.shape[0], dtype=np.int64), np.asarray(feat_type, dtype=np.int64)])
    volume_atom_index = np.nonzero(atom_type == 0)[0].astype(np.int64)
    shape = ShapeInput(coord, alpha, atom_type, volume_atom_index, {}, shift, inertial_rot, 0.0, 0.0)
    pair = _Pair(shape, shape, {}, {})
    shape.sov = pair.shape_overlap(None, need_grad=False)[0]
    if len(features) > 0:
        shape.color_type_to_index = _color_map(atom_type)
        pair = _Pair(shape, shape, shape.color_type_to_index, shape.color_type_to_index)
        shape.sof = pair.feature_overlap(None)
    return shape


def align_shape(
    ref: ShapeInput,
    fit: ShapeInput,
    *,
    opt_param: float = 1.0,
    max_preiters: int = 10,
    max_postiters: int = 30,
) -> tuple[np.ndarray, float, float]:
    """``AlignShape``: ``(matrix float32[12], shape Tanimoto, colour Tanimoto)``; ``fit.coord`` is overlaid in place."""
    joint = _joint_color_types(ref, fit)
    ref_map = _restrict(ref.color_type_to_index, joint)
    fit_map = _restrict(fit.color_type_to_index, joint)
    pair = _Pair(ref, fit, ref_map, fit_map)
    matrix, nbr_st, nbr_ct = _neighbor_conformers(
        pair, ref.coord, fit.coord, ref.sov, ref.sof, fit.sov, fit.sof, len(joint) > 0, int(max_preiters), int(max_postiters), float(opt_param)
    )
    fit.coord = _apply_rot_trans_f32(fit.coord, matrix)
    return matrix, nbr_st, nbr_ct


def _mat4_mul(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    """``RDNumeric::multiply`` (sequential k accumulation from 0.0)."""
    out = [[0.0] * 4 for _ in range(4)]
    for i in range(4):
        for j in range(4):
            s = 0.0
            for k in range(4):
                s += a[i][k] * b[k][j]
            out[i][j] = s
    return out


def transform_conformer(
    final_trans: np.ndarray, final_rot: np.ndarray, matrix: np.ndarray, fit: ShapeInput, xyz: np.ndarray
) -> np.ndarray:
    """``TransformConformer``: ``transform3 * transform2 * transform1 * transform0`` applied to ``xyz`` (all atoms)."""
    sh = [float(v) for v in fit.shift]
    ir = [float(v) for v in np.asarray(fit.inertial_rot).reshape(9)]
    m = [float(v) for v in np.asarray(matrix, dtype=np.float32).astype(np.float64)]
    fr = [float(v) for v in np.asarray(final_rot, dtype=np.float64).reshape(9)]
    ft = [float(v) for v in np.asarray(final_trans, dtype=np.float64).reshape(3)]
    t0 = [[1.0, 0.0, 0.0, sh[0]], [0.0, 1.0, 0.0, sh[1]], [0.0, 0.0, 1.0, sh[2]], [0.0, 0.0, 0.0, 1.0]]
    t1 = [[ir[0], ir[1], ir[2], 0.0], [ir[3], ir[4], ir[5], 0.0], [ir[6], ir[7], ir[8], 0.0], [0.0, 0.0, 0.0, 1.0]]
    t2 = [[m[0], m[1], m[2], m[9]], [m[3], m[4], m[5], m[10]], [m[6], m[7], m[8], m[11]], [0.0, 0.0, 0.0, 1.0]]
    t3 = [[fr[0], fr[1], fr[2], ft[0]], [fr[3], fr[4], fr[5], ft[1]], [fr[6], fr[7], fr[8], ft[2]], [0.0, 0.0, 0.0, 1.0]]
    final = _mat4_mul(_mat4_mul(_mat4_mul(t3, t2), t1), t0)
    return _transform_points(np.asarray(xyz, dtype=np.float64).reshape(-1, 3), np.asarray(final, dtype=np.float64)[:3])


def align_mol(
    ref_xyz: np.ndarray,
    ref_static: MolStatic,
    fit_xyz: np.ndarray,
    fit_static: MolStatic,
    *,
    use_colors: bool = True,
    opt_param: float = 1.0,
    max_preiters: int = 10,
    max_postiters: int = 30,
    ref_canonical: tuple[np.ndarray, np.ndarray] | None = None,
    fit_canonical: tuple[np.ndarray, np.ndarray] | None = None,
    ref_prepared: ShapeInput | None = None,
) -> tuple[np.ndarray, float, float]:
    """``rdShapeAlign.AlignMol(ref, probe, useColors=, opt_param=, max_preiters=, max_postiters=)``.

    Returns the probe coordinates after the call (float64 ``(n, 3)``, all atoms) and its
    ``(shape_tanimoto, color_tanimoto)`` pair. ``*_canonical`` are the optional precomputed canonical
    transforms of :func:`prepare_conformer`. ``ref_prepared`` reuses a precomputed :class:`ShapeInput`
    for ``ref`` across multiple probes.
    """
    ref = ref_prepared if ref_prepared is not None else prepare_conformer(ref_xyz, ref_static, use_colors=use_colors, canonical=ref_canonical)
    fit = prepare_conformer(fit_xyz, fit_static, use_colors=use_colors, canonical=fit_canonical)
    matrix, st, ct = align_shape(ref, fit, opt_param=opt_param, max_preiters=max_preiters, max_postiters=max_postiters)
    # applyRefShift: into the reference's original frame (its shift undone, its inertial rotation inverted)
    final_trans = np.asarray([-ref.shift[0], -ref.shift[1], -ref.shift[2]])
    final_rot = np.asarray(ref.inertial_rot).reshape(3, 3).T
    return transform_conformer(final_trans, final_rot, matrix, fit, fit_xyz), st, ct


def score_shape(shape1: ShapeInput, shape2: ShapeInput, use_colors: bool) -> tuple[float, float]:
    """``ScoreShape``: shape and feature Tanimoto overlaps of two conformers (Paper Eqs. 25-26)."""
    pair = _Pair(shape1, shape2, {}, {})
    shape_overlap = pair.shape_overlap(None, need_grad=False)[0]
    shape = shape_overlap / (shape1.sov + shape2.sov - shape_overlap)
    color = 0.0
    if use_colors:
        joint = _joint_color_types(shape1, shape2)
        pair = _Pair(shape1, shape2, _restrict(shape1.color_type_to_index, joint), _restrict(shape2.color_type_to_index, joint))
        feature_overlap = pair.feature_overlap(None)
        color = feature_overlap / (shape1.sof + shape2.sof - feature_overlap)
    return shape, color
