# SPDX-License-Identifier: MPL-2.0 AND BSD-3-Clause
# This file ports the SelfAdjointEigenSolver of Eigen 3.4.0 (MPL-2.0) and is distributed as a whole under the
# Mozilla Public License 2.0:
#   This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0. If a copy of the MPL was
#   not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# The text of the licence is in LICENSES/MPL-2.0.txt at the root of the repository. The parts that port RDKit's
# MolTransforms and Transform3D are also covered by the RDKit notice:
# RDKit: Copyright (c) 2006-2015, Rational Discovery LLC, Greg Landrum, and Julie Penzotti and others. All rights
# reserved. Redistributed under the BSD 3-Clause License; the full notice and licence are in
# LICENSES/RDKit-BSD-3-Clause.txt at the root of the repository.
"""``MolTransforms::computeCanonicalTransform`` with Eigen's 3x3 self-adjoint solver, ported step for step.

Sources: RDKit ``Code/GraphMol/MolTransforms/MolTransforms.cpp`` (``computeCentroid``,
``computeCovarianceTerms``, ``getEigenValEigenVectHelper``, ``computeCanonicalTransform``),
``Code/Geometry/Transform3D.cpp`` (``TransformPoint``) and Eigen 3.4.0
``SelfAdjointEigenSolver<Matrix3d>::compute`` with default options. For a fixed-size 3x3 real matrix
that call scales the lower triangle by its largest |entry|, tridiagonalises with the closed-form
``tridiagonalization_inplace_selector<MatrixType,3,false>`` (no Householder sequence), runs the
implicit symmetric QR iteration ``computeFromTridiagonal_impl`` / ``tridiagonal_qr_step`` with
Givens rotations applied to the eigenvector columns, and sorts ascending by repeated first-minimum
selection; ``computeDirect`` is never used. The eigenvector signs are those of this iteration, which
is why ``numpy.linalg.eigh`` cannot replace it.

Every floating-point operation below is written in the order the C++ evaluates it (the installed
RDKit wheel is compiled for SSE2 without FMA contraction), so the port reproduces RDKit's doubles.
"""

from __future__ import annotations

import math
import sys
from typing import Any

import numpy as np

__all__ = [
    "self_adjoint_eigen_3x3",
    "compute_canonical_transform",
    "transform_points",
    "centroid",
    "covariance_terms",
]

_DBL_MIN = sys.float_info.min  # std::numeric_limits<double>::min()
_DBL_EPSILON = sys.float_info.epsilon  # NumTraits<double>::epsilon()
_MAX_ITERATIONS = 30  # SelfAdjointEigenSolver::m_maxIterations (times the matrix size)
#: Which Eigen generation the installed RDKit was linked against. 3.3.x and 3.4.0 differ on this
#: path only in the deflation test of ``computeFromTridiagonal_impl``, the ``e2 == 0`` branch of the
#: Wilkinson shift and the ``z != 0`` early exit of ``tridiagonal_qr_step``; a near-converged extra
#: QR step is a ~180 degree Givens rotation, so the two versions can disagree on eigenvector signs.
EIGEN_33 = True


def _as_f64(x: Any) -> np.ndarray:
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=np.float64)


def _as_int(x: Any) -> np.ndarray:
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=np.int64)


def _seq_sum(v: np.ndarray) -> Any:
    """Left-to-right accumulation along axis 0, as a C++ ``+=`` loop (never numpy's pairwise sum)."""
    if v.shape[0] == 0:
        return np.zeros(v.shape[1:], dtype=np.float64)
    return np.add.accumulate(v, axis=0)[-1]


# --------------------------------------------------------------------------------------------
# Eigen 3.4.0: SelfAdjointEigenSolver<Matrix3d>::compute(matrix, ComputeEigenvectors)
# --------------------------------------------------------------------------------------------


def _hypot(x: float, y: float) -> float:
    """Eigen ``numext::hypot`` = ``positive_real_hypot(|x|, |y|)`` (MathFunctionsImpl.h), not ``std::hypot``."""
    x = abs(x)
    y = abs(y)
    if math.isinf(x) or math.isinf(y):
        return math.inf
    if math.isnan(x) or math.isnan(y):
        return math.nan
    p = max(x, y)
    if p == 0.0:
        return 0.0
    qp = min(y, x) / p
    return p * math.sqrt(1.0 + qp * qp)


def _make_givens(p: float, q: float) -> tuple[float, float]:
    """``JacobiRotation<double>::makeGivens(p, q)`` (Jacobi.h, real specialisation) as ``(c, s)``."""
    if q == 0.0:
        return (-1.0 if p < 0.0 else 1.0), 0.0
    if p == 0.0:
        return 0.0, (1.0 if q < 0.0 else -1.0)
    if abs(p) > abs(q):
        t = q / p
        u = math.sqrt(1.0 + t * t)
        if p < 0.0:
            u = -u
        c = 1.0 / u
        return c, -t * c
    t = p / q
    u = math.sqrt(1.0 + t * t)
    if q < 0.0:
        u = -u
    s = -1.0 / u
    return -t * s, s


def _apply_rotation_columns(q: list[list[float]], p: int, r: int, c: float, s: float) -> None:
    """``internal::apply_rotation_in_the_plane(col p, col r, J)`` with ``J = (c, s)`` (Jacobi.h)."""
    if c == 1.0 and s == 0.0:
        return
    for row in q:
        xi = row[p]
        yi = row[r]
        row[p] = c * xi + s * yi
        row[r] = -s * xi + c * yi


def _tridiagonal_qr_step(diag: list[float], subdiag: list[float], start: int, end: int, q: list[list[float]]) -> None:
    """``internal::tridiagonal_qr_step`` (SelfAdjointEigenSolver.h): one implicit QR step with Wilkinson shift."""
    td = (diag[end - 1] - diag[end]) * 0.5
    e = subdiag[end - 1]
    mu = diag[end]
    if td == 0.0:
        mu -= abs(e)
    elif EIGEN_33:
        e2 = e * e
        h = _hypot(td, e)
        if e2 == 0.0:
            mu -= (e / (td + (1.0 if td > 0.0 else -1.0))) * (e / h)
        else:
            mu -= e2 / (td + (h if td > 0.0 else -h))
    elif e != 0.0:
        e2 = e * e
        h = _hypot(td, e)
        if e2 == 0.0:
            mu -= e / ((td + (h if td > 0.0 else -h)) / e)
        else:
            mu -= e2 / (td + (h if td > 0.0 else -h))

    x = diag[start] - mu
    z = subdiag[start]
    for k in range(start, end):
        if z == 0.0 and not EIGEN_33:
            break
        c, s = _make_givens(x, z)

        sdk = s * diag[k] + c * subdiag[k]
        dkp1 = s * subdiag[k] + c * diag[k + 1]

        diag[k] = c * (c * diag[k] - s * subdiag[k]) - s * (c * subdiag[k] - s * diag[k + 1])
        diag[k + 1] = s * sdk + c * dkp1
        subdiag[k] = c * sdk - s * dkp1

        if k > start:
            subdiag[k - 1] = c * subdiag[k - 1] - s * z

        x = subdiag[k]
        if k < end - 1:
            z = -s * subdiag[k + 1]
            subdiag[k + 1] = c * subdiag[k + 1]

        # Q = Q * G: applyOnTheRight(k, k+1, rot) rotates the two columns by rot.transpose() = (c, -s).
        _apply_rotation_columns(q, k, k + 1, c, -s)


def _compute_from_tridiagonal(diag: list[float], subdiag: list[float], q: list[list[float]]) -> bool:
    """``internal::computeFromTridiagonal_impl`` incl. its ascending sort; returns ``info == Success``."""
    n = len(diag)
    end = n - 1
    start = 0
    it = 0
    precision_inv = 1.0 / _DBL_EPSILON
    precision = 2.0 * _DBL_EPSILON
    while end > 0:
        for i in range(start, end):
            if EIGEN_33:
                # isMuchSmallerThan(|sub|, |d_i| + |d_i+1|, 2 eps) || |sub| <= considerAsZero
                if abs(subdiag[i]) <= abs(abs(diag[i]) + abs(diag[i + 1])) * precision or abs(subdiag[i]) <= _DBL_MIN:
                    subdiag[i] = 0.0
            elif abs(subdiag[i]) < _DBL_MIN:
                subdiag[i] = 0.0
            else:
                scaled_subdiag = precision_inv * subdiag[i]
                if scaled_subdiag * scaled_subdiag <= (abs(diag[i]) + abs(diag[i + 1])):
                    subdiag[i] = 0.0

        while end > 0 and subdiag[end - 1] == 0.0:
            end -= 1
        if end <= 0:
            break

        it += 1
        if it > _MAX_ITERATIONS * n:
            break

        start = end - 1
        while start > 0 and subdiag[start - 1] != 0.0:
            start -= 1

        _tridiagonal_qr_step(diag, subdiag, start, end, q)

    ok = it <= _MAX_ITERATIONS * n
    if ok:
        for i in range(n - 1):
            k = 0
            best = diag[i]
            for j in range(1, n - i):  # diag.segment(i, n-i).minCoeff(&k): first minimum
                if diag[i + j] < best:
                    best = diag[i + j]
                    k = j
            if k > 0:
                diag[i], diag[k + i] = diag[k + i], diag[i]
                for row in q:
                    row[i], row[k + i] = row[k + i], row[i]
    return ok


def _self_adjoint_eigen_3x3(mat: Any) -> tuple[np.ndarray, np.ndarray, bool]:
    m = _as_f64(mat).reshape(3, 3)
    # mat = matrix.triangularView<Lower>(): only the lower triangle is read.
    m00, m10, m11, m20, m21, m22 = (float(m[0, 0]), float(m[1, 0]), float(m[1, 1]), float(m[2, 0]), float(m[2, 1]), float(m[2, 2]))
    scale = max(abs(m00), abs(m10), abs(m11), abs(m20), abs(m21), abs(m22))
    if scale == 0.0:
        scale = 1.0
    m00 /= scale
    m10 /= scale
    m11 /= scale
    m20 /= scale
    m21 /= scale
    m22 /= scale

    # tridiagonalization_inplace_selector<MatrixType,3,false>::run (Tridiagonalization.h)
    diag = [m00, 0.0, 0.0]
    subdiag = [0.0, 0.0]
    v1norm2 = m20 * m20
    if v1norm2 <= _DBL_MIN:
        diag[1] = m11
        diag[2] = m22
        subdiag[0] = m10
        subdiag[1] = m21
        q = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    else:
        beta = math.sqrt(m10 * m10 + v1norm2)
        inv_beta = 1.0 / beta
        m01 = m10 * inv_beta
        m02 = m20 * inv_beta
        qq = 2.0 * m01 * m21 + m02 * (m22 - m11)
        diag[1] = m11 + m02 * qq
        diag[2] = m22 - m02 * qq
        subdiag[0] = beta
        subdiag[1] = m21 - m01 * qq
        q = [[1.0, 0.0, 0.0], [0.0, m01, m02], [0.0, m02, -m01]]

    ok = _compute_from_tridiagonal(diag, subdiag, q)
    eigvals = np.array([d * scale for d in diag], dtype=np.float64)
    return eigvals, np.array(q, dtype=np.float64), ok


def self_adjoint_eigen_3x3(mat: Any) -> tuple[np.ndarray, np.ndarray]:
    """``Eigen::SelfAdjointEigenSolver<Matrix3d>(mat)``: eigenvalues ascending, eigenvectors as columns.

    Only the lower triangle of ``mat`` is read (Eigen's ``triangularView<Lower>``). Raises
    ``ArithmeticError`` if the QR iteration does not converge in ``30 * 3`` steps (Eigen's
    ``NoConvergence``, which RDKit logs and treats as "no transform").
    """
    vals, vecs, ok = _self_adjoint_eigen_3x3(mat)
    if not ok:
        raise ArithmeticError("eigenvalue calculation did not converge")
    return vals, vecs


# --------------------------------------------------------------------------------------------
# RDKit: MolTransforms.cpp
# --------------------------------------------------------------------------------------------


def transform_points(rot: Any, trans: Any, xyz: Any) -> np.ndarray:
    """``Transform3D::TransformPoint`` on every row: ``((r0*x + r1*y) + r2*z) + t`` per coordinate."""
    r = _as_f64(rot).reshape(3, 3)
    t = _as_f64(trans).reshape(3)
    p = _as_f64(xyz).reshape(-1, 3)
    px, py, pz = p[:, 0], p[:, 1], p[:, 2]
    out = np.empty_like(p)
    for i in range(3):
        acc = r[i, 0] * px + r[i, 1] * py
        acc = acc + r[i, 2] * pz
        out[:, i] = acc + t[i]
    return out


def centroid(xyz: Any, atomic_num: Any, *, ignore_hs: bool = True) -> np.ndarray:
    """``MolTransforms::computeCentroid`` (unit weights): sequential sum over kept atoms divided by their count."""
    pos = _as_f64(xyz).reshape(-1, 3)
    keep = (_as_int(atomic_num) != 1) if ignore_hs else np.ones(pos.shape[0], dtype=bool)
    sel = pos[keep]
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.asarray(_seq_sum(sel) / float(sel.shape[0]), dtype=np.float64)


def covariance_terms(xyz: Any, atomic_num: Any, center: Any, *, normalize: bool = False, ignore_hs: bool = True) -> tuple[float, float, float, float, float, float]:
    """``computeCovarianceTerms`` (unit weights): ``(xx, xy, xz, yy, yz, zz)`` summed in atom order."""
    pos = _as_f64(xyz).reshape(-1, 3)
    keep = (_as_int(atomic_num) != 1) if ignore_hs else np.ones(pos.shape[0], dtype=bool)
    loc = pos[keep] - _as_f64(center).reshape(3)
    x, y, z = loc[:, 0], loc[:, 1], loc[:, 2]
    terms = [float(_seq_sum(v)) for v in (x * x, x * y, x * z, y * y, y * z, z * z)]
    if normalize:
        w_sum = float(loc.shape[0])
        terms = [v / w_sum for v in terms]
    return tuple(terms)  # type: ignore[return-value]


def compute_canonical_transform(xyz: Any, atomic_num: Any, *, ignore_hs: bool = True, normalize_covar: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """``MolTransforms::computeCanonicalTransform(conf, nullptr, normalizeCovar, ignoreHs)`` as ``(rot, trans)``.

    ``rot`` rows are the covariance eigenvectors in descending eigenvalue order (row 2 negated when
    the frame is left-handed, RDKit's determinant test) and ``trans = rot @ (-centroid)``; a point
    maps to ``rot @ p + trans`` (use :func:`transform_points` for RDKit's summation order). ``xyz``
    is ``(n, 3)`` in RDKit atom order; ``n`` counts hydrogens even when they are ignored, as
    ``conf.getNumAtoms()`` does.
    """
    pos = _as_f64(xyz).reshape(-1, 3)
    z = _as_int(atomic_num).reshape(-1)
    origin = centroid(pos, z, ignore_hs=ignore_hs)
    rot = np.eye(3, dtype=np.float64)
    if pos.shape[0] > 1:
        xx, xy, xz, yy, yz, zz = covariance_terms(pos, z, origin, normalize=normalize_covar, ignore_hs=ignore_hs)
        vals, vecs, ok = _self_adjoint_eigen_3x3([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
        if ok:
            # std::sort on (index, value) with a.second > b.second: stable for three elements.
            order = sorted(range(3), key=lambda i: float(vals[i]), reverse=True)
            for col in range(3):
                rot[col, :] = vecs[:, order[col]]
    origin = origin * -1.0

    r = [[float(v) for v in row] for row in rot]
    test = (
        r[0][2] * (r[1][0] * r[2][1] - r[2][0] * r[1][1])
        + r[1][2] * (r[2][0] * r[0][1] - r[2][1] * r[0][0])
        + r[2][2] * (r[0][0] * r[1][1] - r[1][0] * r[0][1])
    )
    if test < 0.0:
        rot[2, :] = rot[2, :] * -1.0
    trans = transform_points(rot, np.zeros(3), origin[None, :])[0]
    return rot, trans
