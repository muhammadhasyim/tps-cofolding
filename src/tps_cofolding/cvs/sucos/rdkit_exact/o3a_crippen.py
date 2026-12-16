# SPDX-License-Identifier: MIT AND BSD-3-Clause
# This file is a port of RDKit's MolAlign (O3A with Crippen contributions) and the alignment code of Code/Numerics/Alignment.
# RDKit: Copyright (c) 2006-2015, Rational Discovery LLC, Greg Landrum, and Julie Penzotti and others. All rights
# reserved. Redistributed under the BSD 3-Clause License; the full notice and licence are in
# LICENSES/RDKit-BSD-3-Clause.txt at the root of the repository. The remainder of this file is MIT (LICENSE).
"""``rdMolAlign.GetCrippenO3A(probe, ref, maxIters=...).Align()`` as RDKit computes it, without RDKit.

Line-by-line port of RDKit ``Release_2026_03_5`` (the installed 2026.03.5):

* ``Code/GraphMol/MolAlign/O3AAlignMolecules.cpp``: ``MolHistogram``, ``o3aCrippenCostFunc``,
  ``LAP::computeCostMatrix`` / ``computeMinCostPath`` (Jonker-Volgenant), ``SDM::fillFromLAP`` /
  ``fillFromDist`` / ``prepareMatchWeightsVect`` / ``scoreAlignment``, ``o3aCrippenWeightFunc``,
  ``o3aCrippenScoringFunc``, the two ``O3A`` constructors, ``O3A::align``, ``_rmsdMatchVect``;
* ``Code/GraphMol/MolAlign/AlignMolecules.cpp``: ``getAlignmentTransform`` / ``alignMol``;
* ``Code/Numerics/Alignment/AlignPoints.cpp``: ``AlignPoints`` and its ``jacobi`` solver (this release
  diagonalises Horn's 4x4 quaternion matrix with cyclic Jacobi sweeps capped at ``maxIters``; the
  ``PowerEigenSolver`` of ``Code/Numerics/EigenSolvers`` is not on this path);
* ``Code/Geometry/Transform3D.cpp``: ``SetRotationFromQuaternion``, ``TransformPoint``, ``Reflect``;
* ``Code/GraphMol/Matrices.cpp``: ``get3DDistanceMat`` (no atom weights).

Every floating-point expression keeps the C++ operand order (accumulations are sequential, never
numpy's pairwise ``sum``), the LAP costs are ``std::lround`` integers, ``exp`` is the C library's,
and both ``std::sort`` comparators are total orders, so matches, weights, score and the moved
coordinates are RDKit's bit for bit (``tests/rdkit_exact/test_o3a_crippen.py``).

Vocabulary is RDKit's: the *probe* is moved onto the *reference*; a match is ``(probe atom,
reference atom)``; "heavy" means atomic number > 1 (``getNumHeavyAtoms``). The outer constructor
makes one working copy of the probe that all six ``coeff`` runs share and move in turn, and
``align()`` re-fits the *original* probe with the best run's matches; both are mirrored here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .mol_prep import MolStatic
from ._numba_kernels import (
    HAS_NUMBA,
    lap_cost_matrix_nb,
    lap_min_cost_path_nb,
    o3a_single_nb,
)

__all__ = [
    "O3AResult",
    "crippen_o3a",
    "crippen_o3a_align",
    "distance_matrix",
    "mol_histogram",
    "lap_cost_matrix",
    "lap_min_cost_path",
    "align_points",
    "jacobi_eigen",
    "apply_transform",
]

# O3AAlignMolecules.h
O3_DUMMY_COST = 100000
O3_MAX_H_BINS = 20
O3_MAX_SDM_ITERATIONS = 100
O3_MAX_SDM_THRESHOLD_ITER = 3
O3_THRESHOLD_DIFF_DISTANCE = 0.1
O3_SDM_THRESHOLD_START = 0.7
O3_SDM_THRESHOLD_STEP = 0.3
O3_CHARGE_WEIGHT = 10.0  # the Crippen cost function uses this constant too
O3_RMSD_THRESHOLD = 1.0e-04
O3_SCORE_THRESHOLD = 0.01
O3_SCORING_FUNCTION_ALPHA = 5.0
O3_SCORING_FUNCTION_BETA = 0.5
O3_CRIPPEN_COEFF = 1.0
O3_MAX_WEIGHT_COEFF = 5
# AlignPoints.cpp
ALIGN_TOLERANCE = 1.0e-6

_EYE3 = np.eye(3)
_ZERO3 = np.zeros(3)


@dataclass(frozen=True)
class O3AResult:
    """What ``GetCrippenO3A`` + ``Align()`` expose for one (probe, reference) pair.

    ``matches`` are ``(probe atom, reference atom)`` in RDKit's order, ``weights`` the normalised
    Crippen weights, ``score`` the O3A score; ``transform = (rot, trans)`` is what ``Align()``
    applies to the probe conformer (``apply_transform`` reproduces it bit for bit; ``xyz @ rot.T +
    trans`` is the same up to rounding) and ``rmsd`` is ``Align()``'s return value.
    """

    matches: list[tuple[int, int]]
    weights: np.ndarray
    score: float
    transform: tuple[np.ndarray, np.ndarray]
    rmsd: float


def _seq_sum(a: np.ndarray) -> np.ndarray | float:
    """Left-to-right sum over axis 0, the order of a C++ accumulation loop (``np.sum`` is pairwise)."""
    return np.add.accumulate(a, axis=0)[-1]


def _lround(x: np.ndarray) -> np.ndarray:
    """``std::lround``: nearest integer, halves away from zero."""
    a = np.abs(x)
    f = np.floor(a)
    r = f + (a - f >= 0.5)
    return np.where(x < 0, -r, r).astype(np.int64)


def _is_double_zero(x: float) -> bool:
    """``isDoubleZero``."""
    return (x < 1.0e-10) and (x > -1.0e-10)


# ----------------------------------------------------------------------------------------------
# MolHistogram / LAP
# ----------------------------------------------------------------------------------------------


def distance_matrix(xyz: np.ndarray) -> np.ndarray:
    """``MolOps::get3DDistanceMat(mol, cid, false, false, "")``: ``Point3D::length`` of every pair, zero diagonal."""
    d = xyz[:, None, :] - xyz[None, :, :]
    out = np.sqrt(d[..., 0] * d[..., 0] + d[..., 1] * d[..., 1] + d[..., 2] * d[..., 2])
    np.fill_diagonal(out, 0.0)
    return out


def mol_histogram(xyz: np.ndarray, atomic_num: np.ndarray, n_bins: int = O3_MAX_H_BINS) -> np.ndarray:
    """``MolHistogram``: per heavy atom, counts of all atoms (hydrogens included) by ``floor(distance)`` bin.

    ``(n_heavy, n_bins)`` int64; distances of ``n_bins`` Å or more are dropped.
    """
    bins = np.floor(distance_matrix(xyz)).astype(np.int64)
    rows = bins[np.asarray(atomic_num) > 1]
    out = np.zeros((rows.shape[0], n_bins), dtype=np.int64)
    for y in range(rows.shape[0]):
        b = rows[y]
        out[y] = np.bincount(b[b < n_bins], minlength=n_bins)
    return out


def lap_cost_matrix(ref_hist: np.ndarray, ref_logp: np.ndarray, prb_hist: np.ndarray, prb_logp: np.ndarray, coeff: int) -> np.ndarray:
    """``LAP::computeCostMatrix`` with ``o3aCrippenCostFunc``: reference heavy atoms on rows, probe on columns.

    ``ref_logp`` / ``prb_logp`` are the Crippen logP contributions of the heavy atoms (histogram row
    order). Rows/columns beyond the smaller molecule keep ``O3_DUMMY_COST``. The histogram term
    accumulates bin by bin as the C++ does, skipping bins empty on both sides.
    """
    if HAS_NUMBA:
        return lap_cost_matrix_nb(
            np.ascontiguousarray(ref_hist, dtype=np.int64),
            np.ascontiguousarray(ref_logp, dtype=np.float64),
            np.ascontiguousarray(prb_hist, dtype=np.int64),
            np.ascontiguousarray(prb_logp, dtype=np.float64),
            int(coeff),
        )
    nr, npb = ref_hist.shape[0], prb_hist.shape[0]
    dim = max(nr, npb)
    h_sum = np.zeros((nr, npb))
    for k in range(ref_hist.shape[1]):
        r = ref_hist[:, k][:, None]
        p = prb_hist[:, k][None, :]
        d = (r - p).astype(np.float64)
        s = (r + p).astype(np.float64)
        h_sum += np.divide(d * d, s, out=np.zeros((nr, npb)), where=s != 0)
    dlogp = np.abs(np.asarray(ref_logp)[:, None] - np.asarray(prb_logp)[None, :])
    val = ((float(coeff) * O3_CHARGE_WEIGHT) * dlogp + h_sum) * 1.0e03
    cost = np.full((dim, dim), O3_DUMMY_COST, dtype=np.int64)
    cost[:nr, :npb] = _lround(val)
    return cost


def lap_min_cost_path(cost: np.ndarray) -> np.ndarray:
    """``LAP::computeMinCostPath`` (Jonker & Volgenant 1987) on a square integer cost matrix; returns ``rowSol``.

    Verbatim: column reduction in reverse column order, reduction transfer, two augmenting row
    reduction passes, then Dijkstra augmentation with the same column-list permutation and
    tie-breaking as the C++ (``j2`` persists across rows within one call as it does there).
    """
    if HAS_NUMBA:
        return lap_min_cost_path_nb(np.ascontiguousarray(cost, dtype=np.int64))
    dim = int(cost.shape[0])
    c = cost.tolist()
    rowsol = [0] * dim
    colsol = [0] * dim
    free = [0] * dim
    collist = [0] * dim
    matches = [0] * dim
    d = [0] * dim
    v = [0] * dim
    pred = [0] * dim
    j2 = 0
    last = 0
    mn = 0
    endofpath = 0
    # COLUMN REDUCTION
    for j in range(dim - 1, -1, -1):
        mn = c[0][j]
        imin = 0
        for i in range(1, dim):
            if c[i][j] < mn:
                mn = c[i][j]
                imin = i
        v[j] = mn
        matches[imin] += 1
        if matches[imin] == 1:
            rowsol[imin] = j
            colsol[j] = imin
        else:
            colsol[j] = -1
    # REDUCTION TRANSFER
    numfree = 0
    for i in range(dim):
        if not matches[i]:
            free[numfree] = i
            numfree += 1
        elif matches[i] == 1:
            j1 = rowsol[i]
            mn = O3_DUMMY_COST
            ci = c[i]
            for j in range(dim):
                if j != j1 and ci[j] - v[j] < mn:
                    mn = ci[j] - v[j]
            v[j1] -= mn
    # AUGMENTING ROW REDUCTION
    for _loop in range(2):
        k = 0
        prvnumfree = numfree
        numfree = 0
        while k < prvnumfree:
            i = free[k]
            k += 1
            ci = c[i]
            umin = ci[0] - v[0]
            j1 = 0
            usubmin = O3_DUMMY_COST
            for j in range(1, dim):
                h = ci[j] - v[j]
                if h < usubmin:
                    if h >= umin:
                        usubmin = h
                        j2 = j
                    else:
                        usubmin = umin
                        umin = h
                        j2 = j1
                        j1 = j
            i0 = colsol[j1]
            if umin < usubmin:
                v[j1] -= usubmin - umin
            elif i0 >= 0:
                j1 = j2
                i0 = colsol[j2]
            rowsol[i] = j1
            colsol[j1] = i
            if i0 >= 0:
                if umin < usubmin:
                    k -= 1
                    free[k] = i0
                else:
                    free[numfree] = i0
                    numfree += 1
    # AUGMENT SOLUTION for each free row
    for f in range(numfree):
        freerow = free[f]
        cf = c[freerow]
        for j in range(dim):
            d[j] = cf[j] - v[j]
            pred[j] = freerow
            collist[j] = j
        low = 0
        up = 0
        unassignedfound = False
        while not unassignedfound:
            if up == low:
                last = low - 1
                mn = d[collist[up]]
                up += 1
                for k in range(up, dim):
                    j = collist[k]
                    h = d[j]
                    if h <= mn:
                        if h < mn:
                            up = low
                            mn = h
                        collist[k] = collist[up]
                        collist[up] = j
                        up += 1
                for k in range(low, up):
                    if colsol[collist[k]] < 0:
                        endofpath = collist[k]
                        unassignedfound = True
                        break
            if not unassignedfound:
                j1 = collist[low]
                low += 1
                i = colsol[j1]
                ci = c[i]
                h = ci[j1] - v[j1] - mn
                for k in range(up, dim):
                    j = collist[k]
                    v2 = ci[j] - v[j] - h
                    if v2 < d[j]:
                        pred[j] = i
                        if v2 == mn:
                            if colsol[j] < 0:
                                endofpath = j
                                unassignedfound = True
                                break
                            collist[k] = collist[up]
                            collist[up] = j
                            up += 1
                        d[j] = v2
        for k in range(last + 1):
            j1 = collist[k]
            v[j1] += d[j1] - mn
        while True:
            i = pred[endofpath]
            colsol[endofpath] = i
            j1 = endofpath
            endofpath = rowsol[i]
            rowsol[i] = j1
            if i == freerow:
                break
    return np.asarray(rowsol, dtype=np.int64)


# ----------------------------------------------------------------------------------------------
# SDM (an SDM is a list of (reference atom, probe atom) pairs in RDKit's sorted order)
# ----------------------------------------------------------------------------------------------


def _pairwise_length(xyz: np.ndarray) -> np.ndarray:
    """``(xyz[i] - xyz[j]).length()`` for all i, j."""
    d = xyz[:, None, :] - xyz[None, :, :]
    return np.sqrt(d[..., 0] * d[..., 0] + d[..., 1] * d[..., 1] + d[..., 2] * d[..., 2])


def _fill_from_lap(cost: np.ndarray, rowsol: np.ndarray, ref_heavy: np.ndarray, prb_heavy: np.ndarray, ref_xyz: np.ndarray, prb_xyz: np.ndarray) -> list[tuple[int, int]]:
    """``SDM::fillFromLAP``: the assignment's pairs below ``O3_DUMMY_COST``, scored by how many other pairs they are geometrically inconsistent with."""
    ri: list[int] = []
    pj: list[int] = []
    costs: list[int] = []
    for i in range(ref_heavy.shape[0]):
        j = int(rowsol[i])
        cij = int(cost[i, j])
        if cij >= O3_DUMMY_COST:
            continue
        ri.append(int(ref_heavy[i]))
        pj.append(int(prb_heavy[j]))
        costs.append(cij)
    n = len(ri)
    if n == 0:
        return []
    diff = np.abs(_pairwise_length(ref_xyz[ri]) - _pairwise_length(prb_xyz[pj]))
    np.fill_diagonal(diff, 0.0)
    exceeds = diff > O3_THRESHOLD_DIFF_DISTANCE
    scores = [int(np.count_nonzero(exceeds[i])) if costs[i] >= 0 else 0 for i in range(n)]
    order = sorted(range(n), key=lambda t: (scores[t], costs[t], ri[t], pj[t]))
    return [(ri[t], pj[t]) for t in order]


def _fill_from_dist(threshold: float, ref_xyz: np.ndarray, work: np.ndarray, ref_heavy: np.ndarray, prb_heavy: np.ndarray) -> list[tuple[int, int]]:
    """``SDM::fillFromDist``: heavy-atom pairs closer than ``threshold``, by increasing squared distance, greedily made one-to-one."""
    d = ref_xyz[ref_heavy][:, None, :] - work[prb_heavy][None, :, :]
    sq = d[..., 0] * d[..., 0] + d[..., 1] * d[..., 1] + d[..., 2] * d[..., 2]
    ii, jj = np.nonzero(sq < threshold * threshold)
    if ii.shape[0] == 0:
        return []
    ra = ref_heavy[ii]
    pa = prb_heavy[jj]
    order = np.lexsort((pa, ra, sq[ii, jj]))
    out: list[tuple[int, int]] = []
    ref_used: set[int] = set()
    prb_used: set[int] = set()
    for t in order.tolist():
        a = int(ra[t])
        b = int(pa[t])
        if a in ref_used or b in prb_used:
            break
        out.append((a, b))
        ref_used.add(a)
        prb_used.add(b)
    return out


def _match_weights(sdm: list[tuple[int, int]], ref_logp: np.ndarray, prb_logp: np.ndarray) -> tuple[list[tuple[int, int]], np.ndarray]:
    """``SDM::prepareMatchWeightsVect`` with ``o3aCrippenWeightFunc``: ``(probe, reference)`` matches and weights scaled by their minimum."""
    r = ref_logp[[e[0] for e in sdm]]
    p = prb_logp[[e[1] for e in sdm]]
    w = 0.01 + np.abs(r + p) / (1.0 + np.abs(r - p))
    return [(e[1], e[0]) for e in sdm], w / w.min()


def _score_alignment(sdm: list[tuple[int, int]], ref_xyz: np.ndarray, work: np.ndarray, ref_logp: np.ndarray, prb_logp: np.ndarray) -> float:
    """``SDM::scoreAlignment`` with ``o3aCrippenScoringFunc`` on the current working probe coordinates."""
    score = 0.0
    for ri, pj in sdm:
        dx = ref_xyz[ri, 0] - work[pj, 0]
        dy = ref_xyz[ri, 1] - work[pj, 1]
        dz = ref_xyz[ri, 2] - work[pj, 2]
        sq = dx * dx + dy * dy + dz * dz
        logp_diff = abs(ref_logp[ri] - prb_logp[pj])
        logp_sum = abs(ref_logp[ri] + prb_logp[pj])
        score += (O3_SCORING_FUNCTION_ALPHA + (1.0 + O3_CRIPPEN_COEFF * logp_sum) / (1.0 + logp_diff)) * math.exp(-O3_SCORING_FUNCTION_BETA * sq)
    return score


# ----------------------------------------------------------------------------------------------
# AlignPoints / Transform3D
# ----------------------------------------------------------------------------------------------


def jacobi_eigen(quad: list[list[float]], max_iter: int) -> tuple[list[float], list[list[float]]]:
    """``jacobi`` of AlignPoints.cpp (quatfit.c): cyclic Jacobi sweeps on a symmetric 4x4, at most ``max_iter``.

    ``quad`` (nested lists; only its upper triangle is read) is destroyed. Returns the eigenvalues
    in ascending order and the eigenvector matrix with eigenvector ``j`` in column ``j``.
    """
    vecs = [[0.0] * 4 for _ in range(4)]
    vals = [0.0] * 4
    for j in range(4):
        vecs[j][j] = 1.0
        vals[j] = quad[j][j]
    for _l in range(max_iter):
        diag_norm = 0.0
        off_diag_norm = 0.0
        for j in range(4):
            diag_norm += abs(vals[j])
            for i in range(j):
                off_diag_norm += abs(quad[i][j])
        if abs(diag_norm) > 1.0e-16 and (off_diag_norm / diag_norm) <= ALIGN_TOLERANCE:
            break
        for j in range(1, 4):
            for i in range(j):
                b = quad[i][j]
                if abs(b) > 0.0:
                    dma = vals[j] - vals[i]
                    if (abs(dma) + abs(b)) <= abs(dma):
                        t = b / dma
                    else:
                        q = 0.5 * dma / b
                        t = 1.0 / (abs(q) + math.sqrt(1.0 + q * q))
                        if q < 0.0:
                            t = -t
                    c = 1.0 / math.sqrt(t * t + 1.0)
                    s = t * c
                    quad[i][j] = 0.0
                    for k in range(i):
                        atemp = c * quad[k][i] - s * quad[k][j]
                        quad[k][j] = s * quad[k][i] + c * quad[k][j]
                        quad[k][i] = atemp
                    for k in range(i + 1, j):
                        atemp = c * quad[i][k] - s * quad[k][j]
                        quad[k][j] = s * quad[i][k] + c * quad[k][j]
                        quad[i][k] = atemp
                    for k in range(j + 1, 4):
                        atemp = c * quad[i][k] - s * quad[j][k]
                        quad[j][k] = s * quad[i][k] + c * quad[j][k]
                        quad[i][k] = atemp
                    for k in range(4):
                        vtemp = c * vecs[k][i] - s * vecs[k][j]
                        vecs[k][j] = s * vecs[k][i] + c * vecs[k][j]
                        vecs[k][i] = vtemp
                    dtemp = c * c * vals[i] + s * s * vals[j] - 2.0 * c * s * b
                    vals[j] = s * s * vals[i] + c * c * vals[j] + 2.0 * c * s * b
                    vals[i] = dtemp
    # selection sort of the eigenvalues, carrying the eigenvector columns along
    for j in range(3):
        k = j
        dtemp = vals[k]
        for i in range(j + 1, 4):
            if vals[i] < dtemp:
                k = i
                dtemp = vals[k]
        if k > j:
            vals[k] = vals[j]
            vals[j] = dtemp
            for i in range(4):
                dtemp = vecs[i][k]
                vecs[i][k] = vecs[i][j]
                vecs[i][j] = dtemp
    return vals, vecs


def _rotation_from_quaternion(q: list[float]) -> np.ndarray:
    """``Transform3D::SetRotationFromQuaternion`` (the quaternion is normalised through ``sumSq``)."""
    q00 = q[0] * q[0]
    q11 = q[1] * q[1]
    q22 = q[2] * q[2]
    q33 = q[3] * q[3]
    sum_sq = q00 + q11 + q22 + q33
    q01 = 2 * q[0] * q[1]
    q02 = 2 * q[0] * q[2]
    q03 = 2 * q[0] * q[3]
    q12 = 2 * q[1] * q[2]
    q13 = 2 * q[1] * q[3]
    q23 = 2 * q[2] * q[3]
    return np.array(
        [
            [(q00 + q11 - q22 - q33) / sum_sq, (q12 + q03) / sum_sq, (q13 - q02) / sum_sq],
            [(q12 - q03) / sum_sq, (q00 - q11 + q22 - q33) / sum_sq, (q23 + q01) / sum_sq],
            [(q13 + q02) / sum_sq, (q23 - q01) / sum_sq, (q00 - q11 - q22 + q33) / sum_sq],
        ]
    )


def apply_transform(xyz: np.ndarray, rot: np.ndarray, trans: np.ndarray) -> np.ndarray:
    """``MolTransforms::transformConformer``: ``Transform3D::TransformPoint`` on every row, same operand order."""
    x = xyz[:, 0:1]
    y = xyz[:, 1:2]
    z = xyz[:, 2:3]
    return (rot[:, 0][None, :] * x + rot[:, 1][None, :] * y) + rot[:, 2][None, :] * z + trans[None, :]


def align_points(ref_pts: np.ndarray, prb_pts: np.ndarray, weights: np.ndarray | None, reflect: bool, max_iters: int) -> tuple[np.ndarray, np.ndarray, float]:
    """``RDNumeric::Alignments::AlignPoints``: weighted Horn/Kabsch fit of ``prb_pts`` onto ``ref_pts``.

    Returns ``(rot, trans, ssr)``; ``apply_transform(prb_pts, rot, trans)`` is the fitted probe and
    ``ssr`` the weighted sum of squared residuals (clipped to 0 when within ``ALIGN_TOLERANCE``).
    """
    npt = ref_pts.shape[0]
    if weights is None:
        w = np.ones(npt)
        wts_sum = float(npt)
    else:
        w = np.asarray(weights, dtype=np.float64)
        if np.any(w <= 0.0):
            raise ValueError("Negative weight specified for a point")
        wts_sum = float(_seq_sum(w))
    rpt_sum = _seq_sum(ref_pts * w[:, None])
    ppt_sum = _seq_sum(prb_pts * w[:, None])
    rpt_sum_lensq = float(_seq_sum((ref_pts[:, 0] * ref_pts[:, 0] + ref_pts[:, 1] * ref_pts[:, 1] + ref_pts[:, 2] * ref_pts[:, 2]) * w))
    ppt_sum_lensq = float(_seq_sum((prb_pts[:, 0] * prb_pts[:, 0] + prb_pts[:, 1] * prb_pts[:, 1] + prb_pts[:, 2] * prb_pts[:, 2]) * w))
    # _computeCovarianceMat: cov[a][b] += (w * p_a) * r_b
    cov = _seq_sum((prb_pts * w[:, None])[:, :, None] * ref_pts[:, None, :])
    if reflect:
        rpt_sum = rpt_sum * -1.0
        cov = -cov
    cov_l = cov.tolist()
    r = rpt_sum.tolist()
    p = ppt_sum.tolist()
    # _covertCovMatToQuad
    temp = p[0] / wts_sum
    px_rx = cov_l[0][0] - temp * r[0]
    px_ry = cov_l[0][1] - temp * r[1]
    px_rz = cov_l[0][2] - temp * r[2]
    temp = p[1] / wts_sum
    py_rx = cov_l[1][0] - temp * r[0]
    py_ry = cov_l[1][1] - temp * r[1]
    py_rz = cov_l[1][2] - temp * r[2]
    temp = p[2] / wts_sum
    pz_rx = cov_l[2][0] - temp * r[0]
    pz_ry = cov_l[2][1] - temp * r[1]
    pz_rz = cov_l[2][2] - temp * r[2]
    quad = [[0.0] * 4 for _ in range(4)]
    quad[0][0] = -2.0 * (px_rx + py_ry + pz_rz)
    quad[1][1] = -2.0 * (px_rx - py_ry - pz_rz)
    quad[2][2] = -2.0 * (py_ry - pz_rz - px_rx)
    quad[3][3] = -2.0 * (pz_rz - px_rx - py_ry)
    quad[0][1] = quad[1][0] = 2.0 * (py_rz - pz_ry)
    quad[0][2] = quad[2][0] = 2.0 * (pz_rx - px_rz)
    quad[0][3] = quad[3][0] = 2.0 * (px_ry - py_rx)
    quad[1][2] = quad[2][1] = -2.0 * (px_ry + py_rx)
    quad[1][3] = quad[3][1] = -2.0 * (pz_rx + px_rz)
    quad[2][3] = quad[3][2] = -2.0 * (py_rz + pz_ry)
    eigen_vals, eigen_vecs = jacobi_eigen(quad, max_iters)
    rot = _rotation_from_quaternion([eigen_vecs[0][0], eigen_vecs[1][0], eigen_vecs[2][0], eigen_vecs[3][0]])
    if reflect:
        rot = rot * -1.0
    p_lensq = p[0] * p[0] + p[1] * p[1] + p[2] * p[2]
    r_lensq = r[0] * r[0] + r[1] * r[1] + r[2] * r[2]
    ssr = eigen_vals[0] - (p_lensq + r_lensq) / wts_sum + rpt_sum_lensq + ppt_sum_lensq
    if ssr < 0.0 and abs(ssr) < ALIGN_TOLERANCE:
        ssr = 0.0
    if reflect:
        rpt_sum = rpt_sum * -1.0
    moved_p = apply_transform(ppt_sum[None, :], rot, _ZERO3)[0]
    move = (rpt_sum - moved_p) / wts_sum
    return rot, move, ssr


def _alignment_transform(ref_xyz: np.ndarray, prb_xyz: np.ndarray, matches: list[tuple[int, int]], weights: np.ndarray, reflect: bool, max_iters: int) -> tuple[np.ndarray, np.ndarray, float]:
    """``MolAlign::getAlignmentTransform`` with an explicit atom map: ``(rot, trans, rmsd)``."""
    p_idx = [m[0] for m in matches]
    r_idx = [m[1] for m in matches]
    rot, trans, ssr = align_points(ref_xyz[r_idx], prb_xyz[p_idx], weights, reflect, max_iters)
    return rot, trans, math.sqrt(ssr / float(len(matches)))


def _rmsd_match_vect(prb_xyz: np.ndarray, ref_xyz: np.ndarray, matches: list[tuple[int, int]], prb_heavy: np.ndarray, ref_heavy: np.ndarray) -> float:
    """``_rmsdMatchVect``: RMSD over the matches, or the heavy-atom centroid distance without any."""
    if matches:
        d = prb_xyz[[m[0] for m in matches]] - ref_xyz[[m[1] for m in matches]]
        total = float(_seq_sum(d[:, 0] * d[:, 0] + d[:, 1] * d[:, 1] + d[:, 2] * d[:, 2]))
        return math.sqrt(total / len(matches))
    ref_ctd = _seq_sum(ref_xyz[ref_heavy]) / float(ref_heavy.shape[0])
    prb_ctd = _seq_sum(prb_xyz[prb_heavy]) / float(prb_heavy.shape[0])
    d = (ref_ctd - prb_ctd).tolist()
    return math.sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2])


# ----------------------------------------------------------------------------------------------
# O3A
# ----------------------------------------------------------------------------------------------


def _o3a_single(
    coeff: int,
    work: np.ndarray,
    ref_xyz: np.ndarray,
    ref_hist: np.ndarray,
    prb_hist: np.ndarray,
    ref_logp: np.ndarray,
    prb_logp: np.ndarray,
    ref_heavy: np.ndarray,
    prb_heavy: np.ndarray,
    reflect: bool,
    max_iters: int,
) -> tuple[list[tuple[int, int]], float, np.ndarray]:
    """The inner ``O3A::O3A(costFunc, ...)`` constructor for one cost coefficient (accuracy 0, not local, no constraints).

    ``work`` is the shared working copy of the probe; the moved copy is returned with the best SDM
    and its score. The SDM threshold loop keeps a pose while it gains pairs or lowers the RMSD by
    more than ``O3_RMSD_THRESHOLD``; scores must improve by ``O3_SCORE_THRESHOLD`` to replace a best.
    """
    if HAS_NUMBA:
        br, bp, n_best, best_sc, work_out = o3a_single_nb(
            int(coeff),
            np.ascontiguousarray(work, dtype=np.float64),
            np.ascontiguousarray(ref_xyz, dtype=np.float64),
            np.ascontiguousarray(ref_hist, dtype=np.int64),
            np.ascontiguousarray(prb_hist, dtype=np.int64),
            np.ascontiguousarray(ref_logp, dtype=np.float64),
            np.ascontiguousarray(prb_logp, dtype=np.float64),
            np.ascontiguousarray(ref_heavy, dtype=np.int64),
            np.ascontiguousarray(prb_heavy, dtype=np.int64),
            bool(reflect),
            int(max_iters),
        )
        sdm_out = [(int(br[m]), int(bp[m])) for m in range(int(n_best))]
        return sdm_out, float(best_sc), work_out
    cost = lap_cost_matrix(ref_hist, ref_logp[ref_heavy], prb_hist, prb_logp[prb_heavy], coeff)
    rowsol = lap_min_cost_path(cost)
    start_sdm = _fill_from_lap(cost, rowsol, ref_heavy, prb_heavy, ref_xyz, work)
    pairs = [0, 0, 0, 0]
    score = [0.0, 0.0, 0.0]
    pairs_rmsd = [0.0, 0.0]
    best_sdm: list[list[tuple[int, int]] | None] = [None, None, None]
    for i in range(3, len(start_sdm)):
        matches, weights = _match_weights(start_sdm[:i], ref_logp, prb_logp)
        rot, trans, _ = _alignment_transform(ref_xyz, work, matches, weights, reflect, max_iters)
        work = apply_transform(work, rot, trans)
        pairs[1] = 0
        score[1] = 0.0
        for sdm_threshold_it in range(O3_MAX_SDM_THRESHOLD_ITER):
            pairs[2] = 0
            flag = True
            it = 0
            sdm_threshold_dist = O3_SDM_THRESHOLD_START + float(sdm_threshold_it) * O3_SDM_THRESHOLD_STEP
            while flag and it < O3_MAX_SDM_ITERATIONS:
                progress_sdm = _fill_from_dist(sdm_threshold_dist, ref_xyz, work, ref_heavy, prb_heavy)
                pairs[3] = len(progress_sdm)
                if pairs[3] < 3:
                    break
                matches, weights = _match_weights(progress_sdm, ref_logp, prb_logp)
                rot, trans, pairs_rmsd[1] = _alignment_transform(ref_xyz, work, matches, weights, reflect, max_iters)
                flag = (pairs[3] > pairs[2]) or ((pairs[3] == pairs[2]) and ((it == 0) or ((pairs_rmsd[0] - pairs_rmsd[1]) > O3_RMSD_THRESHOLD)))
                if flag:
                    pairs[2] = pairs[3]
                    pairs_rmsd[0] = pairs_rmsd[1]
                    best_sdm[2] = progress_sdm
                    work = apply_transform(work, rot, trans)
                it += 1
            score[2] = _score_alignment(best_sdm[2], ref_xyz, work, ref_logp, prb_logp) if pairs[2] >= 3 else 0.0
            if (score[2] - score[1]) > O3_SCORE_THRESHOLD:
                pairs[1] = pairs[2]
                score[1] = score[2]
                best_sdm[1] = best_sdm[2]
        if (score[1] - score[0]) > O3_SCORE_THRESHOLD:
            pairs[0] = pairs[1]
            score[0] = score[1]
            best_sdm[0] = best_sdm[1]
    if pairs[0] < 3 and len(start_sdm) >= 3:
        pairs[0] = len(start_sdm)
        best_sdm[0] = start_sdm
        score[0] = _score_alignment(start_sdm, ref_xyz, work, ref_logp, prb_logp)
    if pairs[0] >= 3:
        return list(best_sdm[0]), score[0], work
    return [], 0.0, work


def crippen_o3a(
    prb_xyz: np.ndarray,
    prb_static: MolStatic,
    ref_xyz: np.ndarray,
    ref_static: MolStatic,
    *,
    max_iters: int = 50,
    reflect: bool = False,
    prb_hist: np.ndarray | None = None,
    ref_hist: np.ndarray | None = None,
) -> O3AResult:
    """``rdMolAlign.GetCrippenO3A(prb, ref, maxIters=max_iters, reflect=reflect)`` with its ``Align()`` transform.

    Coordinates are ``(n, 3)`` float64 in RDKit atom order; the Crippen logP contributions come from
    ``MolStatic`` (what the wrapper computes with ``getCrippenAtomContribs``). Default conformers,
    ``options=0``, no constraints. The six ``coeff = 0..O3_MAX_WEIGHT_COEFF`` runs share one working
    probe copy; the first run is always kept, later ones replace it when their score is better by
    ``O3_SCORE_THRESHOLD`` (or the kept score is zero).
    """
    prb_xyz = np.array(prb_xyz, dtype=np.float64)
    ref_xyz = np.array(ref_xyz, dtype=np.float64)
    prb_logp = np.asarray(prb_static.crippen_logp, dtype=np.float64)
    ref_logp = np.asarray(ref_static.crippen_logp, dtype=np.float64)
    prb_heavy = np.flatnonzero(np.asarray(prb_static.atomic_num) > 1)
    ref_heavy = np.flatnonzero(np.asarray(ref_static.atomic_num) > 1)
    if ref_hist is None:
        ref_hist = mol_histogram(ref_xyz, ref_static.atomic_num)
    if prb_hist is None:
        prb_hist = mol_histogram(prb_xyz, prb_static.atomic_num)
    work = prb_xyz.copy()
    best_sdm: list[tuple[int, int]] = []
    best_score = 0.0
    for coeff in range(O3_MAX_WEIGHT_COEFF + 1):
        sdm, score, work = _o3a_single(coeff, work, ref_xyz, ref_hist, prb_hist, ref_logp, prb_logp, ref_heavy, prb_heavy, reflect, max_iters)
        if ((score - best_score) > O3_SCORE_THRESHOLD) or _is_double_zero(best_score):
            best_sdm = sdm
            best_score = score
    if len(best_sdm) >= 3:
        matches, weights = _match_weights(best_sdm, ref_logp, prb_logp)
        score = best_score
    else:
        matches, weights, score = [], np.zeros(0), 0.0
    # O3A::align(): refit the original probe with the best matches
    if len(matches) >= 3:
        rot, trans, _ = _alignment_transform(ref_xyz, prb_xyz, matches, weights, reflect, max_iters)
        moved = apply_transform(prb_xyz, rot, trans)
    else:
        rot, trans, moved = _EYE3.copy(), _ZERO3.copy(), prb_xyz
    rmsd = _rmsd_match_vect(moved, ref_xyz, matches, prb_heavy, ref_heavy)
    return O3AResult(matches=matches, weights=weights, score=score, transform=(rot, trans), rmsd=rmsd)


def crippen_o3a_align(
    prb_xyz: np.ndarray,
    prb_static: MolStatic,
    ref_xyz: np.ndarray,
    ref_static: MolStatic,
    *,
    max_iters: int = 50,
    prb_hist: np.ndarray | None = None,
    ref_hist: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """``GetCrippenO3A(prb, ref, maxIters=max_iters).Align()``: the moved probe coordinates and the RMSD it returns."""
    res = crippen_o3a(
        prb_xyz, prb_static, ref_xyz, ref_static,
        max_iters=max_iters, prb_hist=prb_hist, ref_hist=ref_hist,
    )
    rot, trans = res.transform
    return apply_transform(np.asarray(prb_xyz, dtype=np.float64), rot, trans), res.rmsd
