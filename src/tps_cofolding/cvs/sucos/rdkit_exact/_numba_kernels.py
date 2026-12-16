# SPDX-License-Identifier: MIT AND BSD-3-Clause
# This file contains Numba-compiled ports of RDKit's MolAlign, Code/Numerics/Alignment, rdShapeHelpers,
# rdkit/Chem/FeatMaps, External/pubchem_shape wrapper (BSD-3-Clause, notice below) and pubchem-align3d
# (https://github.com/ncbi/pubchem-align3d, United States Government Work in the public domain; see THIRD_PARTY.md
# and CITATION.cff).
# RDKit: Copyright (c) 2006-2015, Rational Discovery LLC, Greg Landrum, and Julie Penzotti and others. All rights
# reserved. Redistributed under the BSD 3-Clause License; the full notice and licence are in
# LICENSES/RDKit-BSD-3-Clause.txt at the root of the repository. The remainder of this file is MIT (LICENSE).
"""Bit-exact Numba ``@njit(nogil=True)`` kernels for the RDKit-free exact SuCOS pipeline.

Every floating-point accumulation preserves the exact IEEE-754 operand order of the
C++ / pure-Python ports (no ``fastmath``, no reassociation). All kernels release the
GIL so ``PaperSucosEvaluator`` can scale across CPU cores via ``ThreadPoolExecutor``
with zero process-spawn or pickle overhead.
"""

from __future__ import annotations

import math

import numpy as np

try:
    from numba import njit

    HAS_NUMBA = True
except Exception:  # pragma: no cover - optional fallback
    HAS_NUMBA = False

    def njit(*args, **kwargs):  # type: ignore[misc]
        def _wrap(fn):
            return fn

        return _wrap


# ----------------------------------------------------------------------------------------------
# Constants (mirroring o3a_crippen.py and pubchem_shape.py)
# ----------------------------------------------------------------------------------------------

_O3_DUMMY_COST = 100000
_O3_MAX_SDM_ITERATIONS = 100
_O3_MAX_SDM_THRESHOLD_ITER = 3
_O3_THRESHOLD_DIFF_DISTANCE = 0.1
_O3_SDM_THRESHOLD_START = 0.7
_O3_SDM_THRESHOLD_STEP = 0.3
_O3_CHARGE_WEIGHT = 10.0
_O3_RMSD_THRESHOLD = 1.0e-04
_O3_SCORE_THRESHOLD = 0.01
_O3_SCORING_FUNCTION_ALPHA = 5.0
_O3_SCORING_FUNCTION_BETA = 0.5
_O3_CRIPPEN_COEFF = 1.0
_O3_MAX_WEIGHT_COEFF = 5
_ALIGN_TOLERANCE = 1.0e-6

_D2_CUTOFF = 4.5 * 4.5
_EXP_C = 0.0009765625  # 1 / 1024
_FEATMAP_RADIUS2 = 2.5 * 2.5
_FEATMAP_WIDTH = 1.0


# ----------------------------------------------------------------------------------------------
# O3A Crippen kernels
# ----------------------------------------------------------------------------------------------


@njit(nogil=True, cache=True)
def _lround_scalar(x: float) -> int:
    a = abs(x)
    f = math.floor(a)
    r = f + (1.0 if (a - f) >= 0.5 else 0.0)
    return int(-r) if x < 0.0 else int(r)


@njit(nogil=True, cache=True)
def lap_cost_matrix_nb(
    ref_hist: np.ndarray,
    ref_logp_h: np.ndarray,
    prb_hist: np.ndarray,
    prb_logp_h: np.ndarray,
    coeff: int,
) -> np.ndarray:
    nr = ref_hist.shape[0]
    npb = prb_hist.shape[0]
    nbins = ref_hist.shape[1]
    dim = nr if nr >= npb else npb
    cost = np.full((dim, dim), _O3_DUMMY_COST, dtype=np.int64)
    c_scale = float(coeff) * _O3_CHARGE_WEIGHT
    for i in range(nr):
        rl = ref_logp_h[i]
        for j in range(npb):
            h_sum = 0.0
            for k in range(nbins):
                r = ref_hist[i, k]
                p = prb_hist[j, k]
                s = r + p
                if s != 0:
                    d = float(r - p)
                    h_sum += (d * d) / float(s)
            dlogp = abs(rl - prb_logp_h[j])
            val = (c_scale * dlogp + h_sum) * 1.0e03
            cost[i, j] = _lround_scalar(val)
    return cost


@njit(nogil=True, cache=True)
def lap_min_cost_path_nb(cost: np.ndarray) -> np.ndarray:
    dim = cost.shape[0]
    rowsol = np.zeros(dim, dtype=np.int64)
    colsol = np.zeros(dim, dtype=np.int64)
    free = np.zeros(dim, dtype=np.int64)
    collist = np.zeros(dim, dtype=np.int64)
    matches = np.zeros(dim, dtype=np.int64)
    d = np.zeros(dim, dtype=np.int64)
    v = np.zeros(dim, dtype=np.int64)
    pred = np.zeros(dim, dtype=np.int64)
    j2 = 0
    last = 0
    mn = 0
    endofpath = 0

    for j in range(dim - 1, -1, -1):
        mn = cost[0, j]
        imin = 0
        for i in range(1, dim):
            cij = cost[i, j]
            if cij < mn:
                mn = cij
                imin = i
        v[j] = mn
        matches[imin] += 1
        if matches[imin] == 1:
            rowsol[imin] = j
            colsol[j] = imin
        else:
            colsol[j] = -1

    numfree = 0
    for i in range(dim):
        if matches[i] == 0:
            free[numfree] = i
            numfree += 1
        elif matches[i] == 1:
            j1 = rowsol[i]
            mn = _O3_DUMMY_COST
            for j in range(dim):
                if j != j1:
                    h = cost[i, j] - v[j]
                    if h < mn:
                        mn = h
            v[j1] -= mn

    for _loop in range(2):
        k = 0
        prvnumfree = numfree
        numfree = 0
        while k < prvnumfree:
            i = free[k]
            k += 1
            umin = cost[i, 0] - v[0]
            j1 = 0
            usubmin = _O3_DUMMY_COST
            for j in range(1, dim):
                h = cost[i, j] - v[j]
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

    for f in range(numfree):
        freerow = free[f]
        for j in range(dim):
            d[j] = cost[freerow, j] - v[j]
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
                h = cost[i, j1] - v[j1] - mn
                for k in range(up, dim):
                    j = collist[k]
                    v2 = cost[i, j] - v[j] - h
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
    return rowsol


@njit(nogil=True, cache=True)
def _jacobi_eigen_4x4(quad: np.ndarray, max_iter: int) -> tuple[np.ndarray, np.ndarray]:
    vecs = np.zeros((4, 4), dtype=np.float64)
    vals = np.zeros(4, dtype=np.float64)
    for j in range(4):
        vecs[j, j] = 1.0
        vals[j] = quad[j, j]
    for _l in range(max_iter):
        diag_norm = 0.0
        off_diag_norm = 0.0
        for j in range(4):
            diag_norm += abs(vals[j])
            for i in range(j):
                off_diag_norm += abs(quad[i, j])
        if abs(diag_norm) > 1.0e-16 and (off_diag_norm / diag_norm) <= _ALIGN_TOLERANCE:
            break
        for j in range(1, 4):
            for i in range(j):
                b = quad[i, j]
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
                    quad[i, j] = 0.0
                    for k in range(i):
                        atemp = c * quad[k, i] - s * quad[k, j]
                        quad[k, j] = s * quad[k, i] + c * quad[k, j]
                        quad[k, i] = atemp
                    for k in range(i + 1, j):
                        atemp = c * quad[i, k] - s * quad[k, j]
                        quad[k, j] = s * quad[i, k] + c * quad[k, j]
                        quad[i, k] = atemp
                    for k in range(j + 1, 4):
                        atemp = c * quad[i, k] - s * quad[j, k]
                        quad[j, k] = s * quad[i, k] + c * quad[j, k]
                        quad[i, k] = atemp
                    for k in range(4):
                        vtemp = c * vecs[k, i] - s * vecs[k, j]
                        vecs[k, j] = s * vecs[k, i] + c * vecs[k, j]
                        vecs[k, i] = vtemp
                    dtemp = c * c * vals[i] + s * s * vals[j] - 2.0 * c * s * b
                    vals[j] = s * s * vals[i] + c * c * vals[j] + 2.0 * c * s * b
                    vals[i] = dtemp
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
                dtemp = vecs[i, k]
                vecs[i, k] = vecs[i, j]
                vecs[i, j] = dtemp
    return vals, vecs


@njit(nogil=True, cache=True)
def _apply_transform_nb(xyz: np.ndarray, rot: np.ndarray, trans: np.ndarray) -> np.ndarray:
    n = xyz.shape[0]
    out = np.empty((n, 3), dtype=np.float64)
    r00, r01, r02 = rot[0, 0], rot[0, 1], rot[0, 2]
    r10, r11, r12 = rot[1, 0], rot[1, 1], rot[1, 2]
    r20, r21, r22 = rot[2, 0], rot[2, 1], rot[2, 2]
    t0, t1, t2 = trans[0], trans[1], trans[2]
    for i in range(n):
        x = xyz[i, 0]
        y = xyz[i, 1]
        z = xyz[i, 2]
        out[i, 0] = (r00 * x + r01 * y) + r02 * z + t0
        out[i, 1] = (r10 * x + r11 * y) + r12 * z + t1
        out[i, 2] = (r20 * x + r21 * y) + r22 * z + t2
    return out


@njit(nogil=True, cache=True)
def _alignment_transform_nb(
    ref_xyz: np.ndarray,
    prb_xyz: np.ndarray,
    sdm_r: np.ndarray,
    sdm_p: np.ndarray,
    n_sdm: int,
    ref_logp: np.ndarray,
    prb_logp: np.ndarray,
    reflect: bool,
    max_iters: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    w = np.empty(n_sdm, dtype=np.float64)
    w_min = 1.0e300
    for k in range(n_sdm):
        rv = ref_logp[sdm_r[k]]
        pv = prb_logp[sdm_p[k]]
        wk = 0.01 + abs(rv + pv) / (1.0 + abs(rv - pv))
        w[k] = wk
        if wk < w_min:
            w_min = wk
    wts_sum = 0.0
    rx_sum = 0.0
    ry_sum = 0.0
    rz_sum = 0.0
    px_sum = 0.0
    py_sum = 0.0
    pz_sum = 0.0
    rpt_lensq = 0.0
    ppt_lensq = 0.0
    c00 = 0.0
    c01 = 0.0
    c02 = 0.0
    c10 = 0.0
    c11 = 0.0
    c12 = 0.0
    c20 = 0.0
    c21 = 0.0
    c22 = 0.0
    for k in range(n_sdm):
        wk = w[k] / w_min
        ri = sdm_r[k]
        pi = sdm_p[k]
        rx, ry, rz = ref_xyz[ri, 0], ref_xyz[ri, 1], ref_xyz[ri, 2]
        px, py, pz = prb_xyz[pi, 0], prb_xyz[pi, 1], prb_xyz[pi, 2]
        wts_sum += wk
        rx_sum += rx * wk
        ry_sum += ry * wk
        rz_sum += rz * wk
        wpx = px * wk
        wpy = py * wk
        wpz = pz * wk
        px_sum += wpx
        py_sum += wpy
        pz_sum += wpz
        rpt_lensq += (rx * rx + ry * ry + rz * rz) * wk
        ppt_lensq += (px * px + py * py + pz * pz) * wk
        c00 += wpx * rx
        c01 += wpx * ry
        c02 += wpx * rz
        c10 += wpy * rx
        c11 += wpy * ry
        c12 += wpy * rz
        c20 += wpz * rx
        c21 += wpz * ry
        c22 += wpz * rz

    if reflect:
        rx_sum = -rx_sum
        ry_sum = -ry_sum
        rz_sum = -rz_sum
        c00 = -c00
        c01 = -c01
        c02 = -c02
        c10 = -c10
        c11 = -c11
        c12 = -c12
        c20 = -c20
        c21 = -c21
        c22 = -c22

    temp = px_sum / wts_sum
    px_rx = c00 - temp * rx_sum
    px_ry = c01 - temp * ry_sum
    px_rz = c02 - temp * rz_sum
    temp = py_sum / wts_sum
    py_rx = c10 - temp * rx_sum
    py_ry = c11 - temp * ry_sum
    py_rz = c12 - temp * rz_sum
    temp = pz_sum / wts_sum
    pz_rx = c20 - temp * rx_sum
    pz_ry = c21 - temp * ry_sum
    pz_rz = c22 - temp * rz_sum

    quad = np.zeros((4, 4), dtype=np.float64)
    quad[0, 0] = -2.0 * (px_rx + py_ry + pz_rz)
    quad[1, 1] = -2.0 * (px_rx - py_ry - pz_rz)
    quad[2, 2] = -2.0 * (py_ry - pz_rz - px_rx)
    quad[3, 3] = -2.0 * (pz_rz - px_rx - py_ry)
    v01 = 2.0 * (py_rz - pz_ry)
    v02 = 2.0 * (pz_rx - px_rz)
    v03 = 2.0 * (px_ry - py_rx)
    v12 = -2.0 * (px_ry + py_rx)
    v13 = -2.0 * (pz_rx + px_rz)
    v23 = -2.0 * (py_rz + pz_ry)
    quad[0, 1] = v01
    quad[1, 0] = v01
    quad[0, 2] = v02
    quad[2, 0] = v02
    quad[0, 3] = v03
    quad[3, 0] = v03
    quad[1, 2] = v12
    quad[2, 1] = v12
    quad[1, 3] = v13
    quad[3, 1] = v13
    quad[2, 3] = v23
    quad[3, 2] = v23

    eigen_vals, eigen_vecs = _jacobi_eigen_4x4(quad, max_iters)
    q0 = eigen_vecs[0, 0]
    q1 = eigen_vecs[1, 0]
    q2 = eigen_vecs[2, 0]
    q3 = eigen_vecs[3, 0]
    q00 = q0 * q0
    q11 = q1 * q1
    q22 = q2 * q2
    q33 = q3 * q3
    sum_sq = q00 + q11 + q22 + q33
    q01 = 2.0 * q0 * q1
    q02 = 2.0 * q0 * q2
    q03 = 2.0 * q0 * q3
    q12 = 2.0 * q1 * q2
    q13 = 2.0 * q1 * q3
    q23 = 2.0 * q2 * q3
    rot = np.empty((3, 3), dtype=np.float64)
    rot[0, 0] = (q00 + q11 - q22 - q33) / sum_sq
    rot[0, 1] = (q12 + q03) / sum_sq
    rot[0, 2] = (q13 - q02) / sum_sq
    rot[1, 0] = (q12 - q03) / sum_sq
    rot[1, 1] = (q00 - q11 + q22 - q33) / sum_sq
    rot[1, 2] = (q23 + q01) / sum_sq
    rot[2, 0] = (q13 + q02) / sum_sq
    rot[2, 1] = (q23 - q01) / sum_sq
    rot[2, 2] = (q00 - q11 - q22 + q33) / sum_sq
    if reflect:
        for a in range(3):
            for b in range(3):
                rot[a, b] = -rot[a, b]

    p_lensq = px_sum * px_sum + py_sum * py_sum + pz_sum * pz_sum
    r_lensq = rx_sum * rx_sum + ry_sum * ry_sum + rz_sum * rz_sum
    ssr = eigen_vals[0] - (p_lensq + r_lensq) / wts_sum + rpt_lensq + ppt_lensq
    if ssr < 0.0 and abs(ssr) < _ALIGN_TOLERANCE:
        ssr = 0.0
    if reflect:
        rx_sum = -rx_sum
        ry_sum = -ry_sum
        rz_sum = -rz_sum
    mp0 = (rot[0, 0] * px_sum + rot[0, 1] * py_sum) + rot[0, 2] * pz_sum
    mp1 = (rot[1, 0] * px_sum + rot[1, 1] * py_sum) + rot[1, 2] * pz_sum
    mp2 = (rot[2, 0] * px_sum + rot[2, 1] * py_sum) + rot[2, 2] * pz_sum
    trans = np.empty(3, dtype=np.float64)
    trans[0] = (rx_sum - mp0) / wts_sum
    trans[1] = (ry_sum - mp1) / wts_sum
    trans[2] = (rz_sum - mp2) / wts_sum
    return rot, trans, math.sqrt(ssr / float(n_sdm))


@njit(nogil=True, cache=True)
def _fill_from_dist_nb(
    threshold: float,
    ref_xyz: np.ndarray,
    work: np.ndarray,
    ref_heavy: np.ndarray,
    prb_heavy: np.ndarray,
    max_atom_r: int,
    max_atom_p: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    nr = ref_heavy.shape[0]
    npb = prb_heavy.shape[0]
    thr2 = threshold * threshold
    cap = nr * npb
    cand_sq = np.empty(cap, dtype=np.float64)
    cand_r = np.empty(cap, dtype=np.int64)
    cand_p = np.empty(cap, dtype=np.int64)
    cnt = 0
    for i in range(nr):
        ri = ref_heavy[i]
        rx, ry, rz = ref_xyz[ri, 0], ref_xyz[ri, 1], ref_xyz[ri, 2]
        for j in range(npb):
            pj = prb_heavy[j]
            dx = rx - work[pj, 0]
            dy = ry - work[pj, 1]
            dz = rz - work[pj, 2]
            sq = dx * dx + dy * dy + dz * dz
            if sq < thr2:
                cand_sq[cnt] = sq
                cand_r[cnt] = ri
                cand_p[cnt] = pj
                cnt += 1
    out_r = np.empty(nr if nr < npb else npb, dtype=np.int64)
    out_p = np.empty(nr if nr < npb else npb, dtype=np.int64)
    if cnt == 0:
        return out_r, out_p, 0
    # Sort indices by (cand_sq, cand_r, cand_p) using insertion sort (cnt is small, typically <= 150)
    idx = np.arange(cnt, dtype=np.int64)
    for m in range(1, cnt):
        key_idx = idx[m]
        ks = cand_sq[key_idx]
        kr = cand_r[key_idx]
        kp = cand_p[key_idx]
        pos = m - 1
        while pos >= 0:
            cur = idx[pos]
            cs = cand_sq[cur]
            if cs > ks or (cs == ks and (cand_r[cur] > kr or (cand_r[cur] == kr and cand_p[cur] > kp))):
                idx[pos + 1] = cur
                pos -= 1
            else:
                break
        idx[pos + 1] = key_idx
    ref_used = np.zeros(max_atom_r, dtype=np.uint8)
    prb_used = np.zeros(max_atom_p, dtype=np.uint8)
    n_out = 0
    for m in range(cnt):
        t = idx[m]
        a = cand_r[t]
        b = cand_p[t]
        if ref_used[a] != 0 or prb_used[b] != 0:
            break
        out_r[n_out] = a
        out_p[n_out] = b
        n_out += 1
        ref_used[a] = 1
        prb_used[b] = 1
    return out_r, out_p, n_out


@njit(nogil=True, cache=True)
def _score_alignment_nb(
    sdm_r: np.ndarray,
    sdm_p: np.ndarray,
    n_sdm: int,
    ref_xyz: np.ndarray,
    work: np.ndarray,
    ref_logp: np.ndarray,
    prb_logp: np.ndarray,
) -> float:
    score = 0.0
    for k in range(n_sdm):
        ri = sdm_r[k]
        pj = sdm_p[k]
        dx = ref_xyz[ri, 0] - work[pj, 0]
        dy = ref_xyz[ri, 1] - work[pj, 1]
        dz = ref_xyz[ri, 2] - work[pj, 2]
        sq = dx * dx + dy * dy + dz * dz
        logp_diff = abs(ref_logp[ri] - prb_logp[pj])
        logp_sum = abs(ref_logp[ri] + prb_logp[pj])
        score += (
            _O3_SCORING_FUNCTION_ALPHA
            + (1.0 + _O3_CRIPPEN_COEFF * logp_sum) / (1.0 + logp_diff)
        ) * math.exp(-_O3_SCORING_FUNCTION_BETA * sq)
    return score


@njit(nogil=True, cache=True)
def _fill_from_lap_nb(
    cost: np.ndarray,
    rowsol: np.ndarray,
    ref_heavy: np.ndarray,
    prb_heavy: np.ndarray,
    ref_xyz: np.ndarray,
    prb_xyz: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, int]:
    nr = ref_heavy.shape[0]
    ri_arr = np.empty(nr, dtype=np.int64)
    pj_arr = np.empty(nr, dtype=np.int64)
    costs = np.empty(nr, dtype=np.int64)
    n = 0
    for i in range(nr):
        j = rowsol[i]
        cij = cost[i, j]
        if cij >= _O3_DUMMY_COST:
            continue
        ri_arr[n] = ref_heavy[i]
        pj_arr[n] = prb_heavy[j]
        costs[n] = cij
        n += 1
    if n == 0:
        return ri_arr, pj_arr, 0
    scores = np.zeros(n, dtype=np.int64)
    for i in range(n):
        if costs[i] < 0:
            continue
        cnt = 0
        ra_i = ri_arr[i]
        pa_i = pj_arr[i]
        rx_i, ry_i, rz_i = ref_xyz[ra_i, 0], ref_xyz[ra_i, 1], ref_xyz[ra_i, 2]
        px_i, py_i, pz_i = prb_xyz[pa_i, 0], prb_xyz[pa_i, 1], prb_xyz[pa_i, 2]
        for j in range(n):
            if i == j:
                continue
            ra_j = ri_arr[j]
            pa_j = pj_arr[j]
            drx = rx_i - ref_xyz[ra_j, 0]
            dry = ry_i - ref_xyz[ra_j, 1]
            drz = rz_i - ref_xyz[ra_j, 2]
            dpx = px_i - prb_xyz[pa_j, 0]
            dpy = py_i - prb_xyz[pa_j, 1]
            dpz = pz_i - prb_xyz[pa_j, 2]
            dr = math.sqrt(drx * drx + dry * dry + drz * drz)
            dp = math.sqrt(dpx * dpx + dpy * dpy + dpz * dpz)
            if abs(dr - dp) > _O3_THRESHOLD_DIFF_DISTANCE:
                cnt += 1
        scores[i] = cnt
    # Sort by (scores[t], costs[t], ri_arr[t], pj_arr[t])
    order = np.arange(n, dtype=np.int64)
    for m in range(1, n):
        key = order[m]
        ks, kc, kr, kp = scores[key], costs[key], ri_arr[key], pj_arr[key]
        pos = m - 1
        while pos >= 0:
            cur = order[pos]
            if (
                scores[cur] > ks
                or (scores[cur] == ks and (
                    costs[cur] > kc
                    or (costs[cur] == kc and (
                        ri_arr[cur] > kr or (ri_arr[cur] == kr and pj_arr[cur] > kp)
                    ))
                ))
            ):
                order[pos + 1] = cur
                pos -= 1
            else:
                break
        order[pos + 1] = key
    out_r = np.empty(n, dtype=np.int64)
    out_p = np.empty(n, dtype=np.int64)
    for m in range(n):
        t = order[m]
        out_r[m] = ri_arr[t]
        out_p[m] = pj_arr[t]
    return out_r, out_p, n


@njit(nogil=True, cache=True)
def o3a_single_nb(
    coeff: int,
    work_in: np.ndarray,
    ref_xyz: np.ndarray,
    ref_hist: np.ndarray,
    prb_hist: np.ndarray,
    ref_logp: np.ndarray,
    prb_logp: np.ndarray,
    ref_heavy: np.ndarray,
    prb_heavy: np.ndarray,
    reflect: bool,
    max_iters: int,
) -> tuple[np.ndarray, np.ndarray, int, float, np.ndarray]:
    work = work_in.copy()
    nr = ref_heavy.shape[0]
    npb = prb_heavy.shape[0]
    ref_logp_h = np.empty(nr, dtype=np.float64)
    for i in range(nr):
        ref_logp_h[i] = ref_logp[ref_heavy[i]]
    prb_logp_h = np.empty(npb, dtype=np.float64)
    for j in range(npb):
        prb_logp_h[j] = prb_logp[prb_heavy[j]]

    cost = lap_cost_matrix_nb(ref_hist, ref_logp_h, prb_hist, prb_logp_h, coeff)
    rowsol = lap_min_cost_path_nb(cost)
    start_r, start_p, n_start = _fill_from_lap_nb(cost, rowsol, ref_heavy, prb_heavy, ref_xyz, work)

    max_sdm = nr if nr < npb else npb
    if n_start > max_sdm:
        max_sdm = n_start
    best_r0 = np.empty(max_sdm, dtype=np.int64)
    best_p0 = np.empty(max_sdm, dtype=np.int64)
    best_r1 = np.empty(max_sdm, dtype=np.int64)
    best_p1 = np.empty(max_sdm, dtype=np.int64)
    best_r2 = np.empty(max_sdm, dtype=np.int64)
    best_p2 = np.empty(max_sdm, dtype=np.int64)
    pairs0 = 0
    score0 = 0.0
    max_atom_r = ref_xyz.shape[0]
    max_atom_p = work.shape[0]

    for i in range(3, n_start):
        rot, trans, _ = _alignment_transform_nb(
            ref_xyz, work, start_r, start_p, i, ref_logp, prb_logp, reflect, max_iters,
        )
        work = _apply_transform_nb(work, rot, trans)
        pairs1 = 0
        score1 = 0.0
        for sdm_threshold_it in range(_O3_MAX_SDM_THRESHOLD_ITER):
            pairs2 = 0
            flag = True
            it = 0
            pairs_rmsd0 = 0.0
            sdm_threshold_dist = _O3_SDM_THRESHOLD_START + float(sdm_threshold_it) * _O3_SDM_THRESHOLD_STEP
            while flag and it < _O3_MAX_SDM_ITERATIONS:
                prog_r, prog_p, pairs3 = _fill_from_dist_nb(
                    sdm_threshold_dist, ref_xyz, work, ref_heavy, prb_heavy, max_atom_r, max_atom_p,
                )
                if pairs3 < 3:
                    break
                rot, trans, pairs_rmsd1 = _alignment_transform_nb(
                    ref_xyz, work, prog_r, prog_p, pairs3, ref_logp, prb_logp, reflect, max_iters,
                )
                flag = (pairs3 > pairs2) or (
                    (pairs3 == pairs2) and ((it == 0) or ((pairs_rmsd0 - pairs_rmsd1) > _O3_RMSD_THRESHOLD))
                )
                if flag:
                    pairs2 = pairs3
                    pairs_rmsd0 = pairs_rmsd1
                    for m in range(pairs3):
                        best_r2[m] = prog_r[m]
                        best_p2[m] = prog_p[m]
                    work = _apply_transform_nb(work, rot, trans)
                it += 1
            score2 = (
                _score_alignment_nb(best_r2, best_p2, pairs2, ref_xyz, work, ref_logp, prb_logp)
                if pairs2 >= 3
                else 0.0
            )
            if (score2 - score1) > _O3_SCORE_THRESHOLD:
                pairs1 = pairs2
                score1 = score2
                for m in range(pairs2):
                    best_r1[m] = best_r2[m]
                    best_p1[m] = best_p2[m]
        if (score1 - score0) > _O3_SCORE_THRESHOLD:
            pairs0 = pairs1
            score0 = score1
            for m in range(pairs1):
                best_r0[m] = best_r1[m]
                best_p0[m] = best_p1[m]

    if pairs0 < 3 and n_start >= 3:
        pairs0 = n_start
        for m in range(n_start):
            best_r0[m] = start_r[m]
            best_p0[m] = start_p[m]
        score0 = _score_alignment_nb(start_r, start_p, n_start, ref_xyz, work, ref_logp, prb_logp)
    if pairs0 >= 3:
        return best_r0[:pairs0], best_p0[:pairs0], pairs0, score0, work
    return best_r0[:0], best_p0[:0], 0, 0.0, work


# ----------------------------------------------------------------------------------------------
# PubChem Shape Overlay kernels
# ----------------------------------------------------------------------------------------------


@njit(nogil=True, cache=True)
def _exp_approx_scalar(x: float) -> float:
    y = 1.0 + _EXP_C * x
    y = y * y
    y = y * y
    y = y * y
    y = y * y
    y = y * y
    y = y * y
    y = y * y
    y = y * y
    y = y * y
    y = y * y
    return y


@njit(nogil=True, cache=True)
def _quat_to_mat_nb(q: np.ndarray, m: np.ndarray) -> None:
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
    m[0] = sqw + sqx - sqy - sqz
    m[1] = 2.0 * (qxqy - qwqz)
    m[2] = 2.0 * (qxqz + qwqy)
    m[3] = 2.0 * (qxqy + qwqz)
    m[4] = sqw - sqx + sqy - sqz
    m[5] = 2.0 * (qyqz - qwqx)
    m[6] = 2.0 * (qxqz - qwqy)
    m[7] = 2.0 * (qyqz + qwqx)
    m[8] = sqw - sqx - sqy + sqz
    m[9] = q[4]
    m[10] = q[5]
    m[11] = q[6]


@njit(nogil=True, cache=True)
def _mat_to_quat_nb(m: np.ndarray, q: np.ndarray) -> None:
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
    q[0] = qw * s
    q[1] = qx * s
    q[2] = qy * s
    q[3] = qz * s
    q[4] = m[9]
    q[5] = m[10]
    q[6] = m[11]


@njit(nogil=True, cache=True)
def _combine_nb(t1: np.ndarray, t2: np.ndarray, out: np.ndarray) -> None:
    out[0] = t1[0] * t2[0] + t1[1] * t2[3] + t1[2] * t2[6]
    out[1] = t1[0] * t2[1] + t1[1] * t2[4] + t1[2] * t2[7]
    out[2] = t1[0] * t2[2] + t1[1] * t2[5] + t1[2] * t2[8]
    out[3] = t1[3] * t2[0] + t1[4] * t2[3] + t1[5] * t2[6]
    out[4] = t1[3] * t2[1] + t1[4] * t2[4] + t1[5] * t2[7]
    out[5] = t1[3] * t2[2] + t1[4] * t2[5] + t1[5] * t2[8]
    out[6] = t1[6] * t2[0] + t1[7] * t2[3] + t1[8] * t2[6]
    out[7] = t1[6] * t2[1] + t1[7] * t2[4] + t1[8] * t2[7]
    out[8] = t1[6] * t2[2] + t1[7] * t2[5] + t1[8] * t2[8]
    out[9] = t1[0] * t2[9] + t1[1] * t2[10] + t1[2] * t2[11] + t1[9]
    out[10] = t1[3] * t2[9] + t1[4] * t2[10] + t1[5] * t2[11] + t1[10]
    out[11] = t1[6] * t2[9] + t1[7] * t2[10] + t1[8] * t2[11] + t1[11]


@njit(nogil=True, cache=True)
def _shape_overlap_nb(
    rx: np.ndarray,
    ry: np.ndarray,
    rz: np.ndarray,
    ox: np.ndarray,
    oy: np.ndarray,
    oz: np.ndarray,
    a_ak: np.ndarray,
    a_oe: np.ndarray,
    deriv0: np.ndarray,
    m: np.ndarray,
    need_grad: bool,
    g_out: np.ndarray,
) -> float:
    n_fit = ox.shape[0]
    n_ref = rx.shape[0]
    s0 = 0.0
    g0 = 0.0
    g1 = 0.0
    g2 = 0.0
    g3 = 0.0
    g4 = 0.0
    g5 = 0.0
    g6 = 0.0
    m0, m1, m2 = m[0], m[1], m[2]
    m3, m4, m5 = m[3], m[4], m[5]
    m6, m7, m8 = m[6], m[7], m[8]
    m9, m10, m11 = m[9], m[10], m[11]
    for i in range(n_fit):
        oxi = ox[i]
        oyi = oy[i]
        ozi = oz[i]
        xi = (m9 + m0 * oxi) + m1 * oyi + m2 * ozi
        yi = (m10 + m3 * oxi) + m4 * oyi + m5 * ozi
        zi = (m11 + m6 * oxi) + m7 * oyi + m8 * ozi
        xp2 = xi + xi
        yp2 = yi + yi
        zp2 = zi + zi
        for j in range(n_ref):
            xd = rx[j] - xi
            yd = ry[j] - yi
            zd = rz[j] - zi
            d2 = xd * xd + yd * yd + zd * zd
            if d2 < _D2_CUTOFF:
                e = _exp_approx_scalar((-d2) * a_ak[i, j])
                s0 += a_oe[i, j] * e
                if need_grad:
                    f = deriv0[i, j] * e
                    xd *= f
                    yd *= f
                    zd *= f
                    g0 += xd * xp2
                    g0 += yd * yp2
                    g0 += zd * zp2
                    g1 += -(yd * zp2)
                    g1 += zd * yp2
                    g2 += xd * zp2
                    g2 += -(zd * xp2)
                    g3 += -(xd * yp2)
                    g3 += yd * xp2
                    g4 += xd
                    g5 += yd
                    g6 += zd
    if need_grad:
        g_out[0] = g0
        g_out[1] = g1
        g_out[2] = g2
        g_out[3] = g3
        g_out[4] = g4
        g_out[5] = g5
        g_out[6] = g6
    return s0


@njit(nogil=True, cache=True)
def _feature_overlap_nb(
    fx_all: np.ndarray,
    fy_all: np.ndarray,
    fz_all: np.ndarray,
    pi: np.ndarray,
    crx: np.ndarray,
    cry: np.ndarray,
    crz: np.ndarray,
    c_a_ak: np.ndarray,
    c_a_oe: np.ndarray,
    m: np.ndarray,
) -> float:
    n = pi.shape[0]
    if n == 0:
        return 0.0
    m0, m1, m2 = m[0], m[1], m[2]
    m3, m4, m5 = m[3], m[4], m[5]
    m6, m7, m8 = m[6], m[7], m[8]
    m9, m10, m11 = m[9], m[10], m[11]
    total = 0.0
    for k in range(n):
        idx = pi[k]
        oxi = fx_all[idx]
        oyi = fy_all[idx]
        ozi = fz_all[idx]
        xi = (m9 + m0 * oxi) + m1 * oyi + m2 * ozi
        yi = (m10 + m3 * oxi) + m4 * oyi + m5 * ozi
        zi = (m11 + m6 * oxi) + m7 * oyi + m8 * ozi
        xd = xi - crx[k]
        yd = yi - cry[k]
        zd = zi - crz[k]
        d2 = xd * xd + yd * yd + zd * zd
        if d2 < _D2_CUTOFF:
            total += c_a_oe[k] * _exp_approx_scalar((-d2) * c_a_ak[k])
    return total


@njit(nogil=True, cache=True)
def _signbit_nb(x: float) -> bool:
    return math.copysign(1.0, x) < 0.0


@njit(nogil=True, cache=True)
def _fdiv_nb(a: float, b: float) -> float:
    if b != 0.0:
        return a / b
    if a == 0.0:
        return math.nan
    return math.copysign(math.inf, a) if not _signbit_nb(b) else math.copysign(math.inf, -a)


@njit(nogil=True, cache=True)
def _fmax_nb(a: float, b: float) -> float:
    if math.isnan(a):
        return b
    if math.isnan(b):
        return a
    return a if a > b else b


@njit(nogil=True, cache=True)
def _bracket_step_nb(
    k: int,
    g: np.ndarray,
    og: np.ndarray,
    q: np.ndarray,
    oq: np.ndarray,
    size: float,
) -> float:
    step = _fdiv_nb((q[k] * abs(og[k])) + (oq[k] * abs(g[k])), abs(og[k]) + abs(g[k])) - q[k]
    new_step = size * g[k]
    if abs(step) > abs(new_step):
        step *= abs(_fdiv_nb(new_step, step))
    return step


@njit(nogil=True, cache=True)
def neighbor_conformers_nb(
    rx: np.ndarray,
    ry: np.ndarray,
    rz: np.ndarray,
    ox: np.ndarray,
    oy: np.ndarray,
    oz: np.ndarray,
    a_ak: np.ndarray,
    a_oe: np.ndarray,
    deriv0: np.ndarray,
    fx_all: np.ndarray,
    fy_all: np.ndarray,
    fz_all: np.ndarray,
    pi: np.ndarray,
    crx: np.ndarray,
    cry: np.ndarray,
    crz: np.ndarray,
    c_a_ak: np.ndarray,
    c_a_oe: np.ndarray,
    qmatrix_typed: np.ndarray,
    matrix_typed: np.ndarray,
    pqmatrix_typed: np.ndarray,
    pmatrix_typed: np.ndarray,
    is_qrat_nonzero: bool,
    ref_sov: float,
    ref_sof: float,
    fit_sov: float,
    fit_sof: float,
    consider_colors: bool,
    max_preiters: int,
    max_postiters: int,
    opt_param: float,
) -> tuple[np.ndarray, float, float]:
    st_sum_sov = ref_sov + fit_sov
    ct_sum_sov = ref_sof + fit_sof
    npose = 16 if is_qrat_nonzero else 4

    best_qom_pose = np.zeros((npose, 7), dtype=np.float64)
    best_mom_pose = np.zeros((npose, 12), dtype=np.float64)
    g_tmp = np.zeros(7, dtype=np.float64)
    m_tmp = np.zeros(12, dtype=np.float64)

    for ibest in range(npose):
        if is_qrat_nonzero:
            for k in range(7):
                best_qom_pose[ibest, k] = qmatrix_typed[ibest, k]
            for k in range(12):
                best_mom_pose[ibest, k] = matrix_typed[ibest, k]
            continue
        m_loc = 0
        f_best = -1.0
        for m_loc_ in range(7):
            st_tot = _shape_overlap_nb(
                rx, ry, rz, ox, oy, oz, a_ak, a_oe, deriv0, pmatrix_typed[ibest, m_loc_], False, g_tmp,
            )
            fst = 0.0
            if st_sum_sov > 0.0 and st_sum_sov > st_tot:
                fst = st_tot / (st_sum_sov - st_tot)
            fct = 0.0
            if consider_colors and ct_sum_sov > 0.0:
                _quat_to_mat_nb(pqmatrix_typed[ibest, m_loc_], m_tmp)
                ct_tot = _feature_overlap_nb(fx_all, fy_all, fz_all, pi, crx, cry, crz, c_a_ak, c_a_oe, m_tmp)
                if ct_sum_sov > ct_tot:
                    fct = ct_tot / (ct_sum_sov - ct_tot)
            f_ = opt_param * (fst - fct) + fct if consider_colors else fst
            if f_ > f_best:
                m_loc = m_loc_
                f_best = f_
        for k in range(7):
            best_qom_pose[ibest, k] = pqmatrix_typed[ibest, m_loc, k]
        for k in range(12):
            best_mom_pose[ibest, k] = pmatrix_typed[ibest, m_loc, k]

    max_quaternion_step = 0.075
    max_translation_step = 0.500
    min_quaternion_step = 0.0002
    min_translation_step = 0.0020
    min_volume_overlap = 0.0020

    old_quattrans_pose = np.zeros((npose, 7), dtype=np.float64)
    old_gradient_pose = np.zeros((npose, 7), dtype=np.float64)
    qstep_size_pose = np.full(npose, -0.0010, dtype=np.float64)
    tstep_size_pose = np.full(npose, -0.0100, dtype=np.float64)
    allowed_pose = np.ones(npose, dtype=np.uint8)
    st_tot_pose = np.zeros(npose, dtype=np.float64)
    fcomb_best_pose = np.zeros(npose, dtype=np.float64)

    for ibest in range(npose):
        st_tot_pose[ibest] = _shape_overlap_nb(
            rx, ry, rz, ox, oy, oz, a_ak, a_oe, deriv0, best_mom_pose[ibest], True, old_gradient_pose[ibest],
        )

    nbr_st = 0.0
    nbr_ct = 0.0
    nbr_comb_prelim = 0.0
    nbr_comb = 0.0
    best_qom = np.zeros(7, dtype=np.float64)
    best_qom[0] = 1.0

    g = np.zeros(7, dtype=np.float64)
    step = np.zeros(7, dtype=np.float64)
    qc = np.zeros(7, dtype=np.float64)
    tm1 = np.zeros(12, dtype=np.float64)
    tm2 = np.zeros(12, dtype=np.float64)
    mc = np.zeros(12, dtype=np.float64)

    for icycle in range(2):
        for ibest in range(npose):
            for k in range(7):
                g[k] = old_gradient_pose[ibest, k]
            qstep_size = qstep_size_pose[ibest]
            tstep_size = tstep_size_pose[ibest]
            old_gradient = old_gradient_pose[ibest]
            old_quattrans = old_quattrans_pose[ibest]
            st_tot = st_tot_pose[ibest]
            qom = best_qom_pose[ibest]

            if icycle == 1 and fcomb_best_pose[ibest] <= 0.7 * nbr_comb_prelim:
                allowed_pose[ibest] = 0
            if allowed_pose[ibest] == 0:
                continue

            if icycle == 0:
                start_iter = 0
                end_iter = max_preiters
            else:
                start_iter = max_preiters
                end_iter = max_preiters + max_postiters

            for k in range(7):
                step[k] = 0.0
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
                        if _signbit_nb(g[k]) != _signbit_nb(old_gradient[k]):
                            step[k] = _bracket_step_nb(k, g, old_gradient, qom, old_quattrans, size)
                        else:
                            step[k] = size * g[k]

                old_overlap = st_tot
                for k in range(7):
                    old_quattrans[k] = qom[k]
                    old_gradient[k] = g[k]

                line_iter = 0
                for k in range(7):
                    qc[k] = qom[k]
                while not converged:
                    mtstep = _fmax_nb(_fmax_nb(abs(step[4]), abs(step[5])), abs(step[6]))
                    if mtstep > max_translation_step:
                        tscale = max_translation_step / mtstep
                        for k in range(4, 7):
                            if abs(step[k]) > max_translation_step:
                                step[k] *= tscale
                    mqstep = _fmax_nb(_fmax_nb(abs(step[1]), abs(step[2])), abs(step[3]))
                    if mqstep > max_quaternion_step:
                        qscale = max_quaternion_step / mqstep
                        for k in range(1, 4):
                            if abs(step[k]) > max_quaternion_step:
                                step[k] *= qscale

                    if min_quaternion_step > mqstep and min_translation_step > mtstep:
                        st_tot = 0.0
                        converged = True
                        break

                    quat_squared = step[1] * step[1] + step[2] * step[2] + step[3] * step[3]
                    step[0] = math.sqrt(1.0 - quat_squared)
                    _quat_to_mat_nb(qom, tm1)
                    _quat_to_mat_nb(step, tm2)
                    _combine_nb(tm2, tm1, mc)
                    _mat_to_quat_nb(mc, qc)
                    st_tot = _shape_overlap_nb(
                        rx, ry, rz, ox, oy, oz, a_ak, a_oe, deriv0, mc, True, g,
                    )

                    if st_tot > old_overlap:
                        for k in range(7):
                            qom[k] = qc[k]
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
                        for k in range(7):
                            qom[k] = qc[k]
                        break
                    else:
                        for k in range(1, 7):
                            if k < 4:
                                fac1, fac2, fac3 = 0.1, 0.001, 0.0005
                            else:
                                fac1, fac2, fac3 = 0.5, 0.01, 0.005
                            if _signbit_nb(g[k]) != _signbit_nb(old_gradient[k]):
                                step[k] = _bracket_step_nb(k, g, old_gradient, qc, old_quattrans, qstep_size)
                            elif 1.0 > abs(g[k]):
                                step[k] = qstep_size * g[k]
                            elif abs(g[k]) > abs(old_gradient[k]):
                                step[k] += qstep_size * g[k]
                            else:
                                delta = g[k] * _fdiv_nb(step[k], old_gradient[k] - g[k])
                                if abs(delta) > abs(step[k] * fac1) and abs(delta) > fac2:
                                    delta *= fac3 / abs(delta)
                                step[k] += delta
                    for k in range(7):
                        qom[k] = old_quattrans[k]
                    line_iter += 1

                if converged or min_volume_overlap > (st_tot - old_overlap):
                    if old_overlap > st_tot:
                        st_tot = old_overlap
                        for k in range(7):
                            qom[k] = old_quattrans[k]
                    break

            st_tot_pose[ibest] = st_tot
            qstep_size_pose[ibest] = qstep_size
            tstep_size_pose[ibest] = tstep_size

            fst = 0.0
            if st_sum_sov > 0.0 and st_sum_sov > st_tot:
                fst = st_tot / (st_sum_sov - st_tot)
            fct = 0.0
            if consider_colors and ct_sum_sov > 0.0:
                _quat_to_mat_nb(qom, m_tmp)
                ct_tot = _feature_overlap_nb(fx_all, fy_all, fz_all, pi, crx, cry, crz, c_a_ak, c_a_oe, m_tmp)
                if ct_sum_sov > ct_tot:
                    fct = ct_tot / (ct_sum_sov - ct_tot)
            fcomb = opt_param * (fst - fct) + fct if consider_colors else fst
            if fcomb_best_pose[ibest] < fcomb:
                fcomb_best_pose[ibest] = fcomb
            if icycle == 0:
                if nbr_comb_prelim < fcomb:
                    nbr_comb_prelim = fcomb
            elif nbr_comb < fcomb:
                for k in range(7):
                    best_qom[k] = qom[k]
                nbr_st = fst
                nbr_ct = fct
                nbr_comb = fcomb

    mat64 = np.zeros(12, dtype=np.float64)
    _quat_to_mat_nb(best_qom, mat64)
    return mat64.astype(np.float32), nbr_st, nbr_ct


# ----------------------------------------------------------------------------------------------
# Exact 2-bit ShapeProtrudeDist (zero 3D grid allocation!) & FeatMap kernels
# ----------------------------------------------------------------------------------------------


@njit(nogil=True, cache=True)
def encode_shape_nb(
    num_x: int,
    num_y: int,
    num_z: int,
    off_x: float,
    off_y: float,
    off_z: float,
    spacing: float,
    centers: np.ndarray,
    radii: np.ndarray,
    step_size: float,
    max_layers: int,
    bits_per_val: int,
) -> np.ndarray:
    grid = np.zeros((num_z, num_y, num_x), dtype=np.uint8)
    n_atoms = centers.shape[0]
    if n_atoms == 0:
        return grid
    max_val = (1 << bits_per_val) - 1
    n_layers = max_val
    val_step = 1
    if max_layers > 0 and max_layers <= n_layers:
        n_layers = max_layers
        val_step = (max_val + 1) // n_layers
    g_step = step_size / spacing

    for a in range(n_atoms):
        gx = (centers[a, 0] - off_x) / spacing
        gy = (centers[a, 1] - off_y) / spacing
        gz = (centers[a, 2] - off_z) / spacing
        px = math.floor(gx + 0.5)
        py = math.floor(gy + 0.5)
        pz = math.floor(gz + 0.5)
        if px < 0.0 or px >= num_x or py < 0.0 or py >= num_y or pz < 0.0 or pz >= num_z:
            continue
        bg_rad = radii[a] / spacing
        g_radius = bg_rad + n_layers * g_step
        g_rad2 = g_radius * g_radius
        bg_rad2 = bg_rad * bg_rad

        xmin = int(math.ceil(gx - g_radius))
        xmax = int(math.floor(gx + g_radius))
        ymin = int(math.ceil(gy - g_radius))
        ymax = int(math.floor(gy + g_radius))
        zmin = int(math.ceil(gz - g_radius))
        zmax = int(math.floor(gz + g_radius))
        if xmin < 0:
            xmin = 0
        if ymin < 0:
            ymin = 0
        if zmin < 0:
            zmin = 0
        if xmax >= num_x:
            xmax = num_x - 1
        if ymax >= num_y:
            ymax = num_y - 1
        if zmax >= num_z:
            zmax = num_z - 1

        for k in range(zmin, zmax + 1):
            dz = float(k) - gz
            dz2 = dz * dz
            for j in range(ymin, ymax + 1):
                dy = float(j) - gy
                dy2z2 = dy * dy + dz2
                if dy2z2 >= g_rad2:
                    continue
                for i in range(xmin, xmax + 1):
                    dx = float(i) - gx
                    d2 = dx * dx + dy2z2
                    if d2 >= g_rad2:
                        continue
                    if d2 < bg_rad2:
                        val = max_val
                    else:
                        vc = int(math.floor((math.sqrt(d2) - bg_rad) / g_step + 1.0)) * val_step
                        val = max_val - vc if vc < max_val else 0
                    if val > grid[k, j, i]:
                        grid[k, j, i] = val
    return grid


@njit(nogil=True, cache=True)
def shape_protrude_counts_nb(
    num_x: int,
    num_y: int,
    num_z: int,
    off_x: float,
    off_y: float,
    off_z: float,
    spacing: float,
    c1: np.ndarray,
    r1: np.ndarray,
    c2: np.ndarray,
    r2: np.ndarray,
    step_size: float,
    max_layers: int,
    bits_per_val: int,
) -> tuple[int, int, int]:
    """Exact ``(totv1, totv2, tot_l1)`` on the union grid."""
    g1 = encode_shape_nb(num_x, num_y, num_z, off_x, off_y, off_z, spacing, c1, r1, step_size, max_layers, bits_per_val)
    g2 = encode_shape_nb(num_x, num_y, num_z, off_x, off_y, off_z, spacing, c2, r2, step_size, max_layers, bits_per_val)
    totv1 = np.int64(0)
    totv2 = np.int64(0)
    tot_l1 = np.int64(0)
    for k in range(num_z):
        for j in range(num_y):
            for i in range(num_x):
                v1 = np.int64(g1[k, j, i])
                v2 = np.int64(g2[k, j, i])
                totv1 += v1
                totv2 += v2
                d = v1 - v2
                tot_l1 += d if d >= 0 else -d
    return int(totv1), int(totv2), int(tot_l1)


@njit(nogil=True, cache=True)
def feature_map_score_nb(
    p1: np.ndarray,
    f1: np.ndarray,
    p2: np.ndarray,
    f2: np.ndarray,
) -> float:
    n1 = f1.shape[0]
    n2 = f2.shape[0]
    denom = n1 if n1 < n2 else n2
    if denom == 0:
        return 0.0
    total = 0.0
    for o in range(n2):
        f2o = f2[o]
        p2x, p2y, p2z = p2[o, 0], p2[o, 1], p2[o, 2]
        acc = 0.0
        for s in range(n1):
            if f1[s] != f2o:
                continue
            dx = p1[s, 0] - p2x
            dy = p1[s, 1] - p2y
            dz = p1[s, 2] - p2z
            d2 = dx * dx + dy * dy + dz * dz
            if d2 > _FEATMAP_RADIUS2:
                continue
            acc += math.exp(-d2 / _FEATMAP_WIDTH)
        total += acc
    return total / float(denom)
