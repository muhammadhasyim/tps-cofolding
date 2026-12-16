# SPDX-License-Identifier: MIT AND BSD-3-Clause
# This file contains a Triton GPU port of RDKit's rdShapeHelpers / UniformGrid3D::setSphereOccupancy (ShapeProtrudeDist).
# RDKit: Copyright (c) 2006-2015, Rational Discovery LLC, Greg Landrum, and Julie Penzotti and others. All rights
# reserved. Redistributed under the BSD 3-Clause License; the full notice and licence are in
# LICENSES/RDKit-BSD-3-Clause.txt at the root of the repository. The remainder of this file is MIT (LICENSE).
"""Bit-exact Triton GPU kernel for batched ``rdShapeHelpers.ShapeProtrudeDist``.

Evaluates the exact 2-bit sphere occupancy (RDKit ``UniformGrid3D::setSphereOccupancy``)
in float64 directly in registers per voxel and reduces ``(totv1, totv2, tot_l1)`` without
allocating any 3-D voxel grids in GPU global memory.
"""

from __future__ import annotations

import math

import numpy as np
import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:  # pragma: no cover - CPU-only fallback
    HAS_TRITON = False


if HAS_TRITON:

    @triton.jit
    def _shape_protrude_counts_kernel(
        # Per-pair grid geometry: (P,)
        num_x_ptr,
        num_y_ptr,
        num_z_ptr,
        # Per-pair pre-scaled atom grid coords & radii:
        # g1_ptr: (P, MAX_A1, 3) float64, bg1_ptr: (P, MAX_A1) float64, n1_ptr: (P,) int32
        g1_ptr,
        bg1_ptr,
        n1_ptr,
        g2_ptr,
        bg2_ptr,
        n2_ptr,
        # Output counts: (P, 3) int32 -> [totv1, totv2, tot_l1]
        out_ptr,
        # Constants
        g_step: tl.constexpr,
        max_val: tl.constexpr,
        n_layers: tl.constexpr,
        val_step: tl.constexpr,
        MAX_A1: tl.constexpr,
        MAX_A2: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        p = tl.program_id(0)
        tile = tl.program_id(1)

        nx = tl.load(num_x_ptr + p)
        ny = tl.load(num_y_ptr + p)
        nz = tl.load(num_z_ptr + p)
        nvox = nx * ny * nz

        vidx = tile * BLOCK_V + tl.arange(0, BLOCK_V)
        in_vox = vidx < nvox
        if tl.sum(in_vox.to(tl.int32)) == 0:
            return

        # Flat index k*(nx*ny) + j*nx + i
        nxy = nx * ny
        k_i = vidx // nxy
        rem = vidx - k_i * nxy
        j_i = rem // nx
        i_i = rem - j_i * nx

        fx = i_i.to(tl.float64)
        fy = j_i.to(tl.float64)
        fz = k_i.to(tl.float64)

        layer_pad = float(n_layers) * float(g_step)

        # Molecule 1 max occupancy per voxel
        v1 = tl.zeros((BLOCK_V,), dtype=tl.int32)
        n1 = tl.load(n1_ptr + p)
        base_g1 = p * MAX_A1 * 3
        base_bg1 = p * MAX_A1
        for a in range(MAX_A1):
            if a < n1:
                gx = tl.load(g1_ptr + base_g1 + a * 3 + 0)
                gy = tl.load(g1_ptr + base_g1 + a * 3 + 1)
                gz = tl.load(g1_ptr + base_g1 + a * 3 + 2)
                bg = tl.load(bg1_ptr + base_bg1 + a)
                gr = bg + layer_pad
                gr2 = gr * gr
                bg2 = bg * bg

                dz = fz - gz
                dy = fy - gy
                dy2z2 = dy * dy + dz * dz
                dx = fx - gx
                d2 = dx * dx + dy2z2

                ok = in_vox & (dy2z2 < gr2) & (d2 < gr2)
                core = d2 < bg2
                # Safe sqrt on non-negative d2
                d = tl.sqrt(tl.where(ok & (~core), d2, 0.0))
                vc = tl.floor((d - bg) / g_step + 1.0).to(tl.int32) * val_step
                shell = tl.where(vc < max_val, max_val - vc, 0)
                val = tl.where(core, max_val, shell)
                val = tl.where(ok, val, 0)
                v1 = tl.maximum(v1, val)

        # Molecule 2 max occupancy per voxel
        v2 = tl.zeros((BLOCK_V,), dtype=tl.int32)
        n2 = tl.load(n2_ptr + p)
        base_g2 = p * MAX_A2 * 3
        base_bg2 = p * MAX_A2
        for b in range(MAX_A2):
            if b < n2:
                gx = tl.load(g2_ptr + base_g2 + b * 3 + 0)
                gy = tl.load(g2_ptr + base_g2 + b * 3 + 1)
                gz = tl.load(g2_ptr + base_g2 + b * 3 + 2)
                bg = tl.load(bg2_ptr + base_bg2 + b)
                gr = bg + layer_pad
                gr2 = gr * gr
                bg2 = bg * bg

                dz = fz - gz
                dy = fy - gy
                dy2z2 = dy * dy + dz * dz
                dx = fx - gx
                d2 = dx * dx + dy2z2

                ok = in_vox & (dy2z2 < gr2) & (d2 < gr2)
                core = d2 < bg2
                d = tl.sqrt(tl.where(ok & (~core), d2, 0.0))
                vc = tl.floor((d - bg) / g_step + 1.0).to(tl.int32) * val_step
                shell = tl.where(vc < max_val, max_val - vc, 0)
                val = tl.where(core, max_val, shell)
                val = tl.where(ok, val, 0)
                v2 = tl.maximum(v2, val)

        s1 = tl.sum(tl.where(in_vox, v1, 0))
        s2 = tl.sum(tl.where(in_vox, v2, 0))
        sl1 = tl.sum(tl.where(in_vox, tl.abs(v1 - v2), 0))
        tl.atomic_add(out_ptr + p * 3 + 0, s1)
        tl.atomic_add(out_ptr + p * 3 + 1, s2)
        tl.atomic_add(out_ptr + p * 3 + 2, sl1)


def shape_protrude_counts_triton(
    nums: np.ndarray,
    offsets: np.ndarray,
    centers1_list: list[np.ndarray],
    radii1_list: list[np.ndarray],
    centers2_list: list[np.ndarray],
    radii2_list: list[np.ndarray],
    *,
    spacing: float = 0.5,
    step_size: float = 0.25,
    max_layers: int = -1,
    bits_per_val: int = 2,
    device: torch.device | str = "cuda",
) -> np.ndarray:
    """Batched exact ``(totv1, totv2, tot_l1)`` counts on CUDA via Triton.

    Returns ``(P, 3)`` int64 numpy array matching ``shape_protrude_counts_nb`` bit-for-bit.
    """
    if not HAS_TRITON:
        raise RuntimeError("Triton is not installed")
    dev = torch.device(device)
    if dev.type != "cuda":
        raise ValueError(f"Triton kernel requires CUDA device, got {dev}")
    p_count = int(nums.shape[0])
    if p_count == 0:
        return np.zeros((0, 3), dtype=np.int64)

    max_val = (1 << bits_per_val) - 1
    n_layers = max_val
    val_step = 1
    if max_layers > 0 and max_layers <= n_layers:
        n_layers = max_layers
        val_step = (max_val + 1) // n_layers
    g_step = float(step_size) / float(spacing)

    # Filter atoms whose rounded center falls inside the grid (ignoreOutOfBound=True),
    # matching UniformGrid3D::setSphereOccupancy exactly.
    f_g1: list[np.ndarray] = []
    f_bg1: list[np.ndarray] = []
    f_g2: list[np.ndarray] = []
    f_bg2: list[np.ndarray] = []
    for p in range(p_count):
        nx, ny, nz = int(nums[p, 0]), int(nums[p, 1]), int(nums[p, 2])
        off = offsets[p]
        for c_arr, r_arr, dst_g, dst_bg in (
            (centers1_list[p], radii1_list[p], f_g1, f_bg1),
            (centers2_list[p], radii2_list[p], f_g2, f_bg2),
        ):
            g = (np.asarray(c_arr, dtype=np.float64) - off[None, :]) / float(spacing)
            pt = np.floor(g + 0.5)
            inside = (
                (pt[:, 0] >= 0) & (pt[:, 0] < nx)
                & (pt[:, 1] >= 0) & (pt[:, 1] < ny)
                & (pt[:, 2] >= 0) & (pt[:, 2] < nz)
            )
            dst_g.append(g[inside])
            dst_bg.append(np.asarray(r_arr, dtype=np.float64)[inside] / float(spacing))

    max_a1 = max(1, max(a.shape[0] for a in f_g1))
    max_a2 = max(1, max(a.shape[0] for a in f_g2))
    g1_pad = np.zeros((p_count, max_a1, 3), dtype=np.float64)
    bg1_pad = np.zeros((p_count, max_a1), dtype=np.float64)
    n1_arr = np.zeros(p_count, dtype=np.int32)
    g2_pad = np.zeros((p_count, max_a2, 3), dtype=np.float64)
    bg2_pad = np.zeros((p_count, max_a2), dtype=np.float64)
    n2_arr = np.zeros(p_count, dtype=np.int32)
    for p in range(p_count):
        n1 = f_g1[p].shape[0]
        n2 = f_g2[p].shape[0]
        n1_arr[p] = n1
        n2_arr[p] = n2
        if n1:
            g1_pad[p, :n1] = f_g1[p]
            bg1_pad[p, :n1] = f_bg1[p]
        if n2:
            g2_pad[p, :n2] = f_g2[p]
            bg2_pad[p, :n2] = f_bg2[p]

    num_x_t = torch.as_tensor(nums[:, 0].astype(np.int32), device=dev)
    num_y_t = torch.as_tensor(nums[:, 1].astype(np.int32), device=dev)
    num_z_t = torch.as_tensor(nums[:, 2].astype(np.int32), device=dev)
    g1_t = torch.as_tensor(g1_pad, device=dev)
    bg1_t = torch.as_tensor(bg1_pad, device=dev)
    n1_t = torch.as_tensor(n1_arr, device=dev)
    g2_t = torch.as_tensor(g2_pad, device=dev)
    bg2_t = torch.as_tensor(bg2_pad, device=dev)
    n2_t = torch.as_tensor(n2_arr, device=dev)
    out_t = torch.zeros((p_count, 3), dtype=torch.int32, device=dev)

    max_nvox = int(np.max(nums[:, 0] * nums[:, 1] * nums[:, 2]))
    block_v = 256
    grid = (p_count, (max_nvox + block_v - 1) // block_v)
    _shape_protrude_counts_kernel[grid](
        num_x_t,
        num_y_t,
        num_z_t,
        g1_t,
        bg1_t,
        n1_t,
        g2_t,
        bg2_t,
        n2_t,
        out_t,
        g_step=g_step,
        max_val=max_val,
        n_layers=n_layers,
        val_step=val_step,
        MAX_A1=max_a1,
        MAX_A2=max_a2,
        BLOCK_V=block_v,
    )
    return out_t.cpu().numpy().astype(np.int64)


def protrude_distances_from_counts(counts: np.ndarray, *, allow_reordering: bool = False) -> np.ndarray:
    """Exact ``RDGeom::protrudeDistance`` from ``(P, 3)`` ``(totv1, totv2, tot_l1)`` counts."""
    totv1 = counts[:, 0].astype(np.int64)
    totv2 = counts[:, 1].astype(np.int64)
    tot_l1 = counts[:, 2].astype(np.int64)
    intersect = (totv1 + totv2 - tot_l1) // 2
    denom = np.minimum(totv1, totv2) if allow_reordering else totv1
    out = np.full(counts.shape[0], math.nan, dtype=np.float64)
    nz = denom > 0
    out[nz] = (denom[nz].astype(np.float64) - intersect[nz].astype(np.float64)) / denom[nz].astype(np.float64)
    return out
