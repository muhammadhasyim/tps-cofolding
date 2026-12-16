# SPDX-License-Identifier: MIT AND BSD-3-Clause
# This file is a port of RDKit's rdShapeHelpers (ShapeProtrudeDist) and its canonical transform.
# RDKit: Copyright (c) 2006-2015, Rational Discovery LLC, Greg Landrum, and Julie Penzotti and others. All rights
# reserved. Redistributed under the BSD 3-Clause License; the full notice and licence are in
# LICENSES/RDKit-BSD-3-Clause.txt at the root of the repository. The remainder of this file is MIT (LICENSE).
"""``rdShapeHelpers.ShapeProtrudeDist`` ported exactly: canonical frame, union box, 2-bit grids, integer overlap.

Sources: ``Code/GraphMol/ShapeHelpers/ShapeUtils.cpp`` (``computeConfBox``, ``computeUnionBox``,
``createShapeGrids``, ``protrudeDistance``), ``ShapeEncoder.cpp`` (``EncodeShape``),
``Code/Geometry/UniformGrid3D.cpp`` (``initGrid``, ``getGridPointIndex``, ``setSphereOccupancy``),
``Code/Geometry/GridUtils.cpp`` (``protrudeDistance``) and ``Code/DataStructs/DiscreteValueVect.cpp``
(``getTotalVal``, ``computeL1Norm``).

The two conformers are placed in the canonical frame of the first (:mod:`.canonical_frame`), boxed
with 2.5 A padding over *all* atoms, and rasterised on one shared grid whose point ``(i, j, k)`` sits
at ``offset + spacing * (i, j, k)``. ``setSphereOccupancy`` gives each grid point inside an atom's
scaled vdW sphere the value 3 and the points of the three 0.25 A shells outside it 2, 1, 0; a point
keeps the largest value any atom assigns it, so the atom order is irrelevant. The protrusion is
``(V1 - (V1 + V2 - L1) // 2) / V1`` on the integer grid sums, which is why the port must reproduce
every grid value, not just approximate the shapes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from .canonical_frame import compute_canonical_transform, transform_points
from ._numba_kernels import HAS_NUMBA, encode_shape_nb, shape_protrude_counts_nb

__all__ = [
    "GridGeometry",
    "conf_box",
    "union_box",
    "grid_shape",
    "encode_shape",
    "encode_grids",
    "grid_protrude_distance",
    "shape_protrude_dist",
]

#: ``DiscreteValueVect::TWOBITVALUE``: two bits per grid point, values 0..3.
TWOBIT_BITS_PER_VAL = 2


def _as_f64(x: Any) -> np.ndarray:
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=np.float64)


def _as_int(x: Any) -> np.ndarray:
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=np.int64)


@dataclass(frozen=True)
class GridGeometry:
    """``UniformGrid3D`` parameters shared by both grids, plus the frame both conformers were moved into."""

    offset: np.ndarray  # (3,) ``d_offSet``: the union box's lower-left corner
    spacing: float
    num: tuple[int, int, int]  # (numX, numY, numZ)
    rot: np.ndarray  # (3, 3) canonical transform of conformer 1
    trans: np.ndarray  # (3,)

    @property
    def shape(self) -> tuple[int, int, int]:
        """Array shape ``(numZ, numY, numX)``: flat index ``k*numX*numY + j*numX + i`` is ``grid[k, j, i]``."""
        return self.num[2], self.num[1], self.num[0]


def conf_box(xyz: Any, padding: float = 2.5) -> tuple[np.ndarray, np.ndarray]:
    """``MolShapes::computeConfBox`` over every atom (hydrogens included): ``(leftBottom, rightTop)``."""
    p = _as_f64(xyz).reshape(-1, 3)
    lo = np.full(3, 1.0e8)
    hi = np.full(3, -1.0e8)
    if p.shape[0]:
        lo = np.minimum(lo, p.min(axis=0))
        hi = np.maximum(hi, p.max(axis=0))
    return lo - padding, hi + padding


def union_box(lb1: np.ndarray, rt1: np.ndarray, lb2: np.ndarray, rt2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``MolShapes::computeUnionBox``."""
    return np.minimum(lb1, lb2), np.maximum(rt1, rt2)


def grid_shape(dims: Any, spacing: float) -> tuple[int, int, int]:
    """``UniformGrid3D::initGrid``: ``(numX, numY, numZ) = floor(dim / spacing + 0.5)``."""
    d = _as_f64(dims).reshape(3)
    return tuple(int(math.floor(float(v) / spacing + 0.5)) for v in d)  # type: ignore[return-value]


def encode_shape(
    num: tuple[int, int, int],
    offset: Any,
    spacing: float,
    centers: Any,
    radii: Any,
    step_size: float = 0.25,
    max_layers: int = -1,
    bits_per_val: int = TWOBIT_BITS_PER_VAL,
) -> np.ndarray:
    """``UniformGrid3D::setSphereOccupancy(center, radius, stepSize, maxNumLayers)`` for every sphere.

    ``centers`` are already in grid (transformed) coordinates and ``radii`` already scaled
    (``vdwScale * Rvdw``). Returns the ``(numZ, numY, numX)`` grid of ``uint8`` values. Spheres whose
    centre rounds to a point outside the grid are skipped (``ignoreOutOfBound = true``). All atoms
    are rasterised at once on per-atom cubes that cover exactly the C++ loop ranges
    ``[ceil(g - gRadius), floor(g + gRadius)]`` clipped to the grid, with the same ``d2`` summation
    order and the same truncating cast; the per-point maximum over atoms is the ``val > oval`` rule.
    """
    num_x, num_y, num_z = (int(v) for v in num)
    c = _as_f64(centers).reshape(-1, 3)
    r = _as_f64(radii).reshape(-1)
    off = _as_f64(offset).reshape(3)
    if HAS_NUMBA:
        return encode_shape_nb(
            num_x,
            num_y,
            num_z,
            float(off[0]),
            float(off[1]),
            float(off[2]),
            float(spacing),
            np.ascontiguousarray(c, dtype=np.float64),
            np.ascontiguousarray(r, dtype=np.float64),
            float(step_size),
            int(max_layers),
            int(bits_per_val),
        )
    grid = np.zeros(num_z * num_y * num_x, dtype=np.uint8)
    if c.shape[0] == 0:
        return grid.reshape(num_z, num_y, num_x)

    max_val = (1 << bits_per_val) - 1
    n_layers = max_val
    val_step = 1
    if max_layers > 0 and max_layers <= n_layers:
        n_layers = max_layers
        val_step = (max_val + 1) // n_layers

    # getGridPointIndex(center): (center - offset) / spacing rounded to the nearest point, in bounds.
    g = (c - off) / spacing
    pt = np.floor(g + 0.5)
    inside = (pt[:, 0] >= 0) & (pt[:, 0] < num_x) & (pt[:, 1] >= 0) & (pt[:, 1] < num_y) & (pt[:, 2] >= 0) & (pt[:, 2] < num_z)
    g = g[inside]
    r = r[inside]
    if g.shape[0] == 0:
        return grid.reshape(num_z, num_y, num_x)

    bg_rad = r / spacing
    g_step = step_size / spacing
    g_radius = bg_rad + n_layers * g_step
    g_rad2 = g_radius * g_radius
    bg_rad2 = bg_rad * bg_rad

    lo = np.ceil(g - g_radius[:, None])  # xmin, ymin, zmin per atom
    hi = np.floor(g + g_radius[:, None])  # xmax, ymax, zmax
    lo = np.maximum(lo, 0.0)
    hi = np.minimum(hi, np.array([num_x - 1, num_y - 1, num_z - 1], dtype=np.float64))
    extent = np.maximum((hi - lo + 1.0).max(axis=0), 0.0).astype(np.int64)
    if (extent <= 0).any():
        return grid.reshape(num_z, num_y, num_x)

    def axis_points(ax: int) -> tuple[np.ndarray, np.ndarray]:
        pts = lo[:, ax : ax + 1] + np.arange(extent[ax], dtype=np.float64)[None, :]  # (A, E) integer-valued
        return pts, pts <= hi[:, ax : ax + 1]

    xs, x_ok = axis_points(0)
    ys, y_ok = axis_points(1)
    zs, z_ok = axis_points(2)

    dz = zs - g[:, 2:3]
    dz2 = dz * dz
    dy = ys - g[:, 1:2]
    dy2z2 = (dy * dy)[:, None, :] + dz2[:, :, None]  # (A, Kz, Ky): dy * dy + dz2
    dx = xs - g[:, 0:1]
    d2 = (dx * dx)[:, None, None, :] + dy2z2[:, :, :, None]  # (A, Kz, Ky, Kx): dx * dx + dy2z2

    gr2 = g_rad2[:, None, None, None]
    ok = z_ok[:, :, None, None] & y_ok[:, None, :, None] & x_ok[:, None, None, :]
    ok &= (dy2z2 < gr2[:, :, :, 0])[:, :, :, None]
    ok &= d2 < gr2
    core = d2 < bg_rad2[:, None, None, None]

    d = np.sqrt(d2)
    val_change = np.floor((d - bg_rad[:, None, None, None]) / g_step + 1.0)
    val_change = np.where(ok & ~core, val_change, 0.0).astype(np.int64) * val_step
    val = np.where(val_change < max_val, max_val - val_change, 0)
    val = np.where(core, max_val, val)
    val = np.where(ok, val, 0)

    flat = (
        zs.astype(np.int64)[:, :, None, None] * (num_x * num_y)
        + ys.astype(np.int64)[:, None, :, None] * num_x
        + xs.astype(np.int64)[:, None, None, :]
    )
    for v in range(1, max_val + 1):  # increasing, so the largest value an atom assigns wins
        sel = flat[val == v]
        if sel.size:
            grid[sel] = v
    return grid.reshape(num_z, num_y, num_x)


def encode_grids(
    xyz1: Any,
    z1: Any,
    xyz2: Any,
    z2: Any,
    *,
    rvdw1: Any,
    rvdw2: Any,
    grid_spacing: float = 0.5,
    vdw_scale: float = 0.8,
    step_size: float = 0.25,
    max_layers: int = -1,
    ignore_hs: bool = True,
    padding: float = 2.5,
) -> tuple[np.ndarray, np.ndarray, GridGeometry]:
    """``createShapeGrids`` + ``EncodeShape`` for both conformers: ``(grid1, grid2, geometry)``.

    The canonical transform is that of conformer 1 with ``computeCanonicalTransform``'s own defaults
    (centroid, unnormalised covariance, hydrogens ignored) whatever ``ignore_hs`` says; the box uses
    all atoms; ``ignore_hs`` only drops hydrogens from the rasterisation. ``rvdw`` are the
    ``PeriodicTable::getRvdw`` radii (``MolStatic.rdkit_rvdw``), scaled here by ``vdw_scale``.
    """
    p1 = _as_f64(xyz1).reshape(-1, 3)
    p2 = _as_f64(xyz2).reshape(-1, 3)
    a1 = _as_int(z1).reshape(-1)
    a2 = _as_int(z2).reshape(-1)
    r1 = _as_f64(rvdw1).reshape(-1)
    r2 = _as_f64(rvdw2).reshape(-1)

    rot, trans = compute_canonical_transform(p1, a1)
    t1 = transform_points(rot, trans, p1)
    t2 = transform_points(rot, trans, p2)

    lb1, rt1 = conf_box(t1, padding)
    lb2, rt2 = conf_box(t2, padding)
    lb, rt = union_box(lb1, rt1, lb2, rt2)
    dims = rt - lb
    num = grid_shape(dims, grid_spacing)
    geom = GridGeometry(offset=lb, spacing=float(grid_spacing), num=num, rot=rot, trans=trans)

    keep1 = (a1 != 1) if ignore_hs else np.ones(a1.shape[0], dtype=bool)
    keep2 = (a2 != 1) if ignore_hs else np.ones(a2.shape[0], dtype=bool)
    g1 = encode_shape(num, lb, grid_spacing, t1[keep1], vdw_scale * r1[keep1], step_size, max_layers)
    g2 = encode_shape(num, lb, grid_spacing, t2[keep2], vdw_scale * r2[keep2], step_size, max_layers)
    return g1, g2, geom


def grid_protrude_distance(grid1: np.ndarray, grid2: np.ndarray) -> float:
    """``RDGeom::protrudeDistance(grid1, grid2)``: ``(V1 - (V1 + V2 - L1) // 2) / V1`` in unsigned integers."""
    v1 = np.asarray(grid1, dtype=np.int64)
    v2 = np.asarray(grid2, dtype=np.int64)
    totv1 = int(v1.sum())
    totv2 = int(v2.sum())
    tot_protrude = int(np.abs(v1 - v2).sum())
    intersect = (totv1 + totv2 - tot_protrude) // 2
    if totv1 == 0:
        return math.nan  # (0.0 - 0) / 0.0 in C++
    return (1.0 * totv1 - intersect) / (1.0 * totv1)


def shape_protrude_dist(
    xyz1: Any,
    z1: Any,
    xyz2: Any,
    z2: Any,
    *,
    rvdw1: Any,
    rvdw2: Any,
    grid_spacing: float = 0.5,
    vdw_scale: float = 0.8,
    step_size: float = 0.25,
    max_layers: int = -1,
    ignore_hs: bool = True,
    allow_reordering: bool = False,
    padding: float = 2.5,
    canonical1: tuple[np.ndarray, np.ndarray] | None = None,
) -> float:
    """``rdShapeHelpers.ShapeProtrudeDist(mol1, mol2, ...)`` on coordinates ``(n, 3)`` in RDKit atom order.

    ``allow_reordering`` swaps the grids when conformer 2 has the smaller total occupancy (RDKit's
    default is ``True``; the paper passes ``False``). Note RDKit's molecule overload assigns
    ``gridSpacing = 0.5`` whatever is passed; the default here is that value.
    """
    if HAS_NUMBA:
        p1 = _as_f64(xyz1).reshape(-1, 3)
        p2 = _as_f64(xyz2).reshape(-1, 3)
        a1 = _as_int(z1).reshape(-1)
        a2 = _as_int(z2).reshape(-1)
        r1 = _as_f64(rvdw1).reshape(-1)
        r2 = _as_f64(rvdw2).reshape(-1)
        rot, trans = canonical1 if canonical1 is not None else compute_canonical_transform(p1, a1)
        t1 = transform_points(rot, trans, p1)
        t2 = transform_points(rot, trans, p2)
        lb1, rt1 = conf_box(t1, padding)
        lb2, rt2 = conf_box(t2, padding)
        lb, rt = union_box(lb1, rt1, lb2, rt2)
        num = grid_shape(rt - lb, grid_spacing)
        keep1 = (a1 != 1) if ignore_hs else np.ones(a1.shape[0], dtype=bool)
        keep2 = (a2 != 1) if ignore_hs else np.ones(a2.shape[0], dtype=bool)
        totv1, totv2, tot_l1 = shape_protrude_counts_nb(
            int(num[0]),
            int(num[1]),
            int(num[2]),
            float(lb[0]),
            float(lb[1]),
            float(lb[2]),
            float(grid_spacing),
            np.ascontiguousarray(t1[keep1], dtype=np.float64),
            np.ascontiguousarray(vdw_scale * r1[keep1], dtype=np.float64),
            np.ascontiguousarray(t2[keep2], dtype=np.float64),
            np.ascontiguousarray(vdw_scale * r2[keep2], dtype=np.float64),
            float(step_size),
            int(max_layers),
            TWOBIT_BITS_PER_VAL,
        )
        denom = min(totv1, totv2) if allow_reordering else totv1
        if denom == 0:
            return math.nan
        intersect = (totv1 + totv2 - tot_l1) // 2
        return (1.0 * denom - intersect) / (1.0 * denom)
    g1, g2, _ = encode_grids(
        xyz1,
        z1,
        xyz2,
        z2,
        rvdw1=rvdw1,
        rvdw2=rvdw2,
        grid_spacing=grid_spacing,
        vdw_scale=vdw_scale,
        step_size=step_size,
        max_layers=max_layers,
        ignore_hs=ignore_hs,
        padding=padding,
    )
    if allow_reordering and int(g2.sum()) < int(g1.sum()):
        return grid_protrude_distance(g2, g1)
    return grid_protrude_distance(g1, g2)
