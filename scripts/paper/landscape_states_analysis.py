"""States (true minima), flat land and transition states (curvature-checked saddles on the minimum -ln p path) of the
model's landscape, on the pooled surface of every sampling method. Used by ``landscape_states``.

Surface. Every cell of a target estimates the same density p(x, y) on the CV plane. On one full-extent grid (NB x NB,
from the least to the greatest 1e-5 / 1 - 1e-5 quantile of any cell, padded), each cell gives its self-normalised
weighted histogram smoothed by a Gaussian of SIGMA bins, and the effective number of samples under the kernel,
n_eff = (sum_i w_i k_i)^2 / sum_i w_i^2 k_i^2 with k normalised to 1 at its centre (computed exactly with the kernel
of width SIGMA / sqrt 2 for the squared weights). The pooled log-density is the n_eff-weighted mean of the cells'
log-densities.

i.i.d. precedence. Biased cells read -ln p 10-20 too high in rare regions wherever they overlap i.i.d. draws (e.g.
chignolin's flat land), so near any i.i.d. sample (i.i.d. n_eff >= IID_MIN) a biased cell is pooled only where it was
tested and passed: the i.i.d. cell holds at least IID_VERIFY there, the biased cell at least METHOD_ESS, and they agree
(within IID_Z standard errors or IID_DELTA). Elsewhere the biased cells pool among themselves. The surface therefore
splits into two layers analysed separately: *i.i.d.-supported* and *biased only* (heights in the second are not
comparable with the first, and no string crosses between them).

Uncertainty. The error of F in a bin is the larger of 1 / sqrt(n_eff) and the standard deviation over N_BOOT bootstrap
surfaces (independent draws for i.i.d., blocks of rounds for biased cells, which carries their autocorrelation);
half the range of the methods' own values is the method spread. Bins whose combined uncertainty exceeds MAX_UNC, that
fewer than half of the bootstrap surfaces cover, or (with several cells) that a single biased method alone sees are
left out (the PI's rule: too uncertain regions are ignored).

States. A supported bin lower than its eight neighbours anywhere on the surface (a bin at a layer boundary with a lower
neighbour in the other layer is a cut slope, not a minimum), refined by Newton's method on a cubic spline of F to a
stationary point whose spline and finite-difference Hessians are both positive definite; kept if the lowest level at
which it connects to a deeper minimum is at least max(MERGE, 3 err) above it, it holds MIN_STATE_ESS effective samples,
and a hollow is still there in PERSIST of the bootstrap surfaces. Heights are spline values at the refined points.

Paths. Neighbouring states share a watershed boundary; the least-cost valley route between their minima through their
two basins starts a zero-temperature string with its ends held at the minima. A string that leaves the layer's support
or passes through a third basin is not used (the path goes through that basin). Along F(s), every local maximum with
1-D topographic prominence of at least max(PROM, 2 err) is a candidate; it is a transition state if Newton's method
finds a stationary point within 2 bins, inside the support, with exactly one negative Hessian eigenvalue, its
eigenvector along the path (|cos| >= ALIGN), its curvature significant (|lambda| SIGMA^2 / 2 >= CURV_Z err), the
finite-difference Hessian of the grid agreeing (same signs, each eigenvalue within a factor FD_RATIO), and the maximum
still standing PROM above its sides in PERSIST of the bootstrap surfaces. Duplicate saddles (two edges, same refined
point) are kept once. Local minima of F(s) that are not states are reported as intermediates (robust or not); a run of
at least FLAT_LEN bins within FLAT_BAND is a plateau. Nothing else is marked.
"""
from __future__ import annotations

import heapq
import json

import numpy as np

from scripts.paper.landscape_states import OUT, log

NB = 120
SIGMA = 2.0  # bins
MIN_ESS = 5.0
METHOD_ESS = 3.0
MAX_UNC = 2.0
IID_MIN = 0.5
IID_VERIFY = 5.0
IID_Z = 3.0
IID_DELTA = 0.5
MIN_STATE_ESS = 5.0
MERGE = 1.0
PROM = 1.0
ALIGN = 0.7
CURV_Z = 2.0
FD_RATIO = 2.0
FLAT_BAND = 0.5
FLAT_LEN = 6.0  # bins of arc length
N_BOOT = 20
BOOT_SEED = 7
N_BLOCKS = 20
PERSIST = 0.8
R_STATE = 3
R_TS = 3
PAD = 0.03
WALL_SLOPE = 1.0
EXTENT_Q = 1e-5
CORE_ZOOM = 4.0  # the core view is at most this many times finer than the full grid on each axis
STEPS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


# ---------------------------------------------------------------------------------------------------- data
def load_cells(t: str) -> list[dict]:
    from scripts.progress_report import paper_target_panels as ptp

    cells = []
    for p in sorted((OUT / "cells").glob(f"{t}__*.npz")):
        if p.with_name(p.stem + "_nofreeze.npz").exists():
            continue  # use the matched occupancy-freeze-off rerun
        z = np.load(p, allow_pickle=False)
        names = [str(n) for n in z["names"]]
        cx, cy = str(z["cv_x"]), str(z["cv_y"])
        ix, iy = names.index(cx), names.index(cy)
        lw = z["lw"]
        ok = np.isfinite(lw)
        w = np.exp(lw[ok] - lw[ok].max())
        xy = np.column_stack([z["cv"][ok, ix] * ptp.sc(cx), z["cv"][ok, iy] * ptp.sc(cy)]).astype(np.float64)
        cells.append({"method": p.stem.split("__", 1)[1], "xy": xy, "w": w / w.sum(), "cv_x": cx, "cv_y": cy,
                      "n": int(ok.sum()), "ess": float(1.0 / np.sum((w / w.sum()) ** 2)),
                      "estimator": json.loads(str(z["estimator"])), "step": z["step"][ok]})
    return cells


def extent(cells: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    lo = np.min([np.quantile(c["xy"], EXTENT_Q, axis=0) for c in cells], axis=0)
    hi = np.max([np.quantile(c["xy"], 1.0 - EXTENT_Q, axis=0) for c in cells], axis=0)
    pad = PAD * (hi - lo)
    return lo - pad, hi + pad


def core_extent(cells: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """The core view (the progress page's default view): from the least weighted 0.2 % to the greatest weighted 99.8 %
    quantile of any cell, padded by 8 %, so narrow basins of the bulk get the grid's full resolution."""
    def wq(x, w, q):
        o = np.argsort(x)
        return float(x[o][min(np.searchsorted(np.cumsum(w[o]), q * w.sum()), len(x) - 1)])

    lo = np.min([[wq(c["xy"][:, k], c["w"], 0.002) for k in range(2)] for c in cells], axis=0)
    hi = np.max([[wq(c["xy"][:, k], c["w"], 0.998) for k in range(2)] for c in cells], axis=0)
    pad = 0.08 * (hi - lo)
    lo, hi = lo - pad, hi + pad
    # at most CORE_ZOOM times finer than the full grid on each axis: a thinner view (8A3A's RMSD: 0.4 of 6 A) would cut
    # its few thousand effective samples into bins too sparse to hold a connected surface
    flo, fhi = extent(cells)
    need = (fhi - flo) / CORE_ZOOM
    grow = np.maximum(need - (hi - lo), 0.0) / 2
    lo, hi = np.maximum(lo - grow, flo), np.minimum(hi + grow, fhi)
    return lo, hi


def resample(c: dict, rng: np.random.Generator) -> dict:
    n = len(c["w"])
    if c["method"] == "iid":
        idx = rng.integers(0, n, n)
    else:
        edges = np.quantile(c["step"], np.linspace(0, 1, N_BLOCKS + 1))
        blk = np.clip(np.searchsorted(edges, c["step"], side="right") - 1, 0, N_BLOCKS - 1)
        members = [np.flatnonzero(blk == k) for k in range(N_BLOCKS)]
        idx = np.concatenate([members[k] for k in rng.integers(0, N_BLOCKS, N_BLOCKS)])
    w = c["w"][idx]
    return {**c, "xy": c["xy"][idx], "w": w / w.sum(), "step": c["step"][idx]}


# ---------------------------------------------------------------------------------------------------- surface
def raw_surface(cells: list[dict], lohi) -> dict:
    """Pooled -ln p (unshifted) with the i.i.d. precedence rule, per-bin n_eff, method spread and per-method values."""
    from scipy.ndimage import gaussian_filter

    lo, hi = lohi
    xe, ye = np.linspace(lo[0], hi[0], NB + 1), np.linspace(lo[1], hi[1], NB + 1)
    area = (xe[1] - xe[0]) * (ye[1] - ye[0])
    per = {}
    for c in cells:
        # n_eff is scale free, so the weights are taken relative to the largest: reweighted weights span hundreds of
        # orders of magnitude, and w^2 of the normalised ones underflows where w does not (n_eff then came out ~1e27)
        wr = c["w"] / c["w"].max()
        h, _, _ = np.histogram2d(c["xy"][:, 0], c["xy"][:, 1], bins=[xe, ye], weights=c["w"])
        hr, _, _ = np.histogram2d(c["xy"][:, 0], c["xy"][:, 1], bins=[xe, ye], weights=wr)
        h2, _, _ = np.histogram2d(c["xy"][:, 0], c["xy"][:, 1], bins=[xe, ye], weights=wr ** 2)
        n, _, _ = np.histogram2d(c["xy"][:, 0], c["xy"][:, 1], bins=[xe, ye])
        hs = gaussian_filter(h, SIGMA, mode="constant")
        num = gaussian_filter(hr, SIGMA, mode="constant") * 2.0 * np.pi * SIGMA ** 2  # sum_i w_i k_i, k = 1 at the centre
        den = gaussian_filter(h2, SIGMA / np.sqrt(2.0), mode="constant") * np.pi * SIGMA ** 2  # sum_i w_i^2 k_i^2
        cnt = gaussian_filter(n, SIGMA, mode="constant") * 2.0 * np.pi * SIGMA ** 2  # sum_i k_i: n_eff cannot exceed it
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            ess = np.where(den > 1e-280, num ** 2 / den, 0.0)
            per[c["method"]] = {"lnp": np.where(hs > 0, np.log(hs / area), np.nan),
                                "ess": np.clip(np.nan_to_num(ess, posinf=0.0), 0.0, cnt)}
    excluded = {}
    iid_ok = (per["iid"]["ess"] >= IID_MIN) if "iid" in per else np.zeros((NB, NB), dtype=bool)
    if "iid" in per:
        gi = per["iid"]
        for m, g in per.items():
            if m == "iid":
                continue
            tested = iid_ok & (gi["ess"] >= IID_VERIFY) & (g["ess"] >= METHOD_ESS) & np.isfinite(g["lnp"]) & np.isfinite(gi["lnp"])
            with np.errstate(divide="ignore", invalid="ignore"):
                dl = np.abs(g["lnp"] - gi["lnp"])
                z = dl / np.sqrt(1.0 / np.maximum(g["ess"], 1e-12) + 1.0 / np.maximum(gi["ess"], 1e-12))
            passed = tested & ((z <= IID_Z) | (dl <= IID_DELTA))
            drop = iid_ok & ~passed
            excluded[m] = float((drop & (g["ess"] > 0)).sum())
            g["ess"] = np.where(drop, 0.0, g["ess"])
    num, den = np.zeros((NB, NB)), np.zeros((NB, NB))
    for g in per.values():
        ok = np.isfinite(g["lnp"]) & (g["ess"] > 0)
        num[ok] += g["ess"][ok] * g["lnp"][ok]
        den[ok] += g["ess"][ok]
    with np.errstate(divide="ignore", invalid="ignore"):
        F = -num / den
    stack = np.array([np.where(g["ess"] >= METHOD_ESS, -g["lnp"], np.nan) for g in per.values()])
    n_meth = np.sum(np.isfinite(stack), axis=0)
    with np.errstate(all="ignore"):
        spread = np.where(n_meth >= 2, 0.5 * (np.nanmax(stack, axis=0) - np.nanmin(stack, axis=0)), 0.0)
    return {"F": F, "ess": den, "iid_ok": iid_ok, "n_meth": n_meth, "spread": spread, "xe": xe, "ye": ye,
            "per": per, "excluded": excluded}


def surface(cells: list[dict], lohi, reps: list[np.ndarray] | None) -> dict:
    """The analysed surface: raw pooled F, bootstrap error, the support rule, zero at the lowest supported bin."""
    R = raw_surface(cells, lohi)
    F0, ess = R["F"], R["ess"]
    sup0 = ((ess >= MIN_ESS) | R["iid_ok"]) & np.isfinite(F0)
    ref = np.unravel_index(np.nanargmin(np.where(sup0, F0, np.nan)), F0.shape)
    err = 1.0 / np.sqrt(np.maximum(ess, 1e-12))
    cover = np.ones((NB, NB))
    if reps:
        A = np.array([r - r[ref] for r in reps])  # each copy with the same zero (the original deepest bin)
        cover = np.mean(np.isfinite(A), axis=0)
        with np.errstate(all="ignore"):
            sd = np.nanstd(A, axis=0)
        err = np.where(np.isfinite(sd) & (cover >= 0.5), np.maximum(err, sd), err)
    unc = np.hypot(err, R["spread"])
    sup = sup0 & (unc <= MAX_UNC) & (cover >= 0.5)
    if len(cells) > 1:
        sup &= (R["n_meth"] >= 2) | R["iid_ok"]
    shift = np.nanmin(np.where(sup, F0, np.nan))
    F = np.where(sup, F0 - shift, np.nan)
    per_method = {m: np.where(g["ess"] >= MIN_ESS, -g["lnp"] - shift, np.nan) for m, g in R["per"].items()}
    return {"F": F, "ess": ess, "sup": sup, "err": np.where(sup, err, np.nan), "spread": np.where(sup, R["spread"], np.nan),
            "iid_ok": R["iid_ok"], "xe": R["xe"], "ye": R["ye"], "per_method": per_method, "excluded": R["excluded"],
            "dropped_uncertain": float((sup0 & ~sup).sum() / max(sup0.sum(), 1))}


def bootstrap(cells: list[dict], lohi) -> list[np.ndarray]:
    """N_BOOT copies of the raw pooled F (unshifted; NaN where a copy has no support)."""
    rng = np.random.default_rng(BOOT_SEED)
    out = []
    for _ in range(N_BOOT):
        Rb = raw_surface([resample(c, rng) for c in cells], lohi)
        supb = ((Rb["ess"] >= MIN_ESS) | Rb["iid_ok"]) & np.isfinite(Rb["F"])
        out.append(np.where(supb, Rb["F"], np.nan))
    return out


def to_cv(S: dict, u) -> list[float]:
    dx, dy = S["xe"][1] - S["xe"][0], S["ye"][1] - S["ye"][0]
    return [float(S["xe"][0] + (u[0] + 0.5) * dx), float(S["ye"][0] + (u[1] + 0.5) * dy)]


def to_u(S: dict, xy) -> np.ndarray:
    dx, dy = S["xe"][1] - S["xe"][0], S["ye"][1] - S["ye"][0]
    return np.array([(xy[0] - S["xe"][0]) / dx - 0.5, (xy[1] - S["ye"][0]) / dy - 0.5])


# ---------------------------------------------------------------------------------------------------- spline field
class Field:
    """Cubic spline of F in bin coordinates; outside the support the nearest supported value plus WALL_SLOPE per bin
    (continuous at the boundary, so the spline does not overshoot into false hollows)."""

    def __init__(self, F: np.ndarray, sup: np.ndarray):
        from scipy.interpolate import RectBivariateSpline
        from scipy.ndimage import distance_transform_edt

        self.F, self.sup = F, sup
        d, (ii, jj) = distance_transform_edt(~sup, return_indices=True)
        wall = np.where(sup, F, F[ii, jj] + WALL_SLOPE * d)
        idx = np.arange(NB, dtype=float)
        self.spl = RectBivariateSpline(idx, idx, wall)

    def f(self, p) -> float:
        return float(self.spl.ev(p[0], p[1]))

    def grad(self, p) -> np.ndarray:
        return np.array([self.spl.ev(p[0], p[1], dx=1), self.spl.ev(p[0], p[1], dy=1)], dtype=float)

    def hess(self, p) -> np.ndarray:
        a, b, c = (float(self.spl.ev(p[0], p[1], dx=2)), float(self.spl.ev(p[0], p[1], dx=1, dy=1)),
                   float(self.spl.ev(p[0], p[1], dy=2)))
        return np.array([[a, b], [b, c]])

    def supported(self, p, margin: int = 1) -> bool:
        i, j = int(round(p[0])), int(round(p[1]))
        if not (0 <= i < NB and 0 <= j < NB):
            return False
        return bool(self.sup[max(i - margin, 0):i + margin + 1, max(j - margin, 0):j + margin + 1].all())

    def newton(self, p0, iters: int = 80, tol: float = 1e-4) -> tuple[np.ndarray, bool]:
        p = np.array(p0, dtype=float)
        for _ in range(iters):
            g, H = self.grad(p), self.hess(p)
            try:
                step = -np.linalg.solve(H, g)
            except np.linalg.LinAlgError:
                return p, False
            n = float(np.hypot(*step))
            if n > 0.5:
                step *= 0.5 / n
            p = p + step
            if not (0 <= p[0] <= NB - 1 and 0 <= p[1] <= NB - 1):
                return p, False
            if n < tol:
                return p, True
        return p, bool(np.hypot(*self.grad(p)) < 1e-3)


def fd_hessian(F: np.ndarray, p) -> np.ndarray:
    """Central finite-difference Hessian of the grid (bilinear, one-bin step): the independent check."""
    from scipy.ndimage import map_coordinates

    def f(q):
        return float(map_coordinates(F, np.array([[q[0]], [q[1]]]), order=1, mode="nearest")[0])

    x, y = p
    fxx = f((x + 1, y)) - 2 * f((x, y)) + f((x - 1, y))
    fyy = f((x, y + 1)) - 2 * f((x, y)) + f((x, y - 1))
    fxy = (f((x + 1, y + 1)) - f((x + 1, y - 1)) - f((x - 1, y + 1)) + f((x - 1, y - 1))) / 4.0
    return np.array([[fxx, fxy], [fxy, fyy]])


def significant(lam: float, err: float) -> bool:
    """A curvature is significant when it changes F by more than CURV_Z errors over one kernel width."""
    return abs(lam) * SIGMA ** 2 / 2.0 >= CURV_Z * err


def agree(ev: np.ndarray, fd: np.ndarray, err: float) -> bool:
    """Spline and finite-difference eigenvalues agree: where either is significant, same sign and within a factor
    FD_RATIO; where both are within the noise, they both count as zero (a flat direction)."""
    if not np.isfinite(fd).all():
        return False
    for a, b in zip(sorted(ev), sorted(fd)):
        if not (significant(a, err) or significant(b, err)):
            continue
        if np.sign(a) != np.sign(b) or not (1.0 / FD_RATIO <= abs(a) / max(abs(b), 1e-12) <= FD_RATIO):
            return False
    return True


# ---------------------------------------------------------------------------------------------------- states
def minimax_to(F: np.ndarray, sup: np.ndarray, src, targets: set) -> float:
    best = np.full((NB, NB), np.inf)
    best[src] = F[src]
    pq = [(F[src], src)]
    while pq:
        v, (i, j) = heapq.heappop(pq)
        if (i, j) in targets:
            return float(v)
        if v > best[i, j]:
            continue
        for di, dj in STEPS:
            a, b = i + di, j + dj
            if 0 <= a < NB and 0 <= b < NB and sup[a, b]:
                w = max(v, F[a, b])
                if w < best[a, b]:
                    best[a, b] = w
                    heapq.heappush(pq, (w, (a, b)))
    return float("inf")


def hollow(reps_shift: list[np.ndarray], b, mask: np.ndarray, F0: np.ndarray | None = None) -> float:
    """Fraction of bootstrap copies with a hollow at bin b: the lowest value inside the hollow is below the lowest on
    its rim. With the surface F0, the hollow is its own region (the connected bins within MERGE of F0 at b) and the rim
    the bins just outside it, so the test does not depend on the grid's resolution (a broad basin on a fine grid keeps
    its bootstrap minimum inside itself); without it, a disk of R_STATE bins and the ring R_STATE + 1 .. R_STATE + 3.
    Both must be covered; an empty rim is not a hollow."""
    from scipy.ndimage import binary_dilation, label

    if F0 is not None and np.isfinite(F0[b]):
        lab, _n = label(mask & np.isfinite(F0) & (F0 <= F0[b] + MERGE), structure=np.ones((3, 3)))
        disk = lab == lab[b]
        ring = binary_dilation(disk, structure=np.ones((3, 3))) & ~disk & mask
    else:
        ii, jj = np.indices((NB, NB))
        d = np.hypot(ii - b[0], jj - b[1])
        disk, ring = (d <= R_STATE) & mask, (d > R_STATE) & (d <= R_STATE + 3) & mask
    hits = 0
    for F in reps_shift:
        a, r = F[disk], F[ring]
        if np.isfinite(a).any() and np.isfinite(r).any() and np.nanmin(a) < np.nanmin(r):
            hits += 1
    return hits / max(len(reps_shift), 1)


def find_states(S: dict, mask: np.ndarray, fld: Field, reps: list[np.ndarray]) -> tuple[list, list]:
    F, supall = S["F"], S["sup"]
    cands = []
    for i in range(NB):
        for j in range(NB):
            if not mask[i, j]:
                continue
            v = F[i, j]
            if all(not (0 <= i + di < NB and 0 <= j + dj < NB and supall[i + di, j + dj] and F[i + di, j + dj] < v)
                   for di, dj in STEPS):
                cands.append((i, j))
    cands.sort(key=lambda q: F[q])
    kept, rejected = [], []
    for q in cands:
        p, conv = fld.newton(np.array(q, dtype=float))
        ev = np.linalg.eigvalsh(fld.hess(p)) if conv else np.array([np.nan, np.nan])
        fd = np.linalg.eigvalsh(fd_hessian(np.where(supall, F, np.nan), p)) if conv else np.array([np.nan, np.nan])
        err = float(S["err"][q])
        rec = {"bin": [int(q[0]), int(q[1])], "u": [float(p[0]), float(p[1])], "F": fld.f(p) if conv else float(F[q]),
               "err": err, "spread": float(S["spread"][q]), "eig": [float(e) for e in ev], "eig_fd": [float(e) for e in fd],
               "ess_bin": float(S["ess"][q]), "edge": not fld.supported(q, 1)}
        deeper = {tuple(k["bin"]) for k in kept}
        rec["depth"] = minimax_to(F, mask, q, deeper) - float(F[q]) if deeper else float("inf")
        why = []
        if not conv or np.hypot(*(p - np.array(q))) > 2.0:
            why.append("no stationary point on the spline within 2 bins")
        elif not (ev > 0).all():
            why.append(f"Hessian not positive definite ({ev[0]:.3g}, {ev[1]:.3g})")
        elif not (fd > 0).all():
            why.append(f"finite-difference Hessian not positive definite ({fd[0]:.3g}, {fd[1]:.3g})")
        if rec["depth"] < max(MERGE, 3.0 * err):
            why.append(f"only {rec['depth']:.2f} below the level joining a deeper minimum (merged; err {err:.2f})")
        if rec["ess_bin"] < MIN_STATE_ESS:
            why.append(f"{rec['ess_bin']:.1f} effective samples (< {MIN_STATE_ESS:.0f})")
        if rec["edge"]:
            why.append("on the edge of the support")
        if not why:
            rec["persistence"] = hollow(reps, q, mask, np.where(mask, F, np.nan))
            if rec["persistence"] < PERSIST:
                why.append(f"a hollow in only {rec['persistence']:.0%} of {N_BOOT} bootstrap surfaces")
        if why:
            rec["why"] = "; ".join(why)
            rejected.append(rec)
        else:
            kept.append(rec)
    return kept, rejected


# ---------------------------------------------------------------------------------------------------- paths
def watershed(F: np.ndarray, mask: np.ndarray, states: list[dict]) -> np.ndarray:
    lab = np.zeros((NB, NB), dtype=int)
    best = np.full((NB, NB), np.inf)
    pq = []
    for s in states:
        q = tuple(s["bin"])
        best[q], lab[q] = F[q], s["id"]
        heapq.heappush(pq, (F[q], q, s["id"]))
    while pq:
        v, (i, j), k = heapq.heappop(pq)
        if v > best[i, j] or lab[i, j] != k:
            continue
        for di, dj in STEPS:
            a, b = i + di, j + dj
            if 0 <= a < NB and 0 <= b < NB and mask[a, b]:
                w = max(v, F[a, b])
                if w < best[a, b]:
                    best[a, b], lab[a, b] = w, k
                    heapq.heappush(pq, (w, (a, b), k))
    return lab


def neighbours(F: np.ndarray, lab: np.ndarray) -> dict:
    out: dict = {}
    for i in range(NB):
        for j in range(NB):
            a = lab[i, j]
            if a == 0:
                continue
            for di, dj in ((1, 0), (0, 1), (1, 1), (1, -1)):
                p, q = i + di, j + dj
                if 0 <= p < NB and 0 <= q < NB and lab[p, q] not in (0, a):
                    b = lab[p, q]
                    lev = max(F[i, j], F[p, q])
                    key = (min(a, b), max(a, b))
                    if key not in out or lev < out[key][0]:
                        out[key] = (float(lev), (i, j) if F[i, j] >= F[p, q] else (p, q))
    return out


def relax_string(fld: Field, path, ends) -> tuple[np.ndarray, np.ndarray, int, bool]:
    """Zero-temperature string (landscape_saddles' scheme) with its ends held at the two minima; returns the images,
    F along them, the iterations and whether it converged."""
    from scripts.paper.landscape_saddles import N_STRING, STRING_DT, STRING_ITERS, STRING_TOL, _resample

    pts = np.vstack([np.asarray(ends[0], float), np.array(path, dtype=float), np.asarray(ends[1], float)])
    phi = _resample(pts, N_STRING)
    hi = np.array([NB - 1, NB - 1], dtype=float)
    it, conv = 0, False
    for it in range(1, STRING_ITERS + 1):
        step = -STRING_DT * np.array([fld.grad(p) for p in phi])
        n = np.hypot(*step.T)[:, None]
        step = np.where(n > 0.5, step * 0.5 / np.maximum(n, 1e-12), step)
        step[0] = step[-1] = 0.0
        new = _resample(np.clip(phi + step, 0.0, hi), N_STRING)
        moved = float(np.max(np.hypot(*(new - phi).T)))
        phi = new
        if moved < STRING_TOL:
            conv = True
            break
    return phi, np.array([fld.f(p) for p in phi]), it, conv


def prominence(fv: np.ndarray, k: int) -> float:
    """1-D topographic prominence of the local maximum k: on each side, the lowest point before a higher one (or the
    end); the prominence is F_k minus the higher of those two lows."""
    lows = []
    for rng in (range(k - 1, -1, -1), range(k + 1, len(fv))):
        low = fv[k]
        for j in rng:
            if fv[j] > fv[k]:
                break
            low = min(low, fv[j])
        lows.append(low)
    return float(fv[k] - max(lows))


def ts_robust(reps: list[np.ndarray], uv: np.ndarray, k: int) -> float:
    from scipy.ndimage import map_coordinates

    hits = 0
    for F in reps:
        fr = map_coordinates(F, uv.T, order=1, mode="nearest")
        lo, hi = max(1, k - R_TS), min(len(fr) - 1, k + R_TS + 1)
        if not np.isfinite(fr).all():
            continue
        m = lo + int(np.argmax(fr[lo:hi]))
        if fr[m] > fr[m - 1] and fr[m] >= fr[m + 1] and prominence(fr, m) >= PROM:
            hits += 1
    return hits / max(len(reps), 1)


def classify(S: dict, fld: Field, phi: np.ndarray, fv: np.ndarray, reps: list[np.ndarray]) -> dict:
    tang = np.gradient(phi, axis=0)
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(phi, axis=0).T))])
    Fg = np.where(fld.sup, fld.F, np.nan)
    ts, rej, inter = [], [], []
    for k in range(1, len(fv) - 1):
        if fv[k] > fv[k - 1] and fv[k] >= fv[k + 1]:
            prom = prominence(fv, k)
            if prom < PROM:
                continue
            p, conv = fld.newton(phi[k])
            ev, evec = np.linalg.eigh(fld.hess(p))
            t = tang[k] / max(np.hypot(*tang[k]), 1e-12)
            cos = float(abs(evec[:, 0] @ t))
            fd = np.linalg.eigvalsh(fd_hessian(Fg, p))
            i, j = int(round(p[0])), int(round(p[1]))
            err = float(S["err"][i, j]) if 0 <= i < NB and 0 <= j < NB and np.isfinite(S["err"][i, j]) else float("nan")
            rec = {"k": k, "s": float(s[k] / s[-1]), "u": [float(p[0]), float(p[1])], "u_string": phi[k].tolist(),
                   "F": fld.f(p), "F_string": float(fv[k]), "prominence": prom, "eig": ev.tolist(), "eig_fd": fd.tolist(),
                   "cos_neg_to_tangent": cos, "err": err, "moved_bins": float(np.hypot(*(p - phi[k])))}
            why = []
            if not conv or rec["moved_bins"] > 2.0:
                why.append("no stationary point within 2 bins")
            elif not fld.supported(p, 1):
                why.append("on or outside the edge of the support")
            # along the path: negative curvature, resolved either locally (|lambda| sigma^2 / 2 >= CURV_Z err) or by the
            # maximum's prominence on the string (>= 2 err), which measures the same descent on both sides over more
            # than one kernel width
            elif not np.isfinite(err) or not (ev[0] < 0 and (significant(ev[0], err) or prom >= 2.0 * err)):
                why.append(f"no resolved negative curvature ({ev[0]:.3g} against err {err:.2f}, prominence {prom:.2f})")
            elif ev[1] < 0 and significant(ev[1], err):
                why.append(f"a hill, not a saddle: both curvatures significantly negative ({ev[0]:.3g}, {ev[1]:.3g})")
            elif cos < ALIGN:
                why.append(f"negative curvature not along the path (|cos| {cos:.2f})")
            elif not agree(ev, fd, err):
                why.append(f"finite-difference Hessian disagrees ({fd[0]:.3g}, {fd[1]:.3g})")
            elif prom < 2.0 * err:
                why.append(f"prominence {prom:.2f} below twice the error {err:.2f}")
            if not why and (not significant(ev[1], err) or not significant(fd[1], err)):
                rec["note"] = f"flat ridge: curvature across the path within the noise ({ev[1]:.3g}, {fd[1]:.3g})"
            if not why:
                # without bootstrap surfaces (the consensus stage) robustness is judged by reproduction across methods
                rec["persistence"] = ts_robust(reps, phi, k) if reps else None
                if reps and rec["persistence"] < PERSIST:
                    why.append(f"present in only {rec['persistence']:.0%} of {N_BOOT} bootstrap surfaces")
            if why:
                rec["why"] = "; ".join(why)
                rej.append(rec)
            else:
                ts.append(rec)
        elif fv[k] < fv[k - 1] and fv[k] <= fv[k + 1]:
            p, conv = fld.newton(phi[k])
            ev = np.linalg.eigvalsh(fld.hess(p))
            inter.append({"k": k, "s": float(s[k] / s[-1]), "u": [float(p[0]), float(p[1])], "F": fld.f(p) if conv else float(fv[k]),
                          "is_2d_minimum": bool(conv and (ev > 0).all() and np.hypot(*(p - phi[k])) <= 2.0),
                          "persistence": (hollow(reps, (int(round(p[0])), int(round(p[1]))), fld.sup,
                                                 np.where(fld.sup, fld.F, np.nan)) if conv else 0.0) if reps else None})
    plateaus, k = [], 1
    while k < len(fv) - 1:
        e = k
        while e + 1 < len(fv) - 1 and np.nanmax(fv[k:e + 2]) - np.nanmin(fv[k:e + 2]) <= FLAT_BAND:
            e += 1
        if s[e] - s[k] >= FLAT_LEN:
            plateaus.append({"k0": k, "k1": e, "s0": float(s[k] / s[-1]), "s1": float(s[e] / s[-1]),
                             "F_mean": float(fv[k:e + 1].mean()), "length_bins": float(s[e] - s[k])})
            k = e + 1
        else:
            k += 1
    # a plateau that is part of an end state's basin is not flat land, nor is the broad top of a barrier holding a
    # transition state
    plateaus = [pl for pl in plateaus if pl["F_mean"] - min(fv[0], fv[-1]) > FLAT_BAND and pl["k0"] > 1
                and pl["k1"] < len(fv) - 2 and not any(pl["k0"] <= r["k"] <= pl["k1"] for r in ts)]
    return {"s": (s / s[-1]).tolist(), "length_bins": float(s[-1]), "transition_states": ts, "rejected_maxima": rej,
            "intermediates": inter, "plateaus": plateaus}


def run_layer(S: dict, mask: np.ndarray, offset: int, reps: list[np.ndarray], iid: dict | None) -> tuple:
    F = np.where(mask, S["F"], np.nan)
    fld = Field(F, mask)
    states, rejected = find_states(S, mask, fld, reps)
    for k, st in enumerate(states):
        st["id"] = offset + k + 1
    lab = watershed(F, mask, states)
    Fw = np.where(mask, np.exp(-F), 0.0)
    iid_lab = None
    if iid is not None:
        i = np.clip(np.searchsorted(S["xe"], iid["xy"][:, 0]) - 1, 0, NB - 1)
        j = np.clip(np.searchsorted(S["ye"], iid["xy"][:, 1]) - 1, 0, NB - 1)
        iid_lab = lab[i, j]
    for st in states:
        q = tuple(st["bin"])
        st["xy"] = to_cv(S, st["u"])
        st["F_by_method"] = {m: (None if not np.isfinite(v[q]) else float(v[q])) for m, v in S["per_method"].items()}
        st["population_pooled"] = float(Fw[lab == st["id"]].sum() / max(Fw.sum(), 1e-300))
        st["iid_count"] = int((iid_lab == st["id"]).sum()) if iid_lab is not None else None
    for r in rejected:
        r["xy"] = to_cv(S, r["u"])
    from scipy.ndimage import map_coordinates

    edges = []
    for (a, b), (lev, hb) in sorted(neighbours(F, lab).items(), key=lambda kv: kv[1][0]):
        A = next(s for s in states if s["id"] == a)
        B = next(s for s in states if s["id"] == b)
        from scripts.paper.landscape_saddles import valley_path

        path = valley_path(np.where(np.isin(lab, (a, b)), F, np.nan), tuple(A["bin"]), tuple(B["bin"]), lev)
        phi, fv, it, conv = relax_string(fld, path, (A["u"], B["u"]))
        base = {"from": a, "to": b, "boundary_level": lev, "boundary_xy": to_cv(S, hb), "string_iterations": it,
                "string_converged": conv, "string_xy": [to_cv(S, p) for p in phi], "F": fv.tolist(),
                "transition_states": [], "rejected_maxima": [], "intermediates": [], "plateaus": [], "s": []}
        ii = np.clip(np.round(phi).astype(int), 0, NB - 1)
        labs = lab[ii[:, 0], ii[:, 1]]
        if not mask[ii[:, 0], ii[:, 1]].all():
            edges.append({**base, "valid": False, "why": "the string leaves the supported region"})
            continue
        others = sorted(set(labs.tolist()) - {a, b, 0})
        if others:
            edges.append({**base, "valid": False, "why": f"the string passes through basin {others}"})
            continue
        cls = classify(S, fld, phi, fv, reps)
        for rec in cls["transition_states"] + cls["rejected_maxima"] + cls["intermediates"]:
            rec["xy"] = to_cv(S, rec["u"])
            rec["height_above"] = {str(a): float(rec["F"] - A["F"]), str(b): float(rec["F"] - B["F"])}
        edges.append({**base, **cls, "valid": True})
    return states, rejected, edges, lab


def dedupe(edges: list[dict]) -> None:
    """A saddle found on two edges (same refined point within 1 bin) is kept on the first only."""
    seen = []
    for e in edges:
        keep = []
        for ts in e.get("transition_states", []):
            dup = next((d for d in seen if np.hypot(ts["u"][0] - d[1][0], ts["u"][1] - d[1][1]) <= 1.0), None)
            if dup is None:
                seen.append((f"{e['from']}-{e['to']}", ts["u"]))
                keep.append(ts)
            else:
                ts["why"] = f"the same saddle as on edge {dup[0]}"
                e["rejected_maxima"].append(ts)
        e["transition_states"] = keep


# ---------------------------------------------------------------------------------------------------- driver
def analyze(t: str, only: tuple[str, ...] | None = None, tag: str = "", min_ess: float | None = None,
            sigma: float | None = None, min_state_ess: float | None = None, view: str = "full") -> dict:
    global MIN_ESS, SIGMA, MIN_STATE_ESS
    saved = (MIN_ESS, SIGMA, MIN_STATE_ESS)
    MIN_ESS = MIN_ESS if min_ess is None else min_ess
    SIGMA = SIGMA if sigma is None else sigma
    MIN_STATE_ESS = MIN_STATE_ESS if min_state_ess is None else min_state_ess
    try:
        return _analyze(t, only, tag, view)
    finally:
        MIN_ESS, SIGMA, MIN_STATE_ESS = saved


def _analyze(t: str, only, tag: str, view: str = "full") -> dict:
    every = load_cells(t)
    cells = [c for c in every if only is None or c["method"] in only]
    if not cells:
        raise FileNotFoundError(f"no cached cells for {t}")
    lohi = extent(every) if view == "full" else core_extent(every)
    reps_raw = bootstrap(cells, lohi)
    S = surface(cells, lohi, reps_raw)
    ref = np.unravel_index(np.nanargmin(S["F"]), S["F"].shape)
    reps = [r - r[ref] if np.isfinite(r[ref]) else r - np.nanmin(r) for r in reps_raw]
    iid = next((c for c in cells if c["method"] == "iid"), None)
    if iid is not None and len(cells) > 1:
        layers = [("iid-supported", S["sup"] & S["iid_ok"]), ("biased only", S["sup"] & ~S["iid_ok"])]
    else:
        layers = [("pooled", S["sup"])]
    states, rejected, edges = [], [], []
    lab = np.zeros((NB, NB), dtype=int)
    for name, mask in layers:
        if mask.sum() < 9:
            continue
        st, rj, ed, lb = run_layer(S, mask, len(states), reps, iid)
        for x in st + rj + ed:
            x["layer"] = name
        states, rejected, edges = states + st, rejected + rj, edges + ed
        lab = np.where(lb > 0, lb, lab)
    dedupe(edges)
    from scipy.ndimage import label as cc_label

    comp, n_comp = cc_label(S["sup"], structure=np.ones((3, 3), dtype=int))
    for s in states:
        s["component"] = int(comp[tuple(s["bin"])])
    doc = {"target": t, "cv_x": cells[0]["cv_x"], "cv_y": cells[0]["cv_y"], "x": [float(S["xe"][0]), float(S["xe"][-1])],
           "y": [float(S["ye"][0]), float(S["ye"][-1])], "nb": NB,
           "settings": {k: globals()[k] for k in ("SIGMA", "MIN_ESS", "METHOD_ESS", "MAX_UNC", "IID_MIN", "IID_VERIFY",
                                                   "IID_Z", "IID_DELTA", "MIN_STATE_ESS", "MERGE", "PROM", "ALIGN", "CURV_Z",
                                                   "FD_RATIO", "FLAT_BAND", "FLAT_LEN", "N_BOOT", "PERSIST")},
           "cells": [{k: c[k] for k in ("method", "n", "ess", "estimator")} | {"last_round": int(c["step"].max())} for c in cells],
           "supported_fraction": float(S["sup"].mean()), "excluded_bins_by_method": S["excluded"],
           "dropped_uncertain_fraction": S["dropped_uncertain"], "F_max_supported": float(np.nanmax(S["F"])),
           "states": states, "rejected_minima": rejected, "edges": edges, "n_components": int(n_comp),
           "disconnected": [[a["id"], b["id"]] for i, a in enumerate(states) for b in states[i + 1:]
                            if a["component"] != b["component"]]}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{t}{tag}.json").write_text(json.dumps(doc, indent=1, default=float))
    np.savez(OUT / f"{t}{tag}_surface.npz", F=S["F"], ess=S["ess"], err=S["err"], spread=S["spread"], xe=S["xe"],
             ye=S["ye"], labels=lab, sup=S["sup"], iid_ok=S["iid_ok"], **{f"F_{m}": v for m, v in S["per_method"].items()})
    diagnostic(t + tag, S, doc, lab)
    log(f"{t}{tag}: {len(states)} states ({', '.join(str(s['id']) + ':' + s['layer'][:3] for s in states)}), "
        f"{sum(e['valid'] for e in edges)} paths, {sum(len(e['transition_states']) for e in edges)} transition states, "
        f"{len(rejected)} rejected minima, {sum(len(e['rejected_maxima']) for e in edges)} rejected maxima")
    return doc


def diagnostic(t: str, S: dict, doc: dict, lab: np.ndarray) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 7, "axes.linewidth": 0.6})
    methods = list(S["per_method"])
    cap = min(16.0, float(np.nanmax(S["F"])))
    valid = [e for e in doc["edges"] if e["valid"]]
    nrow = (len(valid) + 3) // 4
    fig = plt.figure(figsize=(12, 6.4 + 1.3 * nrow))
    gs = fig.add_gridspec(3 + nrow, 5, height_ratios=[1.3, 1.3, 1.0] + [0.75] * nrow, hspace=0.6, wspace=0.35)
    ax = fig.add_subplot(gs[0:2, 0:3])
    X, Y = np.meshgrid(S["xe"], S["ye"], indexing="ij")
    main = S["sup"] & S["iid_ok"] if (S["iid_ok"].any() and len(doc["cells"]) > 1) else S["sup"]
    pcm = ax.pcolormesh(X, Y, np.where(main, np.minimum(S["F"], cap), np.nan), cmap="cividis", vmin=0, vmax=cap, shading="flat")
    other = S["sup"] & ~main
    if other.any():
        ax.pcolormesh(X, Y, np.where(other, S["F"], np.nan), cmap="Greys", alpha=0.55, shading="flat")
    xc, yc = 0.5 * (S["xe"][1:] + S["xe"][:-1]), 0.5 * (S["ye"][1:] + S["ye"][:-1])
    ax.contour(xc, yc, np.where(main, S["F"], np.nan).T, levels=np.arange(1, cap, 1), colors="white", linewidths=0.25, alpha=0.6)
    if lab.max() > 0:
        ax.contour(xc, yc, lab.T.astype(float), levels=np.arange(0.5, lab.max() + 1), colors="0.85", linewidths=0.5)
    for e in doc["edges"]:
        p = np.array(e["string_xy"])
        if not e["valid"]:
            ax.plot(p[:, 0], p[:, 1], color="0.6", lw=0.8, ls="--")
            continue
        ax.plot(p[:, 0], p[:, 1], color="white", lw=1.4)
        for pl in e["plateaus"]:
            seg = p[pl["k0"]:pl["k1"] + 1]
            ax.plot(seg[:, 0], seg[:, 1], color="orange", lw=3, alpha=0.7)
        for r in e["rejected_maxima"]:
            ax.plot(*r["xy"], marker="^", ms=5, color="0.6", mec="black", mew=0.4)
        for r in e["intermediates"]:
            ax.plot(*r["xy"], marker="o", ms=5, mfc="none", mec="orange" if r["is_2d_minimum"] else "0.6", mew=1.0)
        for r in e["transition_states"]:
            ax.text(*r["xy"], "‡", color="red", fontsize=13, ha="center", va="center", fontweight="bold")
    for s in doc["states"]:
        ax.plot(*s["xy"], "o", ms=11, mfc="white", mec="black", mew=0.8)
        ax.text(*s["xy"], str(s["id"]), ha="center", va="center", fontsize=7, fontweight="bold")
    for r in doc["rejected_minima"]:
        ax.plot(*r["xy"], "x", ms=4, color="0.5")
    ax.set_xlabel(doc["cv_x"])
    ax.set_ylabel(doc["cv_y"])
    ax.set_title(f"{t}: pooled -ln p ({', '.join(methods)}); colour = i.i.d.-supported layer, grey = biased only; "
                 "numbers = states, red ‡ = transition states, orange = plateau / intermediate, grey ^ = rejected maxima, "
                 "x = rejected minima", fontsize=6.5, loc="left")
    fig.colorbar(pcm, ax=ax, fraction=0.03, label="-ln p")
    tx = fig.add_subplot(gs[0:2, 3:5])
    tx.axis("off")
    L = ["id layer   x       y      -ln p  err  depth   pop      iid n  persist  eig"]
    for s in doc["states"]:
        L.append(f"{s['id']:>2d} {s['layer'][:5]:5s} {s['xy'][0]:7.2f} {s['xy'][1]:7.2f} {s['F']:6.2f} {s['err']:4.2f} "
                 f"{s['depth'] if np.isfinite(s['depth']) else 99:6.2f} {s['population_pooled']:.1e} "
                 f"{s['iid_count'] if s['iid_count'] is not None else '-':>6} {s.get('persistence', 0):5.2f}  "
                 f"{s['eig'][0]:.2g},{s['eig'][1]:.2g}")
    L += ["", "-ln p at each state by method:"]
    for s in doc["states"]:
        L.append(f"{s['id']:>2d}: " + "  ".join(f"{m[:8]} {v:5.1f}" if v is not None else f"{m[:8]}   -  "
                                               for m, v in s["F_by_method"].items()))
    L += ["", "path  TS: -ln p (above from / to)  eig  |cos|  persist"]
    for e in doc["edges"]:
        if not e["valid"]:
            L.append(f"{e['from']}-{e['to']}: {e['why']}")
            continue
        if not e["transition_states"]:
            L.append(f"{e['from']}-{e['to']}: no TS" + (f" ({e['rejected_maxima'][0]['why'][:70]})" if e["rejected_maxima"] else ""))
        for r in e["transition_states"]:
            h = list(r["height_above"].values())
            L.append(f"{e['from']}-{e['to']}: {r['F']:.2f} ({h[0]:.2f} / {h[1]:.2f})  {r['eig'][0]:.2g},{r['eig'][1]:.2g}"
                     f"  {r['cos_neg_to_tangent']:.2f}  {r['persistence']:.2f}")
        for pl in e["plateaus"]:
            L.append(f"   plateau s {pl['s0']:.2f}-{pl['s1']:.2f} at -ln p {pl['F_mean']:.2f}")
    tx.text(0, 1, "\n".join(L), va="top", family="monospace", fontsize=5.4)
    for k, m in enumerate(methods[:5]):
        a2 = fig.add_subplot(gs[2, k])
        a2.pcolormesh(X, Y, np.minimum(S["per_method"][m], cap), cmap="cividis", vmin=0, vmax=cap, shading="flat")
        a2.set_title(m, fontsize=6)
        a2.tick_params(labelsize=5)
    for k, e in enumerate(valid):
        a3 = fig.add_subplot(gs[3 + k // 4, k % 4])
        a3.plot(e["s"], e["F"], color="black", lw=1)
        for pl in e["plateaus"]:
            a3.axvspan(pl["s0"], pl["s1"], color="orange", alpha=0.25, lw=0)
        for r in e["transition_states"]:
            a3.text(r["s"], r["F_string"], "‡", color="red", fontsize=10, ha="center", va="bottom")
        for r in e["rejected_maxima"]:
            a3.plot(r["s"], r["F_string"], "^", color="0.6", ms=4)
        for r in e["intermediates"]:
            a3.plot(r["s"], r["F"], "o", mfc="none", mec="orange" if r["is_2d_minimum"] else "0.6", ms=4)
        a3.set_title(f"{e['from']} → {e['to']}" + ("" if e["string_converged"] else " (string not converged)"), fontsize=6)
        a3.tick_params(labelsize=5)
    fig.savefig(OUT / f"{t}.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
