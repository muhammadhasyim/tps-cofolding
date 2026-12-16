"""Differentiable GPU SuCOS-pocket similarity to a bundle of training-set poses.

Paper: Eqs. (25)-(28) [eq:sucos-feature, eq:sucos-shape, eq:sucos-pocket, eq:sucos].

Runs N' Poses (Škrinjar et al.) scores how close a protein-ligand system is to
the training set as the maximum over training systems before the model cutoff of

    c_k(x) * SuCOS_k(x),

where ``c_k`` is the pocket residue query coverage within 6 A of the ligand
(Eq. 27) and ``SuCOS_k = 0.5 * F_k + 0.5 * (1 - P_k)`` combines pharmacophore
feature overlap ``F_k`` (Eq. 25) and shape overlap ``1 - P_k`` (Eq. 26). This
module evaluates a smooth GPU version per walker (Eq. 28) so it can be dumped
and biased:

``sucos_pocket_protein``
    Ligands superposed through the pocket: the query's residues aligned to
    each reference pocket are Kabsch-fitted onto the reference C-alphas, so the
    score depends on where the ligand sits. This is the bias CV.
``sucos_pocket_shape``
    Ligands superposed onto each other by maximising shape and feature
    overlap (fixed-step rigid-body ascent from four starts), as the paper's
    headline ``sucos_shape_pocket_qcov`` does with RDKit. Diagnostic.
``sucos_pocket_qcov`` / ``sucos_pocket_ref``
    Pocket coverage of, and index of, the reference that dominates
    ``sucos_pocket_protein``.

The reference set and all chemistry (Gaussian widths, pharmacophore features)
are prepared once by :mod:`tps_cofolding.cvs.sucos.reference`; here
everything is fixed-shape tensor algebra, so a walker batch never leaves the
device. Values are on the paper's 0--1 scale (Runs N' Poses tables are x100).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from tps_cofolding.cvs.crystal_pose import _same_coordinates

__all__ = [
    "SUCOS_CV_NAMES",
    "SucosPocketEvaluator",
    "SucosQuery",
    "SucosReferences",
    "gaussian_alpha",
    "make_sucos_cv_functions",
]

SUCOS_CV_NAMES = (
    "sucos_pocket_protein",
    "sucos_pocket_shape",
    "sucos_pocket_qcov",
    "sucos_pocket_ref",
)

# Grant & Pickup: prefactor making each atom Gaussian's volume equal the
# hard-sphere volume of its radius.
GAUSSIAN_P = 2.0 * math.sqrt(2.0)
# RDKit FeatMapParams defaults: Gaussian profile exp(-d^2 / width), cutoff radius.
FEATMAP_WIDTH = 1.0
FEATMAP_RADIUS = 2.5
POCKET_CUTOFF = 6.0


def gaussian_alpha(radius: np.ndarray | torch.Tensor) -> Any:
    """Gaussian exponent for an atom of the given radius (Å^-2)."""
    return math.pi * (3.0 * GAUSSIAN_P / (4.0 * math.pi * radius**3)) ** (2.0 / 3.0)


@dataclass(frozen=True)
class SucosQuery:
    """The sampled system, in live-slot indices (numpy; moved to device later).

    Parameters
    ----------
    lig_idx
        ``(m,)`` live slots of the query ligand's heavy atoms.
    lig_alpha
        ``(m,)`` Gaussian exponents.
    feat_weights
        ``(F, m)``: each pharmacophore point is a weighted mean of ligand atoms.
    feat_family
        ``(F,)`` family ids (shared vocabulary with the references).
    res_atom_idx
        ``(n_res, A)`` live slots of each protein residue's heavy atoms, padded
        with ``-1``.
    """

    lig_idx: np.ndarray
    lig_alpha: np.ndarray
    feat_weights: np.ndarray
    feat_family: np.ndarray
    res_atom_idx: np.ndarray


@dataclass(frozen=True)
class SucosReferences:
    """``K`` memorised systems, padded to common sizes.

    Parameters
    ----------
    lig_xyz, lig_alpha, lig_mask
        ``(K, R, 3)``, ``(K, R)``, ``(K, R)`` reference ligand heavy atoms.
    feat_xyz, feat_family
        ``(K, G, 3)``, ``(K, G)``; family ``-1`` pads.
    cover
        ``(K, n_res)`` 1 where a query residue aligns to a residue of that
        reference's pocket.
    frame_res, frame_ref_ca, frame_mask
        ``(K, P)`` query residue index, ``(K, P, 3)`` the aligned reference
        C-alpha, ``(K, P)`` validity: the pocket-frame superposition pairs.
    query_ca_idx
        ``(n_res,)`` live slot of each query residue's C-alpha.
    ids
        Reference identifiers (PLINDER system ids or ``native:<pdb>``).
    """

    lig_xyz: np.ndarray
    lig_alpha: np.ndarray
    lig_mask: np.ndarray
    feat_xyz: np.ndarray
    feat_family: np.ndarray
    cover: np.ndarray
    frame_res: np.ndarray
    frame_ref_ca: np.ndarray
    frame_mask: np.ndarray
    query_ca_idx: np.ndarray
    ids: tuple[str, ...]


def _t(x: np.ndarray, device: torch.device, dtype: torch.dtype | None = None) -> torch.Tensor:
    t = torch.as_tensor(np.asarray(x), device=device)
    return t.to(dtype) if dtype is not None else t


_KEEP3 = torch.tensor([[j for j in range(4) if j != i] for i in range(4)])
_COF_SIGN = torch.tensor([[(-1.0) ** (i + j) for j in range(4)] for i in range(4)])
_ADJ_TABLES: dict[tuple[str, torch.dtype], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _adj_tables(device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Minor indices, cofactor signs and identity, uploaded once per device."""
    key = (str(device), dtype)
    hit = _ADJ_TABLES.get(key)
    if hit is None:
        hit = (_KEEP3.to(device), _COF_SIGN.to(device, dtype), torch.eye(4, device=device, dtype=dtype))
        _ADJ_TABLES[key] = hit
    return hit


def _det3(m: torch.Tensor) -> torch.Tensor:
    return (
        m[..., 0, 0] * (m[..., 1, 1] * m[..., 2, 2] - m[..., 1, 2] * m[..., 2, 1])
        - m[..., 0, 1] * (m[..., 1, 0] * m[..., 2, 2] - m[..., 1, 2] * m[..., 2, 0])
        + m[..., 0, 2] * (m[..., 1, 0] * m[..., 2, 1] - m[..., 1, 1] * m[..., 2, 0])
    )


def _top_eigenvector_sym4(n: torch.Tensor, upper: torch.Tensor, iters: int = 30) -> torch.Tensor:
    """Unit eigenvector of the largest eigenvalue of symmetric 4x4 ``n``.

    The QCP route (Theobald 2005): Newton's method on the characteristic
    polynomial -- coefficients from traces of matrix powers -- started from an
    upper bound ``upper`` on the largest eigenvalue (``(G_a + G_b) / 2`` for a
    Horn matrix) converges monotonically to it; the eigenvector is the
    largest column of the adjugate of ``n - lambda I``. Only matmuls and
    elementwise ops with a fixed iteration count, so nothing synchronises
    with the host (``torch.linalg.eigh`` checks solver status on the host).
    """
    n2 = n @ n
    t1 = n.diagonal(dim1=-2, dim2=-1).sum(-1)
    t2 = n2.diagonal(dim1=-2, dim2=-1).sum(-1)
    t3 = (n2 @ n).diagonal(dim1=-2, dim2=-1).sum(-1)
    t4 = (n2 @ n2).diagonal(dim1=-2, dim2=-1).sum(-1)
    # Newton identities: p(x) = x^4 + a3 x^3 + a2 x^2 + a1 x + a0.
    a3 = -t1
    a2 = -(a3 * t1 + t2) / 2
    a1 = -(a2 * t1 + a3 * t2 + t3) / 3
    a0 = -(a1 * t1 + a2 * t2 + a3 * t3 + t4) / 4
    lam = upper.clamp_min(1e-12)
    for _ in range(iters):
        p = (((lam + a3) * lam + a2) * lam + a1) * lam + a0
        dp = ((4 * lam + 3 * a3) * lam + 2 * a2) * lam + a1
        safe = torch.where(dp.abs() > 1e-30, dp, torch.full_like(dp, 1e-30))
        lam = lam - p / safe
    keep, sign, eye = _adj_tables(n.device, n.dtype)
    # A tiny diagonal shift keeps the adjugate inside the top eigenspace when
    # that eigenvalue is degenerate (collinear or coincident points), where
    # adj(n - lambda I) itself vanishes; any vector there is an optimal fit.
    delta = 1e-12 * (upper.abs() + 1.0)
    shifted = n - (lam - delta)[..., None, None] * eye
    minors = shifted[..., keep[:, None, :, None], keep[None, :, None, :]]  # (..., 4, 4, 3, 3)
    adj = (sign * _det3(minors)).transpose(-1, -2)
    norms = adj.square().sum(-2)  # column norms^2
    col = norms.argmax(-1)
    vec = torch.gather(adj, -1, col[..., None, None].expand(*adj.shape[:-1], 1)).squeeze(-1)
    size = vec.norm(dim=-1, keepdim=True)
    identity = eye[0].expand_as(vec)
    return torch.where(size > 1e-280, vec / size.clamp_min(1e-280), identity)


def _weighted_kabsch(
    mobile: torch.Tensor,
    target: torch.Tensor,
    weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Rotation ``R`` and centroids with ``(x - c_m) @ R.T + c_t`` fitting mobile onto target.

    Shapes: ``mobile``/``target`` ``(..., P, 3)``, ``weight`` ``(..., P)``.
    Uses Horn's quaternion method: the fitted rotation is the top eigenvector
    of a symmetric 4x4 matrix (proper rotations only, no reflection case),
    found by :func:`_top_eigenvector_sym4` without a library eigensolver.
    """
    w = weight / weight.sum(-1, keepdim=True).clamp_min(1e-12)
    c_m = (w.unsqueeze(-1) * mobile).sum(-2, keepdim=True)
    c_t = (w.unsqueeze(-1) * target).sum(-2, keepdim=True)
    a = mobile - c_m
    b = target - c_t
    s = torch.einsum("...p,...pi,...pj->...ij", w, a, b)
    sxx, sxy, sxz = s[..., 0, 0], s[..., 0, 1], s[..., 0, 2]
    syx, syy, syz = s[..., 1, 0], s[..., 1, 1], s[..., 1, 2]
    szx, szy, szz = s[..., 2, 0], s[..., 2, 1], s[..., 2, 2]
    n = torch.stack(
        [
            torch.stack([sxx + syy + szz, syz - szy, szx - sxz, sxy - syx], -1),
            torch.stack([syz - szy, sxx - syy - szz, sxy + syx, szx + sxz], -1),
            torch.stack([szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy], -1),
            torch.stack([sxy - syx, szx + sxz, syz + szy, -sxx - syy + szz], -1),
        ],
        -2,
    )
    q = _top_eigenvector_sym4(n, (w * (a.square().sum(-1) + b.square().sum(-1))).sum(-1) / 2)
    q0, q1, q2, q3 = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    rot = torch.stack(
        [
            torch.stack([q0 * q0 + q1 * q1 - q2 * q2 - q3 * q3, 2 * (q1 * q2 - q0 * q3), 2 * (q1 * q3 + q0 * q2)], -1),
            torch.stack([2 * (q1 * q2 + q0 * q3), q0 * q0 - q1 * q1 + q2 * q2 - q3 * q3, 2 * (q2 * q3 - q0 * q1)], -1),
            torch.stack([2 * (q1 * q3 - q0 * q2), 2 * (q2 * q3 + q0 * q1), q0 * q0 - q1 * q1 - q2 * q2 + q3 * q3], -1),
        ],
        -2,
    )
    return rot, c_m, c_t


def _quat_to_rot(q: torch.Tensor) -> torch.Tensor:
    q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    w, x, y, z = q.unbind(-1)
    return torch.stack(
        [
            torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
            torch.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
            torch.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
        ],
        -2,
    )


class SucosPocketEvaluator:
    """Batched SuCOS-pocket scores for ``(B, N, 3)`` walker coordinates.

    Parameters
    ----------
    query, refs
        From :mod:`tps_cofolding.cvs.sucos.reference`.
    device
        Kernel device.
    temperature
        Softmax temperature over references for the smooth maximum; the
        result is the softmax-weighted mean score, which never exceeds the
        hard maximum and approaches it as ``temperature -> 0``.
    pocket_beta, pocket_width
        Soft-min sharpness (Å^-1) of the residue--ligand distance and the
        width (Å) of the sigmoid switching residues into the 6 Å pocket.
    shape_align_steps, shape_align_lr
        Rigid-body ascent for ``sucos_pocket_shape``.
    """

    def __init__(
        self,
        query: SucosQuery,
        refs: SucosReferences,
        *,
        device: torch.device | str,
        temperature: float = 0.01,
        pocket_beta: float = 10.0,
        pocket_width: float = 0.25,
        shape_align_steps: int = 40,
        shape_align_lr: float = 0.05,
    ) -> None:
        dev = torch.device(device)
        self.device = dev
        f64 = torch.float64
        self.lig_idx = _t(query.lig_idx, dev, torch.long)
        self.lig_alpha = _t(query.lig_alpha, dev, f64)
        self.feat_w = _t(query.feat_weights, dev, f64)
        self.feat_fam_q = _t(query.feat_family, dev, torch.long)
        res_idx = np.asarray(query.res_atom_idx)
        self.res_mask = _t(res_idx >= 0, dev)
        self.res_idx = _t(np.where(res_idx >= 0, res_idx, 0), dev, torch.long)
        self.ref_xyz = _t(refs.lig_xyz, dev, f64)
        self.ref_alpha = _t(refs.lig_alpha, dev, f64)
        self.ref_mask = _t(refs.lig_mask, dev)
        self.ref_feat_xyz = _t(refs.feat_xyz, dev, f64)
        self.ref_feat_fam = _t(refs.feat_family, dev, torch.long)
        self.cover = _t(refs.cover, dev, f64)
        self.frame_ca = _t(np.asarray(refs.query_ca_idx)[np.asarray(refs.frame_res)], dev, torch.long)
        self.frame_ref_ca = _t(refs.frame_ref_ca, dev, f64)
        self.frame_mask = _t(refs.frame_mask, dev, f64)
        self.ids = tuple(refs.ids)
        self.n_ref = len(self.ids)
        self.n_feat_q = int(query.feat_family.shape[0])
        self.n_feat_r = (self.ref_feat_fam >= 0).sum(-1).to(f64)
        self.temperature = float(temperature)
        self.pocket_beta = float(pocket_beta)
        self.pocket_width = float(pocket_width)
        self.shape_align_steps = int(shape_align_steps)
        self.shape_align_lr = float(shape_align_lr)
        self._cache: tuple[tuple[Any, ...], dict[str, torch.Tensor]] | None = None
        self._self_pairs = self._pair_prefactor(self.lig_alpha, self.lig_alpha)
        self._cross_pairs = self._pair_prefactor(self.lig_alpha[None, :], self.ref_alpha)

    # -- overlap terms ----------------------------------------------------------

    @staticmethod
    def _pair_prefactor(a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``(p^2 (pi/(a+b))^1.5, a b/(a+b))`` for every atom pair."""
        s = a.unsqueeze(-1) + b.unsqueeze(-2)
        return GAUSSIAN_P**2 * (math.pi / s) ** 1.5, a.unsqueeze(-1) * b.unsqueeze(-2) / s

    def _self_volume(self, lig: torch.Tensor) -> torch.Tensor:
        pre, k = self._self_pairs
        d2 = torch.cdist(lig, lig).square()
        return (pre * torch.exp(-k * d2)).sum((-1, -2))

    def _cross_volume(self, lig_k: torch.Tensor) -> torch.Tensor:
        """Gaussian cross-overlap volume ``V(q, r_k)`` for ``lig_k`` (``[B, K, m, 3]``, Paper Eq. 26)."""
        pre, k = self._cross_pairs  # [K, m, R]
        d2 = (lig_k.unsqueeze(-2) - self.ref_xyz.unsqueeze(-3)).square().sum(-1)
        g = pre * torch.exp(-k * d2) * self.ref_mask.unsqueeze(-2)
        return g.sum((-1, -2))

    def _feature_score(self, lig_k: torch.Tensor) -> torch.Tensor:
        """Pharmacophore feature overlap ``F_k`` of shape ``[B, K]`` (Paper Eq. 25 [eq:sucos-feature])."""
        pts = torch.einsum("fm,...md->...fd", self.feat_w, lig_k)  # [..., K, F, 3]
        d2 = (pts.unsqueeze(-2) - self.ref_feat_xyz.unsqueeze(-3)).square().sum(-1)
        same = self.feat_fam_q.view(-1, 1) == self.ref_feat_fam.unsqueeze(-2)  # [K, F, G]
        hit = same & (d2 <= FEATMAP_RADIUS**2)
        score = torch.where(hit, torch.exp(-d2 / FEATMAP_WIDTH), torch.zeros_like(d2)).sum((-1, -2))
        denom = torch.minimum(self.n_feat_r, torch.full_like(self.n_feat_r, float(self.n_feat_q)))
        return torch.clamp(score / denom.clamp_min(1.0), 0.0, 1.0)

    def _sucos(self, lig_k: torch.Tensor, v_self: torch.Tensor) -> torch.Tensor:
        """Combined feature and shape score ``0.5 * F_k + 0.5 * (1 - P_k)`` (Paper Eqs. 25, 26, 28)."""
        # Eq. (26): 1 - P_k = V(q, r_k) / V(q, q)  [B, K]
        shape = torch.clamp(self._cross_volume(lig_k) / v_self.unsqueeze(-1), 0.0, 1.0)
        return 0.5 * self._feature_score(lig_k) + 0.5 * shape

    # -- pieces ----------------------------------------------------------------

    def _pocket_qcov(self, coords: torch.Tensor, lig: torch.Tensor) -> torch.Tensor:
        """Pocket coverage ``c_k(x) = |P(x) cap A_k| / |P(x)|`` of shape ``[B, K]`` (Paper Eq. 27 [eq:sucos-pocket])."""
        res = coords[:, self.res_idx]  # [B, n_res, A, 3]
        d = torch.cdist(res.flatten(1, 2), lig).unflatten(1, self.res_idx.shape)  # (B, n_res, A, m)
        d = torch.where(self.res_mask.unsqueeze(-1), d, torch.full_like(d, 1e4))
        dmin = -torch.logsumexp(-self.pocket_beta * d.flatten(-2), -1) / self.pocket_beta
        s = torch.sigmoid((POCKET_CUTOFF - dmin) / self.pocket_width)  # (B, n_res)
        return (s @ self.cover.T) / s.sum(-1, keepdim=True).clamp_min(1e-6)  # (B, K)

    def _pocket_frame(self, coords: torch.Tensor, lig: torch.Tensor) -> torch.Tensor:
        mobile = coords[:, self.frame_ca]  # (B, K, P, 3)
        target = self.frame_ref_ca.unsqueeze(0).expand_as(mobile)
        weight = self.frame_mask.unsqueeze(0).expand(mobile.shape[:-1])
        rot, c_m, c_t = _weighted_kabsch(mobile, target, weight)
        lig_b = lig.unsqueeze(1)  # (B, 1, m, 3)
        return (lig_b - c_m) @ rot.transpose(-1, -2) + c_t  # (B, K, m, 3)

    def _shape_aligned(self, lig_start: torch.Tensor, v_self: torch.Tensor) -> torch.Tensor:
        """Best SuCOS over rigid ligand-onto-ligand placements.

        As in Runs N' Poses (rdShapeAlign), the superposition ignores where the
        ligands sit in their pockets: each start puts the query ligand's
        centroid on the reference ligand's, oriented as in the pocket frame or
        flipped 180 degrees about one of its axes. The placement is optimised
        on detached coordinates and then applied to the live ones, so
        gradients follow the envelope theorem.
        """
        start = lig_start.detach()
        centre = start.mean(-2, keepdim=True)
        x0 = start - centre  # (B, K, m, 3)
        # Identity and the three 180-degree flips about the frame axes.
        flips = torch.eye(4, device=self.device, dtype=start.dtype)
        q = flips.view(1, 1, 4, 4).expand(*x0.shape[:2], 4, 4).clone()
        ref_centre = (self.ref_xyz * self.ref_mask.unsqueeze(-1)).sum(-2) / self.ref_mask.sum(-1, keepdim=True).clamp_min(1)
        t = ref_centre.view(1, -1, 1, 1, 3).expand(*x0.shape[:2], 4, 1, 3).clone()
        xs = x0.unsqueeze(2)  # (B, K, 1, m, 3)
        v_s = v_self.view(-1, 1, 1)

        pre, kk = self._cross_pairs
        same = (self.feat_fam_q.view(-1, 1) == self.ref_feat_fam.unsqueeze(-2)).to(start.dtype)

        def objective(qq: torch.Tensor, tt: torch.Tensor) -> torch.Tensor:
            # Shape plus feature ("colour") overlap, as rdShapeAlign optimises.
            placed = xs @ _quat_to_rot(qq).transpose(-1, -2) + tt  # (B, K, S, m, 3)
            d2 = (placed.unsqueeze(-2) - self.ref_xyz[None, :, None, None]).square().sum(-1)
            vol = (pre[None, :, None] * torch.exp(-kk[None, :, None] * d2) * self.ref_mask[None, :, None, None]).sum((-1, -2))
            pts = torch.einsum("fm,...md->...fd", self.feat_w, placed)
            f2 = (pts.unsqueeze(-2) - self.ref_feat_xyz[None, :, None, None]).square().sum(-1)
            feat = (same[None, :, None] * torch.exp(-f2 / FEATMAP_WIDTH)).sum((-1, -2))
            return vol / v_s + feat / max(self.n_feat_q, 1)

        with torch.inference_mode(False), torch.enable_grad():
            q_cur = q.detach().clone()
            t_cur = t.detach().clone()
            for _ in range(self.shape_align_steps):
                qq = q_cur.detach().requires_grad_(True)
                tt = t_cur.detach().requires_grad_(True)
                gq, gt = torch.autograd.grad(objective(qq, tt).sum(), (qq, tt))
                q_cur = qq.detach() + self.shape_align_lr * gq
                t_cur = tt.detach() + self.shape_align_lr * 2.0 * gt
                q_cur = q_cur / q_cur.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        rot = _quat_to_rot(q_cur).detach()
        best_t = t_cur.detach()
        # Re-apply the fitted placements to the live ligand (gradient path).
        live0 = (lig_start - lig_start.mean(-2, keepdim=True)).unsqueeze(2)
        placed = (live0 @ rot.transpose(-1, -2) + best_t).movedim(2, 1)  # (B, S, K, m, 3)
        v = v_self.view(-1, 1).expand(placed.shape[:2])
        return self._sucos(placed, v).amax(1)  # (B, K)

    # -- public ----------------------------------------------------------------

    def evaluate(self, coords: torch.Tensor, *, need: Sequence[str] = SUCOS_CV_NAMES) -> dict[str, torch.Tensor]:
        """Evaluate smooth pocket-weighted SuCOS scores on ``coords`` (``[B, N_atom, 3]``, Paper Eq. 28 [eq:sucos])."""
        x = coords if coords.dim() == 3 else coords.unsqueeze(0)
        x = x.to(device=self.device, dtype=torch.float64)
        finite = torch.isfinite(x).flatten(1).all(-1)
        x = torch.where(finite.view(-1, 1, 1), x, torch.zeros_like(x))
        lig = x[:, self.lig_idx]  # (B, m, 3)
        v_self = self._self_volume(lig)
        qcov = self._pocket_qcov(x, lig)  # (B, K)
        lig_k = self._pocket_frame(x, lig)
        protein = qcov * self._sucos(lig_k, v_self)  # (B, K)
        w = torch.softmax(protein / self.temperature, dim=-1)
        nan = torch.full(finite.shape, float("nan"), device=self.device, dtype=torch.float64)
        out = {
            "sucos_pocket_protein": torch.where(finite, (w * protein).sum(-1), nan),
            "sucos_pocket_qcov": torch.where(finite, (w * qcov).sum(-1), nan),
            "sucos_pocket_ref": torch.where(finite, protein.argmax(-1).to(torch.float64), nan),
        }
        if "sucos_pocket_shape" in need:
            shape = qcov * self._shape_aligned(lig_k, v_self)
            ws = torch.softmax(shape / self.temperature, dim=-1)
            out["sucos_pocket_shape"] = torch.where(finite, (ws * shape).sum(-1), nan)
        return out

    def components(self, coords: torch.Tensor) -> dict[str, torch.Tensor]:
        """Per-reference ``(B, K)`` qcov, protein-frame and shape-aligned SuCOS (validation)."""
        x = (coords if coords.dim() == 3 else coords.unsqueeze(0)).to(self.device, torch.float64)
        lig = x[:, self.lig_idx]
        v_self = self._self_volume(lig)
        lig_k = self._pocket_frame(x, lig)
        return {
            "qcov": self._pocket_qcov(x, lig),
            "sucos_protein": self._sucos(lig_k, v_self),
            "sucos_shape": self._shape_aligned(lig_k, v_self),
            "feature_protein": self._feature_score(lig_k),
            "shape_protein": torch.clamp(self._cross_volume(lig_k) / v_self.unsqueeze(-1), 0, 1),
        }

    def cached(self, coords: torch.Tensor, names: Sequence[str]) -> dict[str, torch.Tensor]:
        ver = None if coords.is_inference() else coords._version
        key = (
            coords.data_ptr(), ver, tuple(coords.shape), coords.dtype,
            str(coords.device), coords.requires_grad, tuple(names),
        )
        if coords.requires_grad or not _same_coordinates(self._cache, key, coords):
            values = self.evaluate(coords, need=names)
            if coords.requires_grad:
                return values
            self._cache = (key, values, coords.detach().clone())
        return self._cache[1]


def make_sucos_cv_functions(
    evaluator: SucosPocketEvaluator,
    names: Sequence[str],
) -> dict[str, Callable[[torch.Tensor], torch.Tensor]]:
    """One callable per requested name, sharing ``evaluator``.

    Gradients flow for ``sucos_pocket_protein`` and ``sucos_pocket_shape``
    (steered/biased use); memoisation is skipped whenever the input requires
    grad so autograd always sees a fresh graph.
    """
    wanted = tuple(n for n in SUCOS_CV_NAMES if n in set(names))
    unknown = sorted(set(names) - set(SUCOS_CV_NAMES))
    if unknown:
        raise ValueError(f"unknown SuCOS CV names {unknown}; expected {SUCOS_CV_NAMES}")

    def _make(name: str) -> Callable[[torch.Tensor], torch.Tensor]:
        def _cv(coords: torch.Tensor) -> torch.Tensor:
            vals = evaluator.cached(coords, wanted)[name].to(device=coords.device)
            if coords.requires_grad:
                vals = vals.to(coords.dtype)
            return vals[0] if coords.dim() == 2 else vals

        _cv.__name__ = name
        _cv.sucos_evaluator = evaluator  # type: ignore[attr-defined]
        return _cv

    return {name: _make(name) for name in wanted}
