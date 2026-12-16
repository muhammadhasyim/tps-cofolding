"""SE(3) frame rotation, translation, and Kabsch alignment for Algorithm 18 steps.

Paper: Eq. (2) [eq:main-step], Eq. (4) [eq:main-seed]; SI Alg. S1 [alg:iid-sampling].

``sample_se3_augmentation`` draws the random rotation and translation with the
same RNG draw order as ``boltz.model.modules.utils.compute_random_augmentation``.
``weighted_rigid_align`` implements the Kabsch ``Align`` operator of Eq. (2)
(AlphaFold 3 Algorithm 28).
"""

from __future__ import annotations

import torch


def _copysign(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    signs_differ = (a < 0) != (b < 0)
    return torch.where(signs_differ, -a, a)


def quaternion_to_matrix(quaternions: torch.Tensor) -> torch.Tensor:
    r, i, j, k = torch.unbind(quaternions, -1)
    two_s = 2.0 / (quaternions * quaternions).sum(-1)
    o = torch.stack(
        (
            1 - two_s * (j * j + k * k),
            two_s * (i * j - k * r),
            two_s * (i * k + j * r),
            two_s * (i * j + k * r),
            1 - two_s * (i * i + k * k),
            two_s * (j * k - i * r),
            two_s * (i * k - j * r),
            two_s * (j * k + i * r),
            1 - two_s * (i * i + j * j),
        ),
        -1,
    )
    return o.reshape(quaternions.shape[:-1] + (3, 3))


def quaternion_gaussian_to_matrix(quaternions: torch.Tensor) -> torch.Tensor:
    """Map unnormalized 4D Gaussian vectors ``(..., 4)`` to ``SO(3)`` matrices.

    Normalizes with canonical non-negative first component (matching
    :func:`random_quaternions`), falling back to the identity quaternion on the
    measure-zero origin.
    """
    sq_norm = (quaternions * quaternions).sum(dim=-1, keepdim=True)
    zero_mask = sq_norm <= 0.0
    ident = torch.zeros_like(quaternions)
    ident[..., 0] = 1.0
    safe_q = torch.where(zero_mask, ident, quaternions)
    safe_sq = torch.where(zero_mask, torch.ones_like(sq_norm), sq_norm)
    denom = _copysign(torch.sqrt(safe_sq.squeeze(-1)), safe_q[..., 0]).unsqueeze(-1)
    unit_q = safe_q / denom
    return quaternion_to_matrix(unit_q)


def matrix_to_quaternion(rotation: torch.Tensor) -> torch.Tensor:
    """Convert ``(..., 3, 3)`` rotation matrices in ``SO(3)`` to unit quaternions ``(..., 4)``.

    Uses Shepperd's four-branch method in float64 for numerical stability across
    all rotation angles (including near ``pi``), returning ``(r, i, j, k)``
    consistent with :func:`quaternion_to_matrix`.
    """
    orig_dtype = rotation.dtype
    R = rotation.to(dtype=torch.float64)
    m00, m01, m02 = R[..., 0, 0], R[..., 0, 1], R[..., 0, 2]
    m10, m11, m12 = R[..., 1, 0], R[..., 1, 1], R[..., 1, 2]
    m20, m21, m22 = R[..., 2, 0], R[..., 2, 1], R[..., 2, 2]

    trace = m00 + m11 + m22
    d0 = 1.0 + trace
    d1 = 1.0 + m00 - m11 - m22
    d2 = 1.0 - m00 + m11 - m22
    d3 = 1.0 - m00 - m11 + m22

    eps = 1e-15
    s0 = 2.0 * torch.sqrt(torch.clamp(d0, min=eps))
    q0 = torch.stack((0.25 * s0, (m21 - m12) / s0, (m02 - m20) / s0, (m10 - m01) / s0), dim=-1)

    s1 = 2.0 * torch.sqrt(torch.clamp(d1, min=eps))
    q1 = torch.stack(((m21 - m12) / s1, 0.25 * s1, (m01 + m10) / s1, (m02 + m20) / s1), dim=-1)

    s2 = 2.0 * torch.sqrt(torch.clamp(d2, min=eps))
    q2 = torch.stack(((m02 - m20) / s2, (m01 + m10) / s2, 0.25 * s2, (m12 + m21) / s2), dim=-1)

    s3 = 2.0 * torch.sqrt(torch.clamp(d3, min=eps))
    q3 = torch.stack(((m10 - m01) / s3, (m02 + m20) / s3, (m12 + m21) / s3, 0.25 * s3), dim=-1)

    disc = torch.stack((d0, d1, d2, d3), dim=-1)
    best = torch.argmax(disc, dim=-1)
    candidates = torch.stack((q0, q1, q2, q3), dim=-2)
    idx = best.unsqueeze(-1).unsqueeze(-1).expand(*best.shape, 1, 4)
    q = torch.gather(candidates, dim=-2, index=idx).squeeze(-2)
    q = q / torch.clamp(torch.linalg.vector_norm(q, dim=-1, keepdim=True), min=eps)
    q = torch.where(q[..., :1] < 0.0, -q, q)
    return q.to(dtype=orig_dtype)


def sample_quat_gaussian_from_rotation(
    rotation: torch.Tensor,
    *,
    rng: object | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Draw ``g ~ N(0, I_4)`` conditioned on ``quaternion_gaussian_to_matrix(g) == rotation``.

    Under ``g ~ N(0, I_4)``, the radius ``||g|| ~ chi_4`` and sign ``s in {-1, +1}``
    are independent of the induced ``SO(3)`` matrix ``R(g)``.
    """
    unit_q = matrix_to_quaternion(rotation)
    z = torch.empty_like(unit_q)
    if generator is not None:
        z.normal_(generator=generator)
        sign_u = torch.rand(unit_q.shape[:-1] + (1,), device=unit_q.device, dtype=unit_q.dtype, generator=generator)
    elif rng is not None:
        seed = int(rng.getrandbits(63))  # type: ignore[union-attr]
        gen = torch.Generator(device=unit_q.device)
        gen.manual_seed(seed)
        z.normal_(generator=gen)
        sign_u = torch.rand(unit_q.shape[:-1] + (1,), device=unit_q.device, dtype=unit_q.dtype, generator=gen)
    else:
        z.normal_()
        sign_u = torch.rand(unit_q.shape[:-1] + (1,), device=unit_q.device, dtype=unit_q.dtype)
    radius = torch.linalg.vector_norm(z, dim=-1, keepdim=True)
    sign = torch.where(sign_u < 0.5, -1.0, 1.0).to(dtype=unit_q.dtype)
    return sign * radius * unit_q


def random_quaternions(n: int, *, dtype: torch.dtype | None, device: torch.device | None) -> torch.Tensor:
    o = torch.randn((n, 4), dtype=dtype, device=device)
    s = (o * o).sum(1)
    return o / _copysign(torch.sqrt(s), o[:, 0])[:, None]


def haar_rotations(n: int, *, dtype: torch.dtype | None = None, device: torch.device | None = None) -> torch.Tensor:
    """``n`` Haar-random rotation matrices ``(n, 3, 3)``."""
    return quaternion_to_matrix(random_quaternions(n, dtype=dtype, device=device))


def sample_se3_augmentation_with_quat(
    n: int, *, device: torch.device | None, dtype: torch.dtype = torch.float32, s_trans: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Random rotation ``(n, 3, 3)``, translation ``(n, 1, 3)``, and Gaussian quaternion ``(n, 4)``.

    Uses the exact same RNG draw order as :func:`sample_se3_augmentation`.
    """
    quat_g = torch.randn((n, 4), dtype=dtype, device=device)
    rot = quaternion_gaussian_to_matrix(quat_g)
    trans = torch.randn((n, 1, 3), dtype=dtype, device=device) * s_trans
    return rot, trans, quat_g


def sample_se3_augmentation(
    n: int, *, device: torch.device | None, dtype: torch.dtype = torch.float32, s_trans: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Random rotation ``(n, 3, 3)`` and translation ``(n, 1, 3)``, Boltz order of draws."""
    rot, trans, _quat_g = sample_se3_augmentation_with_quat(n, device=device, dtype=dtype, s_trans=s_trans)
    return rot, trans


def identity_augmentation(
    n: int, *, device: torch.device | None, dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    eye = torch.eye(3, device=device, dtype=dtype).unsqueeze(0).expand(n, 3, 3).contiguous()
    return eye, torch.zeros((n, 1, 3), device=device, dtype=dtype)


def apply_se3(x: torch.Tensor, rotation: torch.Tensor, translation: torch.Tensor) -> torch.Tensor:
    """``x @ R + t`` batched over rows, in one kernel."""
    return torch.baddbmm(translation, x, rotation)


def centre_and_augment(
    x: torch.Tensor,
    rotation: torch.Tensor,
    translation: torch.Tensor,
    *,
    mask_3: torch.Tensor,
    count: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mask-centred coordinates ``(x - x_bar) R + t`` (``[B, N_atom, 3]``) and centre ``[B, 1, 3]``.

    Paper: Eq. (2) [eq:main-step]; SI Alg. S1 [alg:iid-sampling].
    """
    centre = (x * mask_3).sum(dim=1, keepdim=True) / count
    centred = (x - centre) * mask_3
    return apply_se3(centred, rotation, translation), centre


def weighted_rigid_align(
    true_coords: torch.Tensor,
    pred_coords: torch.Tensor,
    weights: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Kabsch rigid alignment ``Align(true_coords -> pred_coords)`` (``[B, N_atom, 3]``).

    Paper: Eq. (2) [eq:main-step] (AF3 Algorithm 28, float32 SVD).
    """
    out_shape = torch.broadcast_shapes(true_coords.shape, pred_coords.shape)
    *batch_size, num_points, dim = out_shape
    w = (mask * weights).unsqueeze(-1)
    true_centroid = (true_coords * w).sum(dim=-2, keepdim=True) / w.sum(dim=-2, keepdim=True)
    pred_centroid = (pred_coords * w).sum(dim=-2, keepdim=True) / w.sum(dim=-2, keepdim=True)
    true_c = true_coords - true_centroid
    pred_c = pred_coords - pred_centroid
    cov = torch.einsum("...ni,...nj->...ij", w * pred_c, true_c)
    original_dtype = cov.dtype
    cov32 = cov.to(dtype=torch.float32)
    u, _s, v = torch.linalg.svd(cov32, driver="gesvd" if cov32.is_cuda else None)
    v = v.mH
    rot = torch.einsum("...ij,...kj->...ik", u, v).to(dtype=torch.float32)
    f = torch.eye(dim, dtype=cov32.dtype, device=cov.device)[None].repeat(*batch_size, 1, 1)
    f[..., -1, -1] = torch.det(rot)
    rot = torch.einsum("...ij,...jk,...lk->...il", u, f, v).to(dtype=original_dtype)
    aligned = torch.einsum("...ni,...ji->...nj", true_c, rot) + pred_centroid
    return aligned.detach()
