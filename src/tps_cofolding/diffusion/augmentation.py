"""Frame rotation and translation of an Algorithm 18 step, without a ``boltz`` import.

``sample_se3_augmentation`` draws the random rotation and translation exactly
as ``boltz.model.modules.utils.compute_random_augmentation`` does (same RNG
consumption, so seeded runs agree bitwise). ``weighted_rigid_align`` is the
Kabsch alignment of ``boltz.model.loss.diffusionv2`` (AF3 Algorithm 28).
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


def random_quaternions(n: int, *, dtype: torch.dtype | None, device: torch.device | None) -> torch.Tensor:
    o = torch.randn((n, 4), dtype=dtype, device=device)
    s = (o * o).sum(1)
    return o / _copysign(torch.sqrt(s), o[:, 0])[:, None]


def haar_rotations(n: int, *, dtype: torch.dtype | None = None, device: torch.device | None = None) -> torch.Tensor:
    """``n`` Haar-random rotation matrices ``(n, 3, 3)``."""
    return quaternion_to_matrix(random_quaternions(n, dtype=dtype, device=device))


def sample_se3_augmentation(
    n: int, *, device: torch.device | None, dtype: torch.dtype = torch.float32, s_trans: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Random rotation ``(n, 3, 3)`` and translation ``(n, 1, 3)``, Boltz order of draws."""
    rot = haar_rotations(n, dtype=dtype, device=device)
    trans = torch.randn((n, 1, 3), dtype=dtype, device=device) * s_trans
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
    """Mask-centred coordinates in the step frame, and the centre they lost.

    Padded atoms are zeroed before the frame change, as the Boltz core does.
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
    """Align ``true_coords`` onto ``pred_coords`` (AF3 Algorithm 28), float32 SVD."""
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
